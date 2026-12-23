import torch
from torch import nn
from collections import deque
from dataclasses import asdict
from copy import deepcopy
import random
from pathlib import Path
import os
from training_config import SETTINGS, MODE, PROFILE_NAME
from exploration import scheduled_epsilon, exploration_policy

torch.set_num_threads(1)



# Just the sensor values and an mlp for now
class QNetwork(nn.Module):
    #5 sensors and 3 actions for now
    def __init__(self, num_sensors=7, num_actions=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(num_sensors, 128),
            nn.ReLU(),
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

    def forward(self, sensors):
        return self.network(sensors)



class FullObservationQNetwork(nn.Module):
    def __init__(self, num_features=36, num_actions=3, *, dueling=False, settings=SETTINGS):
        super().__init__()

        self.settings = settings
        num_features -= 9 * (not settings.base_scalars) + 3 * (not settings.territory_features)
        self.feature_encoder = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.ReLU(),
        )

        self.local_encoder = self.make_grid_encoder(4, settings.pool_size) if settings.local_grid else None
        self.global_encoder = self.make_grid_encoder(5, settings.pool_size) if settings.global_grid else None

        self.dueling = dueling
        if dueling:
            self.shared_head = nn.Sequential(
                nn.Linear(64 + 128 * (settings.local_grid + settings.global_grid), 128), nn.ReLU()
            )
            self.value_head = nn.Linear(128, 1)
            self.advantage_head = nn.Linear(128, num_actions)
        else:
            # Retain the legacy parameter names for old checkpoints.
            self.action_head = nn.Sequential(
                nn.Linear(64 + 128 * (settings.local_grid + settings.global_grid), 128),
                nn.ReLU(),
                nn.Linear(128, num_actions)
            )

    @staticmethod
    def make_grid_encoder(channels, pool):
        return nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=3, stride=2, padding =1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((pool, pool)),
            nn.Flatten(),
            nn.Linear(32 * pool * pool, 128),
            nn.ReLU(),
        )

    def forward(self, features, local_grid, global_grid):
        # Replay retains the raw 36 features for independent reward shaping.
        if not self.settings.territory_features:
            features = features[:, :-3]
        if not self.settings.base_scalars:
            features = torch.cat((features[:, :24], features[:, 33:]), dim=1)
        embeddings = [self.feature_encoder(features.float())]
        if self.local_encoder is not None:
            embeddings.append(self.local_encoder(local_grid.float()))
        if self.global_encoder is not None:
            embeddings.append(self.global_encoder(global_grid.float()))
        combined = torch.cat(embeddings, dim=1)

        if not self.dueling:
            return self.action_head(combined)

        hidden = self.shared_head(combined)
        value = self.value_head(hidden)
        advantage = self.advantage_head(hidden)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class DoubleQNetwork:
    def __init__(self, num_sensors=24, num_actions=3):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_sensors = num_sensors
        self.num_actions = num_actions

        self._build_networks(SETTINGS.dueling, SETTINGS)
        self.memory = deque(maxlen=SETTINGS.replay_capacity)
        self.success_memory = deque(maxlen=SETTINGS.success_capacity)
        self.episode_tail = deque(maxlen=SETTINGS.success_tail if SETTINGS.success_samples else 0)
        self.batch_size = SETTINGS.batch_size
        self.learning_starts = SETTINGS.learning_starts
        self.gamma = SETTINGS.gamma
        self.step_penalty = SETTINGS.step_penalty
        self.n_steps = SETTINGS.n_steps
        self.n_step_buffer = deque()
        self.terminal_state = None
        self.environment_steps = 0
        self.learning_updates = 0
        self.last_action_epsilon = None
        self.last_action_tactical = False

    def _build_networks(self, dueling, settings=SETTINGS):
        self.dueling = dueling
        self.online_network = FullObservationQNetwork(
            num_features=self.num_sensors + 12,
            num_actions=self.num_actions,
            dueling=dueling, settings=settings,
        ).to(self.device)
        self.target_network = deepcopy(self.online_network)
        self.target_network.requires_grad_(False)
        self.target_network.eval()
        self.optimiser = torch.optim.Adam(
            self.online_network.parameters(), lr=SETTINGS.learning_rate
        )

    def reset_episode(self):
        """Discard pending partial returns and success history at a boundary."""
        self.n_step_buffer.clear()
        self.episode_tail.clear()

    def interrupt_episode(self):
        """Keep known transitions, but never bootstrap through an unknown final state."""
        while self.n_step_buffer:
            self.store_n_step_transition()
        self.reset_episode()

    def sample_batch(self):
        # Sample without replacement within each pool. A small number of
        # duplicate experiences across pools is intentional oversampling.
        n_success = min(SETTINGS.success_samples, len(self.success_memory))
        batch = random.sample(self.memory, self.batch_size - n_success)
        if n_success:
            batch.extend(random.sample(self.success_memory, n_success))
            random.shuffle(batch)
        return batch

    def epsilon(self):
        """Scheduled epsilon without the state-dependent adjustment."""
        return scheduled_epsilon(SETTINGS, self.environment_steps, self.learning_starts)

    def get_action(self, state, explore=True):
        mask = state["available_actions"]
        self.last_action_epsilon = 0.0
        self.last_action_tactical = False

        if explore:
            epsilon, weights, tactical = exploration_policy(
                SETTINGS, self.environment_steps, self.learning_starts, state
            )
            self.last_action_epsilon = epsilon
            self.last_action_tactical = tactical
            if random.random() < epsilon:
                allowed = [i for i, available in enumerate(mask.tolist()) if available]
                return random.choices(allowed, weights=[weights[i] for i in allowed])[0]

        features = state["features"].unsqueeze(0).to(self.device)
        local_grid = state["local_grid"].unsqueeze(0).to(self.device)
        global_grid = state["global_grid"].unsqueeze(0).to(self.device)
        action_mask = mask.unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.online_network(features, local_grid, global_grid)

            q_values =  q_values.masked_fill(~action_mask, float("-inf"))

            return q_values.argmax(dim=1).item()


    def store_n_step_transition(self):
        """Store one combined sample starting at the oldest transition."""
        state, action, _, _, _ = self.n_step_buffer[0]

        total_reward = 0.0
        discount = 1.0
        next_state = None
        terminated = False

        for index, transition in enumerate(self.n_step_buffer):
            _, _, reward, next_state, terminated = transition

            total_reward += discount * reward
            discount *= self.gamma

            if terminated or index + 1 >= self.n_steps:
                break

        sample = (state, action, total_reward, next_state, terminated, discount)
        self.memory.append(sample)
        self.episode_tail.append(sample)

        self.n_step_buffer.popleft()


    # add observed transitions to the memory array
    def observe(self, state, action, reward, next_state, terminated, *, truncated=False, won=None):
        if terminated and truncated:
            raise ValueError("Transition cannot be both terminated and truncated")
        reward = float(reward)
        # Use the unmodified terminal game reward as a fallback when the
        # bridge does not expose its explicit outcome field.
        won = terminated and (reward > 0 if won is None else bool(won))
        if not terminated and not truncated:
            reward -= self.step_penalty

        if terminated:
            # Reuse the same immutable placeholder for every terminal sample.
            if self.terminal_state is None:
                self.terminal_state = {
                    "features": torch.zeros_like(state["features"]),
                    "local_grid": torch.zeros_like(state["local_grid"]),
                    "global_grid": torch.zeros_like(state["global_grid"]),
                    "available_actions": torch.tensor([True, False, False], dtype=torch.bool),
                }
            next_state = self.terminal_state

        elif next_state is None:
            raise ValueError("Nonterminal transition needs a next state")

        self.n_step_buffer.append(
            (state, int(action), float(reward), next_state, bool(terminated))
        )

        if terminated or truncated:
            # Truncations with a valid final observation bootstrap normally,
            # but no sample is permitted to cross into the next episode.
            while self.n_step_buffer:
                self.store_n_step_transition()
            if won:
                self.success_memory.extend(self.episode_tail)
            self.reset_episode()
        elif len(self.n_step_buffer) >= self.n_steps:
            self.store_n_step_transition()

        self.environment_steps += 1

        if (
            SETTINGS.lr_decay_step is not None
            and self.environment_steps == SETTINGS.lr_decay_step
        ):
            for group in self.optimiser.param_groups:
                group["lr"] *= SETTINGS.lr_decay_factor

            print(
                f"[LR DECAY] step={self.environment_steps} "
                f"lr={self.optimiser.param_groups[0]['lr']}",
                flush=True,
            )

        if len(self.memory) < max(self.learning_starts, self.batch_size):
            return None

        if self.environment_steps % SETTINGS.learn_every != 0:
            return None

        return self.learn()

    def learn(self):
        # put everything to cpu/gpu, predict q values and calculate loss
        batch = self.sample_batch()

        states, actions, rewards, next_states, terminated, discounts = zip(*batch)
        discounts = torch.tensor(discounts, dtype=torch.float32, device=self.device)
        def stack_inputs(observations):
            return(
                torch.stack([obs["features"] for obs in observations]).to(self.device),
                torch.stack([obs["local_grid"] for obs in observations]).to(self.device),
                torch.stack([obs["global_grid"] for obs in observations]).to(self.device)
            )

        state_inputs = stack_inputs(states)
        next_state_inputs = stack_inputs(next_states)

        actions = torch.tensor(actions, dtype=torch.long, device = self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device = self.device)
        terminated = torch.tensor(terminated, dtype=torch.bool, device = self.device)

        next_masks = torch.stack([obs["available_actions"] for obs in next_states]).to(self.device)

        # predicted value of the action actually taken:

        predicted_q = self.online_network(*state_inputs)
        predicted_q = predicted_q.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            #online network selects best legal next action

            next_online_q = self.online_network(*next_state_inputs)
            next_online_q = next_online_q.masked_fill(~next_masks, float("-inf"))

            next_actions = next_online_q.argmax(dim=1, keepdim=True)

            #Target network evaluates the selected action:
            next_target_q = self.target_network(*next_state_inputs)
            next_q = next_target_q.gather(1, next_actions).squeeze(1)

            next_q = next_q.masked_fill(terminated, 0.0)
            targets = rewards + discounts * next_q

            if SETTINGS.territory_shaping:
                own = state_inputs[0]
                future = next_state_inputs[0]
                potential = own[:, -3] - own[:, -2]
                next_potential = future[:, -3] - future[:, -2]
                next_potential = next_potential.masked_fill(terminated, 0.0)
                targets += SETTINGS.territory_shaping * (
                    discounts * next_potential - potential
                )

        loss = nn.functional.smooth_l1_loss(predicted_q, targets)

        self.optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_network.parameters(), max_norm=SETTINGS.gradient_clip)
        self.optimiser.step()
        self.learning_updates += 1

        if self.learning_updates % SETTINGS.target_sync_every == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())

        return loss.item()


    # put model parameters in a file so you can pause and come back later. Make sure to check path names
    def save(self, filename):
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "profile": PROFILE_NAME,
            "training_settings": asdict(SETTINGS),
            "num_sensors": self.num_sensors,
            "num_actions": self.num_actions,
            "online": self.online_network.state_dict(),
            "target": self.target_network.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "memory": list(self.memory),
            "success_memory": list(self.success_memory),
            "success_capacity": self.success_memory.maxlen,
            "n_steps": self.n_steps,
            "step_penalty": self.step_penalty,
            "memory_capacity": self.memory.maxlen,
            "environment_steps": self.environment_steps,
            "learning_updates": self.learning_updates,
            "gamma": self.gamma,
            "batch_size": self.batch_size,
            "learning_starts": self.learning_starts,
            "observation_version" : 2,
            "network_type": "full_observation_dueling" if self.dueling else "full_observation",
            "num_features" : 36,
            "local_grid_shape" : (4, 64, 64),
            "global_grid_shape" : (5, 32, 32)
        }

        temporary = filename.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        os.replace(temporary, filename)

        print(
            f"[SAVED] step={self.environment_steps} "
            f"updates={self.learning_updates}",
            flush=True,
        )


    # load file that presumably contains stored weights
    def load(self, filename):
        filename = Path(filename)

        if not filename.exists():
            print(
                f"[CHECKPOINT] Starting fresh gamma={self.gamma} "
                f"n_steps={self.n_steps} dueling={self.dueling} "
                f"step_penalty={self.step_penalty} "
                f"success={self.success_memory.maxlen}", flush=True
            )
            return

        # load a checkpoint created by this program.
        checkpoint = torch.load(filename, map_location="cpu", weights_only=True)

        expected_format = {
            "observation_version": 2,
            "num_features": 36,
            "local_grid_shape": (4, 64, 64),
            "global_grid_shape": (5, 32, 32),
        }

        for key, expected in expected_format.items():
            actual = checkpoint.get(key)

            if actual != expected:
                raise ValueError(
                    f"Incompatible checkpoint: {key} is {actual!r}, "
                    f"expected {expected!r}. "
                    "Use a new checkpoint filename for this architecture."
                )

        if (checkpoint["num_sensors"] != self.num_sensors or checkpoint["num_actions"] != self.num_actions):
            raise ValueError("Checkpoint sensor/action counts do not match")

        network_type = checkpoint.get("network_type")
        if network_type not in {"full_observation", "full_observation_dueling"}:
            raise ValueError(f"Unsupported network type: {network_type!r}")
        saved_dueling = network_type == "full_observation_dueling"
        saved_gamma = checkpoint["gamma"]
        saved_n_steps = checkpoint.get("n_steps", 3)
        saved_penalty = checkpoint.get("step_penalty", 0.0)

        saved = checkpoint.get("training_settings", {})
        keys = ("base_scalars", "territory_features", "local_grid", "global_grid", "pool_size")
        architecture = {key: saved.get(key, default) for key, default in
                        zip(keys, (True, True, True, True, 4))}
        changed_inputs = any(getattr(SETTINGS, key) != value for key, value in architecture.items())
        if MODE == "train":
            if changed_inputs or saved.get("step_reward_override") != SETTINGS.step_reward_override:
                raise ValueError("Checkpoint inputs or step reward differ. Use a fresh checkpoint.")
            # Aggregated rewards and discounts cannot be safely reinterpreted.
            if (saved_gamma, saved_n_steps, saved_penalty) != (
                self.gamma, self.n_steps, self.step_penalty
            ):
                raise ValueError(
                    "Checkpoint reward/discount/n-step settings differ from "
                    "this profile. Use a new checkpoint or the matching profile."
                )
            if saved_dueling != self.dueling:
                raise ValueError("Checkpoint architecture differs from training profile")
        elif saved_dueling != self.dueling or changed_inputs:
            # Evaluation/play can load either architecture without specifying
            # its training profile on the command line.
            from dataclasses import replace
            self._build_networks(saved_dueling, replace(SETTINGS, **architecture))

        self.online_network.load_state_dict(checkpoint["online"])
        if MODE == "train":
            self.target_network.load_state_dict(checkpoint["target"])
            self.optimiser.load_state_dict(checkpoint["optimiser"])
            self.memory = deque(checkpoint["memory"], maxlen=SETTINGS.replay_capacity)
            self.success_memory = deque(
                checkpoint.get("success_memory", []), maxlen=SETTINGS.success_capacity
            )
        else:
            # Evaluation only needs the online weights. Do not retain replay.
            self.target_network.load_state_dict(checkpoint["online"])
            self.online_network.eval()
        self.environment_steps = checkpoint["environment_steps"]
        self.learning_updates = checkpoint["learning_updates"]
        self.gamma = saved_gamma
        self.n_steps = saved_n_steps
        self.step_penalty = saved_penalty
        self.learning_starts = SETTINGS.learning_starts
        self.batch_size = SETTINGS.batch_size
        self.reset_episode()

        print(
            f"[RESUMED] step={self.environment_steps} "
            f"memory={len(self.memory)}/{self.memory.maxlen} "
            f"success={len(self.success_memory)}/{self.success_memory.maxlen} "
            f"batch={self.batch_size} n_steps={self.n_steps} dueling={self.dueling} "
            f"gamma={self.gamma} "
            f"updates={self.learning_updates}",
            flush=True,
        )
