import torch
from torch import nn
from collections import deque
from copy import deepcopy
import random
import time
from pathlib import Path
import os
from training_config import SETTINGS
from evaluation_constants import EPSILON_DECAY, DISABLE_TARGET_REWARD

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
    def __init__(self, num_features=36, num_actions=3):
        super().__init__()

        self.feature_encoder = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.ReLU(),
        )

        self.local_encoder = self.make_grid_encoder(channels=4)
        self.global_encoder = self.make_grid_encoder(channels=5)

        self.action_head = nn.Sequential(
            nn.Linear(64 + 128 + 128, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions)
        )

    @staticmethod
    def make_grid_encoder(channels):
        return nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=3, stride=2, padding =1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4,4)),
            nn.Flatten(),
            nn.Linear(32*4*4, 128),
            nn.ReLU(),
        )

    def forward(self, features, local_grid, global_grid):
        feature_embedding = self.feature_encoder(features.float())
        local_embedding = self.local_encoder(local_grid.float())
        global_embedding = self.global_encoder(global_grid.float())

        combined = torch.cat((feature_embedding, local_embedding, global_embedding), dim=1)

        return self.action_head(combined)


class DoubleQNetwork:
    def __init__(self, num_sensors=24, num_actions=3):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_sensors = num_sensors
        self.num_actions = num_actions

        # Online predicts, target evaluates choice
        self.online_network = FullObservationQNetwork(num_features = num_sensors+12, num_actions=num_actions).to(self.device)
        self.target_network = deepcopy(self.online_network)

        self.target_network.requires_grad_(False)
        self.target_network.eval()

        self.optimiser = torch.optim.Adam(self.online_network.parameters(), lr=1e-4)

        # Currently runs for 10,000 steps before epsilon becomes fixed at 5%
        self.memory = deque(maxlen=10000)
        self.batch_size = 32
        self.learning_starts = 1000
        self.gamma = 0.995

        # Combine consecutive rewards before storing a replay sample.
        self.n_steps = 3
        self.n_step_buffer = deque()

        self.environment_steps = 0
        self.learning_updates = 0

    def epsilon(self):

        if SETTINGS.fixed_epsilon is not None:
            return SETTINGS.fixed_epsilon

        steps_after_warmup = max(
            0, self.environment_steps - self.learning_starts
        )
        progress = min(steps_after_warmup / EPSILON_DECAY, 1.0)
        return 1.0 - 0.95 * progress

    # picks best action available (epsilon greedy)
    def get_action(self, state, explore=True):

        mask = state["available_actions"]
        allowed = [i for i, available in enumerate(mask.tolist()) if available]

        if explore and random.random() < self.epsilon():
            
            weights = SETTINGS.exploration_weights
            return random.choices(allowed, weights=[weights[i] for i in allowed],)[0]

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

        self.memory.append((
            state,
            action,
            total_reward,
            next_state,
            terminated,
            discount,
        ))

        self.n_step_buffer.popleft()


    # add observed transitions to the memory array
    def observe(self, state, action, reward, next_state, terminated):

        if terminated:
            # Placeholder input: terminal transition do not bootstrap
            next_state = {
                "features" : torch.zeros_like(state["features"]),
                "local_grid": torch.zeros_like(state["local_grid"]),
                "global_grid" : torch.zeros_like(state["global_grid"]),
                "available_actions": torch.tensor([True, False, False], dtype=torch.bool)
            }

        elif next_state is None:
            raise ValueError("Nonterminal transition needs a next state")
        
        self.n_step_buffer.append(
            (state, int(action), float(reward), next_state, bool(terminated))
        )

        if terminated:
            while self.n_step_buffer:
                self.store_n_step_transition()
        elif len(self.n_step_buffer) >= self.n_steps:
            self.store_n_step_transition()

        self.environment_steps += 1

        if len(self.memory) < self.learning_starts:
            return None
        
        if self.environment_steps % 5 != 0:
            return None

        return self.learn()

    def learn(self):
        # put everything to cpu/gpu, predict q values and calculate loss
        batch = random.sample(self.memory, self.batch_size)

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
            
            own = state_inputs[0]
            future = next_state_inputs[0]
            potential = own[:, -3] - own[:, -2]
            next_potential = future[:, -3] - future[:, -2]
            next_potential = next_potential.masked_fill(terminated, 0.0)

            if DISABLE_TARGET_REWARD:
                targets = rewards + discounts * next_q 
            else:
                shaping = discounts * next_potential - potential
                targets = rewards + discounts * next_q + shaping
        
        loss = nn.functional.smooth_l1_loss(predicted_q, targets)

        self.optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_network.parameters(), max_norm=10.0)
        self.optimiser.step()
        self.learning_updates += 1

        if self.learning_updates % 250 == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())

        return loss.item()


    # put model parameters in a file so you can pause and come back later. Make sure to check path names 
    def save(self, filename):
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "num_sensors": self.num_sensors,
            "num_actions": self.num_actions,
            "online": self.online_network.state_dict(),
            "target": self.target_network.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "memory": list(self.memory),
            "memory_capacity": self.memory.maxlen,
            "environment_steps": self.environment_steps,
            "learning_updates": self.learning_updates,
            "gamma": self.gamma,
            "batch_size": self.batch_size,
            "learning_starts": self.learning_starts,
            "observation_version" : 2,
            "network_type": "full_observation",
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
            print("[CHECKPOINT] Starting fresh", flush=True)
            return

        # load a checkpoint created by this program.
        checkpoint = torch.load(filename, map_location="cpu", weights_only=False)

        expected_format = {
            "observation_version": 2,
            "network_type": "full_observation",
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

        self.online_network.load_state_dict(checkpoint["online"])
        self.target_network.load_state_dict(checkpoint["target"])
        self.optimiser.load_state_dict(checkpoint["optimiser"])

        self.memory = deque(checkpoint["memory"],maxlen=checkpoint["memory_capacity"])

        self.environment_steps = checkpoint["environment_steps"]
        self.learning_updates = checkpoint["learning_updates"]
        self.gamma = checkpoint["gamma"]
        self.batch_size = checkpoint["batch_size"]
        self.learning_starts = checkpoint["learning_starts"]

        print(
            f"[RESUMED] step={self.environment_steps} "
            f"memory={len(self.memory)} "
            f"updates={self.learning_updates}",
            flush=True,
        )