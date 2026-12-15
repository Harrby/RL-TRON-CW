import torch
from DQN import DoubleQNetwork
from observations import prepare_observations


class DummyAgent:
    """Control test: request a left turn every 20 decisions."""
    # modify this however you want. just testing the ipc with this tbh

    def __init__(self):
        self.decisions = 0

    def act(self, observation, *, explore=True):
        self.decisions += 1
        action = 1 if self.decisions % 20 == 0 else 0

        if self.decisions == 1 or action != 0:
            print(
                f"[DUMMY] decision={self.decisions} action={action}",
                flush=True,
            )

        return action

    def observe(self, transition):
        return {}

    def save(self, path):
        pass

    def load(self, path):
        pass





class DoubleDQNAgent:
    """Adapt game transitions and reuse immutable prepared observations."""

    def __init__(self, num_sensors=24, num_actions=3):
        self.torch = torch
        self.model = DoubleQNetwork(num_sensors=num_sensors, num_actions=num_actions)
        self.num_sensors = num_sensors
        self._raw = None
        self._prepared = None

    def _prepare(self, observation):
        # The bridge passes the same dictionary as next_state and then state.
        # Sharing tensors avoids repeated flood fill and duplicate replay storage.
        if observation is not self._raw:
            self._prepared = prepare_observations(observation)
            self._raw = observation
        return self._prepared

    def _clear_cache(self):
        self._raw = self._prepared = None

    def act(self, observation, *, explore=True):
        return self.model.get_action(self._prepare(observation), explore=explore)

    def observe(self, transition):
        truncated = bool(transition.get("truncated", False))
        terminated = bool(transition["done"]) and not truncated
        next_state = transition["next_state"]

        if truncated and next_state is None:
            # The unknown final action is excluded. Earlier complete transitions
            # can still bootstrap from their last known observation.
            self.model.interrupt_episode()
            self._clear_cache()
            return {"skipped": "truncation missing final observation"}

        if not terminated and next_state is None:
            raise ValueError("Nonterminal transition needs a next state")

        state = self._prepare(transition["state"])
        prepared_next_state = None if terminated else self._prepare(next_state)
        loss = self.model.observe(
            state, transition["action"], transition["reward"],
            prepared_next_state, terminated, truncated=truncated,
            won=transition.get("outcome") == "win",
        )
        if terminated or truncated:
            self._clear_cache()

        return {
            "steps": self.model.environment_steps,
            "memory": len(self.model.memory),
            "success_memory": len(self.model.success_memory),
            "updates": self.model.learning_updates,
            "epsilon": round(self.model.epsilon(), 3),
            "action_epsilon": (None if self.model.last_action_epsilon is None
                               else round(self.model.last_action_epsilon, 3)),
            "tactical": self.model.last_action_tactical,
            "loss": loss,
        }

    def save(self, path):
        self.model.save(path)

    def load(self, path):
        self.model.load(path)
        self._clear_cache()
