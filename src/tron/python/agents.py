import torch
from inital_Q import DoubleQNetwork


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
    """Adapts the existing sensor-only DoubleQNetwork."""

    def __init__(self, num_sensors=16, num_actions=3):
        self.torch = torch
        self.model = DoubleQNetwork(
            num_sensors=num_sensors,
            num_actions=num_actions,
        )
        self.num_sensors = num_sensors

    def act(self, observation, *, explore=True):
        sensors = observation["sensors"]
        available_actions = observation["available_actions"]

        if len(sensors) != self.num_sensors:
            raise ValueError(
                f"Expected {self.num_sensors} sensors, got {len(sensors)}"
            )

        if explore:
            return self.model.get_action(observation)

        # Evaluation: choose the best AVAILABLE action
        inputs = self.torch.tensor(
            sensors,
            dtype=self.torch.float32,
            device=self.model.device,
        ).unsqueeze(0)

        mask = self.torch.tensor(
            available_actions,
            dtype=self.torch.bool,
            device=self.model.device,
        ).unsqueeze(0)

        with self.torch.no_grad():
            values = self.model.online_network(inputs)
            masked_values = values.masked_fill(~mask, float("-inf"))

        action = masked_values.argmax(dim=1).item()
        return action

    def observe(self, transition):
        truncated = bool(transition.get("truncated", False))
        terminated = bool(transition["done"]) and not truncated

        next_state = transition["next_state"]

        # AI patched this bit up icl
        # The current bridge omits the final observation at truncation.
        # Exclude these samples rather than incorrectly treating them
        # as deaths or connecting them to the next episode.
        if truncated and next_state is None:
            return {
                "skipped": "truncation missing final observation"
            }

        if not terminated and next_state is None:
            raise ValueError("Nonterminal transition needs a next state")

        loss = self.model.observe(
            transition["state"]["sensors"],
            transition["action"],
            transition["reward"],
            None if terminated else next_state["sensors"],
            terminated,
            [True, False, False] if terminated
            else next_state["available_actions"],
        )

        return {
            "steps": self.model.environment_steps,
            "memory": len(self.model.memory),
            "updates": self.model.learning_updates,
            "epsilon": round(self.model.epsilon(), 3),
            "loss": loss,
        }

    def save(self, path):
        self.model.save(path)

    def load(self, path):
        self.model.load(path)