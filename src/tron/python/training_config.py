import os
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingSettings:
    fixed_epsilon: float | None = None
    learning_rate_override: float | None = None
    # Action order: straight, left, right
    exploration_weights: tuple[float, float, float] = (0.90, 0.05, 0.05)


PROFILES = {
    "standard": TrainingSettings(),
    "block_escape": TrainingSettings(
        fixed_epsilon=0.12,
        learning_rate_override=1e-4,
        exploration_weights=(0.60, 0.20, 0.20),
    ),
}

PROFILE_NAME = os.environ.get("TRON_PROFILE", "standard")
SETTINGS = PROFILES[PROFILE_NAME]

MODE = os.environ.get("TRON_MODE", "eval")
if MODE not in {"train", "eval"}:
    raise ValueError(f"Unknown TRON_MODE {MODE!r}")

CHECKPOINT_NAME = os.environ.get(
    "TRON_CHECKPOINT", "full_observation_mixed_scratch_v1.pt"
)