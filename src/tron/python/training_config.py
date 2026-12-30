import os
import math
from dataclasses import dataclass, replace, asdict


@dataclass(frozen=True)
class TrainingSettings:
    fixed_epsilon: float | None = None
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    learning_rate_override: float | None = None
    gamma: float = 0.995
    n_steps: int = 3
    epsilon_decay_steps: int = 100_000
    replay_capacity: int = 10_000
    batch_size: int = 32
    learning_starts: int = 1_000
    learn_every: int = 5
    target_sync_every: int = 250
    checkpoint_every: int = 10_000
    # Optional additional non-terminal penalty for legacy runs only.
    step_penalty: float = 0.0
    territory_shaping: float = 1.0  # 0 disables the potential term
    territory_features: bool = True
    base_scalars: bool = True
    local_grid: bool = True
    global_grid: bool = True
    pool_size: int = 4
    gradient_clip: float = 10.0
    learning_rate: float = 1e-4
    lr_decay_step: int | None = None
    lr_decay_factor: float = 1.0
    # None keeps the game reward. An override replaces only ordinary
    # step rewards in training. Evaluation always uses game rewards.
    step_reward_override: float | None = None
    dueling: bool = False
    success_capacity: int = 0
    success_samples: int = 0
    success_tail: int = 100
    # Optional exploration extensions (disabled for legacy profiles).
    cyclic_exploration: bool = False
    exploration_restart_step: int = 201_000
    exploration_restart_interval: int = 50_000
    exploration_restart_decay: int = 30_000
    exploration_restart_epsilon: float = 0.30

    tactical_exploration: bool = False
    tactical_exploration_start: int = 100_000
    tactical_epsilon: float = 0.35
    tactical_distance_cells: float = 3.0
    tactical_weights: tuple[float, float, float] = (0.60, 0.20, 0.20)

    # Action order: straight, left, right
    exploration_weights: tuple[float, float, float] = (0.90, 0.05, 0.05)


# Workbook protocol. Environment variables still take precedence.
TRAIN_STEPS = 110_000
EVAL_INTERVAL = 10_000
EVAL_EPISODES = 30
FINAL_EVAL_EPISODES = 100
DRAW_DECISIONS = 1_200
EVAL_IQ = 40  # metadata only, paired with SP_AI_IQ in match.cfg
SEED = int(os.environ.get("TRON_SEED", "67"))

# Add a variant with replace(REF, ...). Keep the reference fixed.
REF = TrainingSettings()
DUEL = replace(REF, dueling=True)
NO_TERRITORY = replace(REF, territory_features=False, territory_shaping=0.0)
PROFILES = {
    "REF": REF,
    "DUEL": DUEL,
    "standard": REF,
    "LEARN-N1": replace(REF, n_steps=1),
    "TERR-10": replace(REF, territory_features=False),
    "TERR-01": replace(REF, territory_shaping=0.0),

    "DUEL-S1": replace(DUEL, success_capacity=1_000, success_samples=8),
    "DUEL-S2": replace(DUEL, success_capacity=5_000, success_samples=8),

    "DUEL-CYC": replace(
        DUEL,
        cyclic_exploration=True,
        exploration_restart_step=70_000,
        exploration_restart_interval=20_000,
        exploration_restart_decay=10_000,
        exploration_restart_epsilon=0.50,
    ),

    "DUEL-TAC": replace(
        DUEL,
        tactical_exploration=True,
        tactical_exploration_start=70_000,
        tactical_epsilon=0.50,
        tactical_distance_cells=3.0,
        tactical_weights=(0.90, 0.05, 0.05),
    ),

    "DUEL-N10": replace(DUEL, n_steps=10),

    "DUEL-LR50": replace(
        REF,
        dueling=True,
        learning_rate=5e-5,
    ),

    "DUEL-LR25": replace(
        REF,
        dueling=True,
        learning_rate=2.5e-5,
    ),

    "DUEL-S4": replace(
        REF,
        dueling=True,
        success_capacity=1_000,
        success_samples=4,
    ),

    "DUEL-S2B": replace(
        REF,
        dueling=True,
        success_capacity=1_000,
        success_samples=2,
    ),

    "DUEL-N5": replace(
        REF,
        dueling=True,
        n_steps=5,
    ),

    "DUEL-N5-DECAY": replace(
        REF,
        dueling=True,
        n_steps=5,
        lr_decay_step=70_000,
        lr_decay_factor=0.25,
    ),

    "DUEL-N5-EPS": replace(
        REF,
        dueling=True,
        n_steps=5,
        epsilon_end=0.15,
    ),

    "DUEL-N5-SR": replace(
        REF,
        dueling=True,
        n_steps=5,
        success_capacity=1_000,
        success_samples=2,
        success_tail=100,
    ),

    "REF-N5": replace(
        REF,
        n_steps=5,
    ),

    "REF-DECAY": replace(
        REF,
        lr_decay_step=70_000,
        lr_decay_factor=0.25,
    ),

    "REF-N5-DECAY": replace(
        REF,
        n_steps=5,
        lr_decay_step=70_000,
        lr_decay_factor=0.25,
    ),

    "DUEL-N5-COMBO": replace(
        REF,
        dueling=True,
        n_steps=5,
        lr_decay_step=70_000,
        lr_decay_factor=0.25,
        success_capacity=1_000,
        success_samples=2,
        success_tail=100,
    ),

    "COMBAT": replace(
        DUEL,
        fixed_epsilon=0.12,
        learning_rate_override=5e-5,
        exploration_weights=(0.80, 0.10, 0.10),
    ),

    "proactive": TrainingSettings(
        fixed_epsilon=None,
        learning_rate_override=1e-4,
        exploration_weights=(0.85, 0.075, 0.075),
        gamma=0.999,
        n_steps=10,
        epsilon_decay_steps=200_000,
        cyclic_exploration=True,
        tactical_exploration=True,
        replay_capacity=50_000,
        batch_size=64,
        learn_every=4,
        step_reward_override=-0.008,
        territory_shaping=0.25,
        dueling=True,
        success_capacity=5_000,
        success_samples=16,
        success_tail=100,
    ),
    "block_escape": TrainingSettings(
        fixed_epsilon=0.12,
        learning_rate_override=1e-4,
        exploration_weights=(0.60, 0.20, 0.20),
    ),
}

PROFILE_NAME = os.environ.get("TRON_PROFILE", "standard")
if PROFILE_NAME not in PROFILES:
    raise ValueError(f"Unknown profile {PROFILE_NAME}. Choose from {', '.join(PROFILES)}")
SETTINGS = PROFILES[PROFILE_NAME]
if SETTINGS.pool_size < 1 or not all(math.isfinite(x) and x > 0 for x in
                                     (SETTINGS.learning_rate, SETTINGS.gradient_clip)):
    raise ValueError("Invalid pool size, learning rate or gradient clip")
if SETTINGS.step_reward_override is not None and (
        not math.isfinite(SETTINGS.step_reward_override) or SETTINGS.step_penalty):
    raise ValueError("Use a finite step reward override without an extra penalty")


# Experiment IDs normally label the CSV. Catch known mislabelled profiles.
# if os.environ.get("TRON_EXPERIMENT") == "1":
#     experiment_id = os.environ.get("TRON_EXPERIMENT_ID")
#     if experiment_id in PROFILES and PROFILES[experiment_id] != SETTINGS:
#         raise ValueError(f"Profile {PROFILE_NAME} does not match experiment {experiment_id}")

# Fail early on invalid configurations.
if not 0 < SETTINGS.gamma < 1 or SETTINGS.n_steps < 1:
    raise ValueError("Invalid gamma or n-step horizon")
if min(SETTINGS.epsilon_decay_steps, SETTINGS.learn_every,
       SETTINGS.target_sync_every, SETTINGS.checkpoint_every) < 1:
    raise ValueError("Training intervals must be positive")
if not 1 <= SETTINGS.batch_size <= SETTINGS.replay_capacity or not 1 <= SETTINGS.learning_starts <= SETTINGS.replay_capacity:
    raise ValueError("Invalid replay capacity, batch size or warm-up")
if not 0 <= SETTINGS.success_samples < SETTINGS.batch_size or SETTINGS.success_capacity < 0 or SETTINGS.success_tail < 1:
    raise ValueError("Invalid success replay settings")
if SETTINGS.success_samples > SETTINGS.success_capacity:
    raise ValueError("Success capacity must accommodate the requested samples")
if not 0 <= SETTINGS.epsilon_end <= SETTINGS.epsilon_start <= 1:
    raise ValueError("Invalid epsilon endpoints")
if SETTINGS.fixed_epsilon is not None and not 0 <= SETTINGS.fixed_epsilon <= 1:
    raise ValueError("Epsilon must be in [0, 1]")
if len(SETTINGS.exploration_weights) != 3 or any(not math.isfinite(w) or w <= 0 for w in SETTINGS.exploration_weights):
    raise ValueError("All three exploration weights must be positive")
if SETTINGS.cyclic_exploration:
    if (SETTINGS.exploration_restart_step < 0
        or not 0 < SETTINGS.exploration_restart_decay <= SETTINGS.exploration_restart_interval
        or not SETTINGS.epsilon_end <= SETTINGS.exploration_restart_epsilon <= 1):
        raise ValueError("Invalid cyclical exploration settings")
if SETTINGS.tactical_exploration:
    if (SETTINGS.tactical_exploration_start < 0
        or not SETTINGS.epsilon_end <= SETTINGS.tactical_epsilon <= 1
        or not math.isfinite(SETTINGS.tactical_distance_cells)
        or SETTINGS.tactical_distance_cells <= 0):
        raise ValueError("Invalid tactical exploration settings")
    if len(SETTINGS.tactical_weights) != 3 or any(
        not math.isfinite(w) or w <= 0 for w in SETTINGS.tactical_weights
    ):
        raise ValueError("All tactical action weights must be positive")
if any(not math.isfinite(x) or x < 0 for x in
       (SETTINGS.step_penalty, SETTINGS.territory_shaping)):
    raise ValueError("Reward coefficients must be non-negative")

# With the current -10 loss reward, this prevents the time cost alone
# making immediate certain defeat preferable to delayed certain defeat.
if SETTINGS.step_penalty > 10 * (1 - SETTINGS.gamma) + 1e-12:
    raise ValueError("Step penalty exceeds the safe threshold for a -10 loss")
if SETTINGS.learning_rate_override is not None and (
    not math.isfinite(SETTINGS.learning_rate_override) or SETTINGS.learning_rate_override <= 0
):
    raise ValueError("Learning rate must be positive and finite")

MODE = os.environ.get("TRON_MODE", "eval")
if MODE not in {"train", "eval"}:
    raise ValueError(f"Unknown TRON_MODE {MODE!r}")

CHECKPOINT_NAME = os.environ.get(
    "TRON_CHECKPOINT", "full_observation_mixed_scratch_v1.pt"
)

if __name__ == "__main__":
    import json
    print(json.dumps({"profile": PROFILE_NAME, "settings": asdict(SETTINGS),
                      "seed": SEED, "profiles": list(PROFILES)}, indent=2))
