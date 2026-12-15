"""Time- and state-dependent epsilon-greedy exploration for 1v1 Tron."""

from training_config import TrainingSettings


def scheduled_epsilon(settings: TrainingSettings, steps: int, warmup: int) -> float:
    """Compute epsilon using cumulative training steps (no mutable cycle state)."""
    if settings.fixed_epsilon is not None:
        return settings.fixed_epsilon

    progress = min(max(steps - warmup, 0) / settings.epsilon_decay_steps, 1.0)
    base = settings.epsilon_start + (settings.epsilon_end - settings.epsilon_start) * progress

    if not settings.cyclic_exploration or steps < settings.exploration_restart_step:
        return base

    elapsed = (steps - settings.exploration_restart_step) % settings.exploration_restart_interval
    fraction = min(elapsed / settings.exploration_restart_decay, 1.0)
    cycle = settings.exploration_restart_epsilon + (
        settings.epsilon_end - settings.exploration_restart_epsilon
    ) * fraction
    return max(base, cycle)


def opponent_nearby(global_grid, distance_cells: float) -> bool:
    """Check head-to-head distance using the existing global-grid channels.

    Missing or ambiguous rider markers are not treated as close encounters.
    The threshold is in grid cells, not world units or unobstructed path length.
    """
    own = global_grid[3].nonzero(as_tuple=False)
    opponent = global_grid[4].nonzero(as_tuple=False)
    if own.shape[0] != 1 or opponent.shape[0] != 1:
        return False

    dr, dc = (own[0] - opponent[0]).tolist()
    return dr * dr + dc * dc <= distance_cells * distance_cells


def exploration_policy(settings: TrainingSettings, steps: int, warmup: int, state):
    """Return (epsilon, action weights, tactical flag) for this decision."""
    epsilon = scheduled_epsilon(settings, steps, warmup)
    if (settings.fixed_epsilon is None
        and settings.tactical_exploration
        and steps >= max(warmup, settings.tactical_exploration_start)
        and opponent_nearby(state["global_grid"], settings.tactical_distance_cells)):
        return max(epsilon, settings.tactical_epsilon), settings.tactical_weights, True

    return epsilon, settings.exploration_weights, False
