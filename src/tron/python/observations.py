from evaluation_constants import EVAL_MODE
from collections import deque
import torch


def territory_features(global_grid):
    """Return own, opponent and shared territory as fractions of open cells."""
    blocked = global_grid[:3].bool().any(dim=0).tolist()
    height = len(blocked)
    width = len(blocked[0])

    def distances(position_layer):
        positions = position_layer.nonzero(as_tuple=False).tolist()
        if len(positions) != 1:
            return {}

        start = tuple(positions[0])
        distance = {start: 0}
        queue = deque([start])

        while queue:
            row, col = queue.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                r, c = row + dr, col + dc
                if 0 <= r < height and 0 <= c < width:
                    cell = (r, c)
                    if not blocked[r][c] and cell not in distance:
                        distance[cell] = distance[(row, col)] + 1
                        queue.append(cell)

        return distance

    own = distances(global_grid[3])
    opponent = distances(global_grid[4])

    own_first = opponent_first = shared = open_cells = 0
    for r in range(height):
        for c in range(width):
            if blocked[r][c]:
                continue

            open_cells += 1
            a = own.get((r, c), float("inf"))
            b = opponent.get((r, c), float("inf"))
            own_first += a < b
            opponent_first += b < a
            shared += (r, c) in own and (r, c) in opponent

    total = max(open_cells, 1)
    return own_first / total, opponent_first / total, shared / total


def prepare_observations(observation):
    """Prepare one observatoni for storage and network input"""

    sensors = torch.tensor(observation["sensors"], dtype=torch.float32)

    scalars = torch.tensor(observation["scalars"], dtype=torch.float32)

    if sensors.shape != (24,):
        raise ValueError(f"Expected 24 sensors, gor {sensors.shape}")
    if scalars.shape != (9, ):
        raise ValueError(f"Expected 9 scalars, got {scalars.shape}")


    local_grid = torch.tensor(
        observation["local_grid"], dtype=torch.uint8
    ).reshape(4, 64, 64)

    global_grid = torch.tensor(
        observation["global_grid"], dtype=torch.uint8
    ).reshape(5, 32, 32)

    territory = torch.tensor(territory_features(global_grid), dtype=torch.float32)
    features = torch.cat((sensors, scalars, territory))

    #----------------- Ablation tests to adjust the features --------------
    # [Rays enabled, Local grid enabled, Global grid enabled, scalars & territory enabled]
    enable = [[True,True,True,True], [True,False,False,  False], [True,True,False,  False],[True,True,True, False],[False,True,True, False],[True,False,True, False],[False,True,False, False],[False,False,True, False],
                                        [True,False,False,  True], [True,True,False,  True],[True,True,True, True],[False,True,True, True],[True,False,True, True],[False,True,False, True],[False,False,True, True]]
    mode = enable[EVAL_MODE]

    if not mode[0]: # Disable the entries that are "false" in 'enabled' array
        features[:sensors.shape[0]] = 0
    if not mode[3]:
        features[sensors.shape[0] : ] = 0
    if not mode[1]: 
        local_grid.zero_()
    if not mode[2]:
        global_grid.zero_()
    #----------------------------------------------------------------------



    if not torch.isfinite(features).all().item():
        raise ValueError("Features contain invalid numbers")

    available_actions = torch.tensor(observation["available_actions"], dtype = torch.bool)


    if available_actions.shape != (3,):
        raise ValueError("Expected three action-availability flags")

    if not available_actions.any().item():
        raise ValueError("At least one action must be available")

    return {
        "features": features,
        "local_grid": local_grid,
        "global_grid": global_grid,
        "available_actions": available_actions,
    }

