import torch

def prepare_observations(observation):
    """Prepare one observatoni for storage and network input"""

    sensors = torch.tensor(observation["sensors"], dtype=torch.float32)

    scalars = torch.tensor(observation["scalars"], dtype=torch.float32)

    if sensors.shape != (24,):
        raise ValueError(f"Expected 24 sensors, gor {sensors.shape}")
    if scalars.shape != (9, ):
        raise ValueError(f"Expected 9 scalars, got {scalars.shape}")


    features = torch.cat((sensors, scalars))

    if not torch.isfinite(features).all().item():
        raise ValueError("Sensors or scalars contain invalid numbers")

    local_grid = torch.tensor(observation["local_grid"], dtype=torch.uint8).reshape(4,64,64)

    global_grid = torch.tensor(observation["global_grid"], dtype=torch.uint8).reshape(5,32,32)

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

