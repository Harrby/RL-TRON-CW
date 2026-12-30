import traceback
import atexit
import socket
import struct
import torch
import json
import time
import sys
from agents import DummyAgent, DoubleDQNAgent
from training_config import CHECKPOINT_NAME, MODE, PROFILE_NAME, SETTINGS, SEED
from pathlib import Path
import os
import random
from experiment_runner import ExperimentController


AGENT_TYPE = "double_dqn"  # "dummy" or "double_dqn" atm
EVALUATE = MODE == "eval"

# An agent that just turns right if it gets close to a wall
class DumbAgent():
    def __init__(self):
        pass 

    # Action 0: nothing
    # Action 1: left
    # Action 2: right
    def get_action(self, state) -> int:
        if min(state["sensors"]) < 0.6:
            return 2
        else:
            return 1


MAX_IPC_MESSAGE_BYTES = 1024 * 1024

def recv_exact(sock, length):
    data = bytearray()

    while len(data) < length:
        chunk = sock.recv(length - len(data))

        if not chunk:
            raise ConnectionError("Connection closed during message")

        data.extend(chunk)

    return bytes(data)

def receive_message(sock):
    # Read the 4-byte message length
    header = recv_exact(sock, 4)
    message_length = struct.unpack("!I", header)[0]

    if not 0 < message_length <= MAX_IPC_MESSAGE_BYTES:
        raise ValueError("Invalid message length")

    # Read the complete JSON/text message
    message = recv_exact(sock, message_length)

    return message.decode("utf-8")

if __name__ == "__main__":
    if os.environ.get("TRON_EXPERIMENT") == "1":
        seed = SEED
        if not 0 <= seed <= 2**32 - 1:
            raise ValueError("TRON_SEED must be an integer between 0 and 4294967295")
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        print(f"[SEED] python={seed}", flush=True)

    # PORT: 9999
    server = socket.socket()
    # Allow reuse of the address after shutdown to make restarting easier
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind( ("127.0.0.1", 9999)) # > 1024 is safe
    server.listen()

    #---------- Load in model --------------
    
    if AGENT_TYPE == "double_dqn":
        agent = DoubleDQNAgent(num_sensors=24)
    elif AGENT_TYPE == "dummy":
        agent = DummyAgent()
    else:
        raise ValueError(f"Unknown agent: {AGENT_TYPE}")

    checkpoint_path = (
        Path(__file__).resolve().parent
        / "checkpoints"
        / CHECKPOINT_NAME
    )

    if AGENT_TYPE == "double_dqn" and not checkpoint_path.is_file():
        if EVALUATE or PROFILE_NAME == "block_escape":
            raise FileNotFoundError(f"Expected an existing checkpoint: {checkpoint_path}")

    agent.load(checkpoint_path)

    evaluation_count = 0
    evaluation_limit = int(os.environ.get("TRON_EVAL_LIMIT", "0"))

    if AGENT_TYPE == "double_dqn" and not EVALUATE:
        if SETTINGS.learning_rate_override is not None:
            for group in agent.model.optimiser.param_groups:
                group["lr"] = SETTINGS.learning_rate_override

        print(
            f"[TRAIN] profile={PROFILE_NAME} checkpoint={checkpoint_path.name} "
            f"lr={agent.model.optimiser.param_groups[0]['lr']} "
            f"epsilon={agent.model.epsilon():.3f}",
            flush=True,
        )


    experiment = None
    if os.environ.get("TRON_EXPERIMENT") == "1":
        if EVALUATE or AGENT_TYPE != "double_dqn":
            raise ValueError("Experiment automation requires a training Double DQN")
        experiment = ExperimentController(
            start_step=agent.model.environment_steps,
            gamma=agent.model.gamma,
            output_root=Path(__file__).resolve().parents[3] / "results" / "rl",
        )

    if not EVALUATE:
        atexit.register(agent.save, checkpoint_path)

    print(
        f"Agent: {type(agent).__name__}, evaluation={EVALUATE}",
        flush=True,
    )

    transitions = [] ; max_transition_size = 20
    # The most recent action, waiting for its next state or the official end-of-episode result.
    pending_transition = None

    progress = {
    "completed": 0,
    "episode_steps": 0,
    "episode_return": 0.0,
    "episode_discounted_return": 0.0,
}

    def process_transition(transition):
        metrics = {}

        training_active = not EVALUATE and (experiment is None or experiment.phase == "train")
        if training_active:
            metrics = agent.observe(transition)

        progress["completed"] += 1
        progress["episode_steps"] += 1
        reward = float(transition["reward"])
        progress["episode_discounted_return"] += (agent.model.gamma ** (progress["episode_steps"] - 1)) * reward if AGENT_TYPE == "double_dqn" else reward
        progress["episode_return"] += reward

        if progress["completed"] % 100 == 0:
            print(
                f"[PROGRESS] total_decisions={progress['completed']} "
                f"training_decisions={agent.model.environment_steps} "
                f"metrics={metrics}",
                flush=True,
            )

        if transition["done"]:
            print(
                f"[EPISODE] id={transition['episode_id']} "
                f"steps={progress['episode_steps']} "
                f"return={progress['episode_return']:.3f} "
                f"outcome={transition.get('outcome', 'unknown')} "
                f"truncated={transition.get('truncated', False)} "
                f"metrics={metrics}",
                flush=True,
            )

            if experiment is not None:
                experiment.episode_finished(
                    training_steps=agent.model.environment_steps,
                    episode_id=transition["episode_id"],
                    length=progress["episode_steps"],
                    discounted_return=progress["episode_discounted_return"],
                    outcome=transition.get("outcome", "unknown"),
                    truncated=bool(transition.get("truncated", False)),
                )
            progress["episode_steps"] = 0
            progress["episode_return"] = 0.0
            progress["episode_discounted_return"] = 0.0

        if training_active and AGENT_TYPE == "double_dqn" and agent.model.environment_steps % SETTINGS.checkpoint_every == 0:
            agent.save(checkpoint_path)

    while True:
        client, addr = server.accept()
        with client: # with client ensures connection closes
            try:
                msg: str = receive_message(client)
            except (ConnectionError, ValueError) as e:
                print("IPC receive error:", e, flush=True)
                continue
            if msg == "EXIT":  # Kill the process
                client.sendall(b"0")
                break
            elif msg == "hello":  # Initial connection check
                client.sendall(b"0")
                continue
            elif msg == "RL_PHASE":
                # The headless game needs the initial phase before its first spawn.
                code = experiment.phase_code() if experiment else 0
                client.sendall(str(code).encode("ascii"))
                continue
            else:
                # assume it's a json object
                try: 
                    obj = json.loads(msg) # load string
                    if obj["mode"] == "GET_ACTION":
                        # -----------------------------------------
                        # 1. Validate the observation
                        # -----------------------------------------

                        scalars = obj["scalars"]
                        grid = obj["local_grid"]
                        shape = obj["local_grid_shape"]

                        global_grid = obj["global_grid"]
                        global_shape = obj["global_grid_shape"]

                        if global_shape != [5, 32, 32]:
                            raise ValueError(f"Unexpected global grid shape: {global_shape}")

                        if len(global_grid) != 5 * 32 * 32:
                            raise ValueError(f"Unexpected global grid length: {len(global_grid)}")
                        
                        if len(scalars) != 9:
                            raise ValueError(
                                f"Expected 9 scalars, got {len(scalars)}"
                            )

                        if shape != [4, 64, 64]:
                            raise ValueError(
                                f"Unexpected grid shape: {shape}"
                            )

                        if len(grid) != 4 * 64 * 64:
                            raise ValueError(
                                f"Unexpected grid length: {len(grid)}"
                            )

                        # -----------------------------------------
                        # 2. Construct the current state
                        # -----------------------------------------

                        state = {
                            "sensors": obj["sensors"],
                            "scalars": scalars,
                            "local_grid": grid,
                            "local_grid_shape": shape,
                            "available_actions": obj["available_actions"],
                            "global_grid": global_grid,
                            "global_grid_shape": global_shape
                        }

                        # -----------------------------------------
                        # 3. Complete the previous transition
                        # -----------------------------------------

                        completed_previous = None

                        if pending_transition is not None:

                            if pending_transition["episode_id"] != obj["episode_id"]:
                                raise ValueError(
                                    "New episode started before previous episode ended"
                                )

                            if obj["step_id"] != pending_transition["step_id"] + 1:
                                raise ValueError("Unexpected step ID")

                            if not pending_transition["reward_received"]:
                                raise ValueError("Previous action has no step reward")

                            # The current observation is the result
                            # of the previous action.
                            pending_transition["next_state"] = state

                            completed_previous = pending_transition
                            transitions.append(pending_transition)
                            process_transition(completed_previous)

                        # -----------------------------------------
                        # 4. Choose the next action
                        # -----------------------------------------

                        if obj.get("human_control", False):
                            action = int(obj["human_action"])
                        else:
                            exploration_enabled = not EVALUATE and (experiment is None or experiment.phase == "train")
                            action = agent.act(state, explore=exploration_enabled)

                        available = state["available_actions"]

                        if action not in (0, 1, 2) or not available[action]:
                            raise RuntimeError(
                                f"Agent selected illegal action {action}, "
                                f"available={available}"
                            )

                        # Store the new action until its next state
                        # or the official episode result arrives.
                        pending_transition = {
                            "state": state,
                            "action": action,
                            "reward": 0.0,
                            "next_state": None,
                            "done": False,
                            "truncated": False,
                            "episode_id": obj["episode_id"],
                            "step_id": obj["step_id"],
                            "reward_received": False,
                        }


                        # Return the chosen action to C++
                        client.sendall(str(action).encode("utf-8"))
                    elif obj["mode"] == "TRANSITION_REWARD":

                        if pending_transition is None:
                            raise ValueError("Step reward without a pending action")

                        if (
                            pending_transition["episode_id"] != obj["episode_id"]
                            or pending_transition["step_id"] != obj["step_id"]
                        ):
                            raise ValueError("Step reward belongs to a different action")

                        if pending_transition["reward_received"]:
                            raise ValueError("Duplicate step reward")

                        # Add the ordinary step reward.
                        step_reward = float(obj["reward"])
                        training = not EVALUATE and (experiment is None or experiment.phase == "train")
                        if training and SETTINGS.step_reward_override is not None:
                            step_reward = SETTINGS.step_reward_override
                        pending_transition["reward"] += step_reward
                        pending_transition["reward_received"] = True

                        client.sendall(b"0")  # Acknowledge receipt

                    elif obj["mode"] == "EPISODE_END":

                        if pending_transition is None:
                            raise ValueError("Episode ended without a pending action")

                        if (
                            pending_transition["episode_id"] != obj["episode_id"]
                            or pending_transition["step_id"] != obj["step_id"]
                        ):
                            raise ValueError("Terminal reward belongs to a different action")

                        if not obj["done"]:
                            raise ValueError("EPISODE_END must have done=True")

                        # ADD the official win/loss reward to the ordinary step reward received earlier.
                        pending_transition["reward"] += float(obj["reward"])
                        pending_transition["done"] = True
                        pending_transition["truncated"] = obj.get("truncated", False)
                        pending_transition["outcome"] = obj.get("outcome", "unknown")

                        # No next observation is required for a terminal state. DQN must not bootstrap from this transition.
                        pending_transition["next_state"] = None

                        # The final transition is now complete
                        transitions.append(pending_transition)
                        process_transition(pending_transition)

                        pending_transition = None

                        # The next-round phase is decided after the completed episode
                        code = experiment.phase_code() if experiment else 0

                        if EVALUATE and evaluation_limit > 0:
                            evaluation_count += 1

                            if evaluation_count >= evaluation_limit:
                                print("[EVALUATION COMPLETE]", flush=True)
                                code = 2

                        client.sendall(str(code).encode("ascii"))

                    else:
                        client.send("MESSAGE RECEIVED".encode("utf-8"))
                except Exception:
                    traceback.print_exc()
                    # print("Python process failed to parse json")

        # Keep only the latest completed transitions for debugging.
        if len(transitions) > max_transition_size:
            transitions = transitions[-max_transition_size:]

    server.close()
    print("Python server closed", flush=True)


