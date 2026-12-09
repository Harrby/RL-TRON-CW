# Running and configuring the Tron RL agent

Run all commands from the repository root. The `./rl` launcher selects the checkpoint and run mode without requiring source edits. Run `./rl --help` for the command list.

## Quick start

### Play against a checkpoint

```bash
./rl play full_observation_3step_territory_shaped_fresh_v1.pt
```

This opens a graphical game in an ordinary arena. You control one rider and the checkpoint controls the other. Python starts automatically with learning and exploration disabled.

### Fine-tune a checkpoint

Headless runs use **two terminals**. Terminal 1 runs the Python agent. Terminal 2 runs the game that supplies its experience.

**Terminal 1 — start the agent:**

```bash
./rl train block_escape blocking_agent_v1.pt
```

Wait for `[RESUMED]` and the `[TRAIN]` line. For this profile, check that it reports `checkpoint=blocking_agent_v1.pt`, `lr=5e-05` and `epsilon=0.120`.

**Terminal 2 — start the game:**

```bash
./rl game mixed
```

Here, `block_escape` selects **how the agent learns**. `mixed` selects **which situations the game generates**. You can change either independently.

## Where to change each setting

| What you want to change | Where to change it |
|---|---|
| AI difficulty, opponent count, arena size, rubber, trail length or key bindings | `config/rl/match.cfg` |
| Opponent type, spawn layout or frequency of blocking and escape rounds | `config/rl/<preset>/autoexec.cfg` |
| Checkpoint for a particular run | Pass its filename to `./rl play`, `./rl eval` or `./rl train` |
| Training versus evaluation | Choose `./rl train`, `./rl eval` or `./rl play` |
| Fixed ε, exploratory action probabilities or fine-tuning learning rate | The selected profile in `src/tron/python/training_config.py` |
| Standard ε decay, replay, batch size, discount, update intervals or network architecture | `src/tron/python/DQN.py` |
| Agent implementation, transition handling or checkpoint save frequency | `src/tron/python/rl_agent.py` |
| Sensor geometry, decision rate or base win/loss reward | `src/tron/RL_config.h` |

## 1. Game settings

### Shared match rules

Edit **`config/rl/match.cfg`** when you want a change to apply across play, training and evaluation. Every launcher preset includes this file.

| Setting | Controls |
|---|---|
| `SP_NUM_AIS` | Number of built-in AI players |
| `SP_AI_IQ` | Built-in AI difficulty |
| `SP_SIZE_FACTOR` | Arena size |
| `CYCLE_RUBBER` | Rubber capacity |
| `SP_WALLS_LENGTH` | Trail length |

The block and escape layouts expect **two teams with one rider each**. Keep the existing one-opponent setup when using those drills. For checkpoint comparisons, use the same match settings for both agents.

### Game presets

Edit **`config/rl/<preset>/autoexec.cfg`** when the change should apply to one type of game.

| Preset | Command | Behaviour |
|---|---|---|
| `play` | `./rl play CHECKPOINT.pt` | Human versus checkpoint, ordinary arena |
| `normal` | `./rl game normal` | Headless agent versus game AI, ordinary arena |
| `block` | `./rl game block` | Agent starts in front and can block |
| `escape` | `./rl game escape` | Agent starts behind and must escape |
| `mixed` | `./rl game mixed` | Game draws a scenario at the start of each round |

The settings inside a preset are:

- `RL_PLAY_VS_HUMAN` — `1` assigns the RL agent to the AI rider so a person can play against it. `0` selects the headless training/evaluation arrangement.
- `RL_BLOCK_ESCAPE` — `0` ordinary, `1` block, `2` escape, `3` mixed.
- `RL_CLOSE_STARTS` — `1` permits occasional close-encounter starts in eligible ordinary AI games. Use `0` for ordinary arena evaluation.
- `RL_BLOCK_PERCENT` and `RL_ESCAPE_PERCENT` — percentages of **rounds** assigned to each drill in mixed mode. The remainder use ordinary starts.

For example, to train on **50% block, 25% escape and 25% ordinary rounds**, set these lines in `config/rl/mixed/autoexec.cfg`:

```text
RL_BLOCK_ESCAPE 3
RL_CLOSE_STARTS 0
RL_BLOCK_PERCENT 50
RL_ESCAPE_PERCENT 25
```

Keep both percentages non-negative and their sum at or below 100. Longer rounds produce more transitions, so these percentages describe the **round mix**, not necessarily the replay-buffer mix.

The **root `autoexec.cfg`** preserves the old direct-launch setup. When using `./rl`, edit the selected preset or `match.cfg`. If a preset appears to be ignored, check for conflicting settings in `build/<build-name>/var/autoexec.cfg`, which the engine reads afterwards.

## 2. Agent settings

For everyday use, choose the mode on the command line:

| Command | Agent behaviour |
|---|---|
| `./rl play CHECKPOINT.pt` | Loads the checkpoint for a graphical human game. Learning and exploration are disabled. |
| `./rl eval CHECKPOINT.pt` | Starts the headless Python agent with learning and exploration disabled. Start a game in terminal 2. |
| `./rl train PROFILE CHECKPOINT.pt` | Starts the headless Python agent with learning enabled. Uses the selected profile and saves progress to the named checkpoint. |

**`src/tron/python/rl_agent.py`** owns the Python server and training-loop integration. Edit it when changing how observations and transitions are received, which agent implementation is instantiated (`AGENT_TYPE`), or how often training checkpoints are saved. The current periodic save interval is **10,000 completed transitions**, with an additional save registered for normal Python exit.

**`src/tron/python/agents.py`** adapts game observations and transitions to the DQN. If you are changing action selection or the learning update itself, those belong in `DQN.py`.

## 3. DQN settings

### Change a training profile

Edit **`PROFILES` in `src/tron/python/training_config.py`**.

| Profile | Epsilon | Exploratory weights: straight / left / right | Learning rate |
|---|---|---|---|
| `standard` | Existing DQN decay schedule | `0.90 / 0.05 / 0.05` | `1e-4` for a fresh agent; restored optimiser rate when resuming |
| `block_escape` | Fixed at `0.12` | `0.60 / 0.20 / 0.20` | Overridden to `5e-5` after loading |

The `block_escape` profile is defined as:

```python
"block_escape": TrainingSettings(
    fixed_epsilon=0.12,
    learning_rate_override=5e-5,
    exploration_weights=(0.60, 0.20, 0.20),
),
```

`fixed_epsilon=None` uses the normal decay schedule. The exploration weights apply **only when an exploratory action is selected**. For example, with ε `0.12` and all three actions available, the chance of an exploratory left turn on a decision is `0.12 × 0.20 = 2.4%`. The learned policy can also choose left.

To add a **new named profile**, add an entry to `PROFILES` and add its name to the accepted profiles in the root `rl` script’s `train)` branch and help text. Decide there whether the new profile requires an existing checkpoint.

### Change the underlying DQN

Edit **`DoubleQNetwork` in `src/tron/python/DQN.py`**.

| Setting | Where to look | Current branch setting |
|---|---|---|
| Initial Adam learning rate | `__init__()`, `torch.optim.Adam(...)` | `1e-4` |
| Replay capacity | `__init__()`, `deque(maxlen=...)` | `10,000` |
| Batch size | `__init__()`, `self.batch_size` | `32` |
| Replay warm-up | `__init__()`, `self.learning_starts` | `1,000` |
| Discount factor | `__init__()`, `self.gamma` | `0.995` |
| Multi-step return length | `__init__()`, `self.n_steps` | `3` |
| Standard ε decay | `epsilon()` | Decays from `1.0` to `0.05` over 50,000 steps after warm-up |
| Learning frequency | `observe()` | Every 5 environment steps once replay is ready |
| Target-network synchronisation | `learn()` | Every 250 learning updates |

**Fresh and resumed agents behave differently.** `load()` restores saved values including the optimiser state, replay capacity, batch size, warm-up and discount factor. Changing a constructor default affects a fresh run; a resumed checkpoint can restore its old value. This is why the fine-tuning LR override is applied **after** loading.

## 4. Checkpoints and training regimes

Checkpoint files live in **`src/tron/python/checkpoints/`**. Pass the **filename only** to the launcher.

### Start from scratch

```bash
# Terminal 1
./rl train standard fresh_agent_v1.pt

# Terminal 2, after Python is ready
./rl game normal
```

Choose an **unused filename**. With `standard`, a missing file starts a fresh agent and an existing file resumes training.

### Fine-tune an existing agent

Make a working copy **once** so that you can compare against the original later. For this experiment the baseline is `full_observation_3step_territory_shaped_fresh_v1.pt` and the working copy is `blocking_agent_v1.pt`.

```bash
cp -n -- \
    src/tron/python/checkpoints/full_observation_3step_territory_shaped_fresh_v1.pt \
    src/tron/python/checkpoints/blocking_agent_v1.pt
```

`cp -n` leaves an existing destination alone. If that copy has already been trained, using it resumes that experiment. Choose a new destination name for a fresh comparison from the baseline.

```bash
# Terminal 1
./rl train block_escape blocking_agent_v1.pt

# Terminal 2, after Python is ready
./rl game mixed
```

### Evaluate or play after training

For a headless blocking test:

```bash
# Terminal 1
./rl eval blocking_agent_v1.pt

# Terminal 2
./rl game block
```

For an escape test or ordinary arena test, use `./rl game escape` or `./rl game normal`. When a headless game exits normally, it sends `EXIT` to Python. Start `./rl eval ...` again before the next test.

To play against the fine-tuned agent yourself:

```bash
./rl play blocking_agent_v1.pt
```

Run one session at a time because the game and agent communicate on port `9999`.

## 5. When to rebuild

- **Changed a `.cfg` or Python file?** Restart the relevant game and agent processes.
- **Changed C++**, including `RL_config.h`, `gGame.cpp` or the registered game settings? Rebuild both existing builds from the repository root:

```bash
make -C build/native -j"$(nproc)" &&
make -C build/test_server_g++ -j"$(nproc)"
```

If you have just checked out the launcher and it lacks execute permission, run `chmod +x rl`. The launcher assumes the project’s existing `build/native`, `build/test_server_g++` and `src/tron/python/.venv` directories.
