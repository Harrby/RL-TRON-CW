# Tron Reinforcement Learning Agent

The `./rl` launcher provides a unified interface for training, evaluating and playing against reinforcement learning agents without requiring source code changes.

## Contents

- [1. Quick Start](#1-quick-start)
- [2. Configuration Overview](#2-configuration-overview)
- [3. Game Configuration](#3-game-configuration)
- [4. Training Configuration](#4-training-configuration)
- [5. DQN Implementation](#5-dqn-implementation)
- [6. Checkpoint Management](#6-checkpoint-management)
- [7. Source Code Reference](#7-source-code-reference)
- [8. Building and Troubleshooting](#8-building-and-troubleshooting)

---

## 1. Quick Start

Run all commands from the repository root.

```bash
./rl --help
```

### Available Commands

| Command | Purpose |
|---|---|
| `./rl play CHECKPOINT.pt` | Play against a trained agent |
| `./rl train PROFILE CHECKPOINT.pt` | Train or fine-tune an agent |
| `./rl eval CHECKPOINT.pt` | Evaluate an agent without learning |
| `./rl game PRESET` | Launch a headless game |

Training and evaluation require **two terminals**:

- **Terminal 1:** Python RL agent.
- **Terminal 2:** Game environment.

Always start the Python agent before launching the game.

### 1.1 Play Against an Agent

```bash
./rl play full_observation_3step_territory_shaped_fresh_v1.pt
```

This launches a graphical game in an ordinary arena where you control one rider and the RL agent controls the other.

Learning and exploration are automatically disabled. Python starts automatically.

### 1.2 Train a New Agent

**Terminal 1 — Start the agent:**

```bash
./rl train standard fresh_agent_v1.pt
```

**Terminal 2 — Start the game:**

```bash
./rl game normal
```

Use an unused checkpoint filename to train from scratch.

If the checkpoint already exists, the `standard` profile resumes training from it.

### 1.3 Fine-Tune an Existing Agent

Create a working copy of the original checkpoint so that the baseline is preserved for later comparison.

```bash
cp -n -- \
    src/tron/python/checkpoints/full_observation_3step_territory_shaped_fresh_v1.pt \
    src/tron/python/checkpoints/blocking_agent_v1.pt
```

This only needs to be done once. The `-n` flag prevents an existing destination from being overwritten.

**Terminal 1 — Start the agent:**

```bash
./rl train block_escape blocking_agent_v1.pt
```

Wait for the `[RESUMED]` and `[TRAIN]` messages.

Verify that the training configuration reports:

```text
checkpoint=blocking_agent_v1.pt
lr=5e-05
epsilon=0.120
```

**Terminal 2 — Start the game:**

```bash
./rl game mixed
```

The training profile and game preset are independent:

- `block_escape` determines **how the agent learns**.
- `mixed` determines **which situations the agent encounters**.

### 1.4 Evaluate an Agent

**Terminal 1 — Start the agent:**

```bash
./rl eval blocking_agent_v1.pt
```

**Terminal 2 — Start the game:**

```bash
./rl game block
```

Replace `block` with `escape`, `normal` or `mixed` to evaluate different scenarios.

During evaluation, learning and exploration are disabled.

When a headless game exits normally, it sends `EXIT` to Python. Restart the evaluation agent before launching another test.

To evaluate the agent yourself in a graphical game:

```bash
./rl play blocking_agent_v1.pt
```

> **Note:** Run only one session at a time. The game and Python agent communicate over port `9999`.

---

## 2. Configuration Overview

The system separates configuration into four layers.

| Layer | Responsibility | Configuration |
|---|---|---|
| Match rules | Shared game mechanics | `config/rl/match.cfg` |
| Game presets | Scenarios and starting conditions | `config/rl/<preset>/autoexec.cfg` |
| Training profiles | Learning and exploration behaviour | `src/tron/python/training_config.py` |
| DQN implementation | Underlying learning algorithm | `src/tron/python/DQN.py` |

These layers are independent.

For example:

```bash
./rl train block_escape blocking_agent_v1.pt
./rl game mixed
```

The resulting training session uses:

- The shared match rules to determine game mechanics.
- The `mixed` preset to determine the distribution of scenarios.
- The `block_escape` profile to determine learning rate and exploration.
- The underlying Double DQN implementation to learn from experience.

### Which File Should I Edit?

| What you want to change | File |
|---|---|
| AI difficulty or opponent count | `config/rl/match.cfg` |
| Arena size, rubber or trail length | `config/rl/match.cfg` |
| Key bindings | `config/rl/match.cfg` |
| Opponent type or spawn layout | `config/rl/<preset>/autoexec.cfg` |
| Frequency of block and escape rounds | `config/rl/mixed/autoexec.cfg` |
| Fixed epsilon or exploration probabilities | `src/tron/python/training_config.py` |
| Fine-tuning learning rate | `src/tron/python/training_config.py` |
| Standard epsilon decay | `src/tron/python/DQN.py` |
| Replay buffer, batch size or discount factor | `src/tron/python/DQN.py` |
| Network architecture or learning algorithm | `src/tron/python/DQN.py` |
| Agent implementation or checkpoint save frequency | `src/tron/python/rl_agent.py` |
| Observation and transition adaptation | `src/tron/python/agents.py` |
| Sensor geometry or decision frequency | `src/tron/RL_config.h` |
| Base win/loss rewards | `src/tron/RL_config.h` |

Checkpoint selection and training/evaluation modes are controlled through the launcher rather than source code.

---

## 3. Game Configuration

### 3.1 Shared Match Rules

**File:** `config/rl/match.cfg`

Every launcher preset includes this file. Changes apply across human play, training and evaluation.

| Setting | Description |
|---|---|
| `SP_NUM_AIS` | Number of built-in AI players |
| `SP_AI_IQ` | Built-in AI difficulty |
| `SP_SIZE_FACTOR` | Arena size |
| `CYCLE_RUBBER` | Rubber capacity |
| `SP_WALLS_LENGTH` | Trail length |

Key bindings and other shared game settings can also be modified here.

**Important:**

- Block and escape scenarios expect two teams with one rider each. Retain the existing one-opponent configuration when using these drills.
- Keep match settings identical when comparing checkpoints to ensure a fair comparison.

### 3.2 Game Presets

**Files:** `config/rl/<preset>/autoexec.cfg`

Game presets determine the situations the agent encounters.

| Preset | Command | Behaviour |
|---|---|---|
| `play` | `./rl play CHECKPOINT.pt` | Human versus RL agent in an ordinary arena |
| `normal` | `./rl game normal` | RL agent versus built-in AI in an ordinary arena |
| `block` | `./rl game block` | Agent starts ahead of its opponent and has an opportunity to block |
| `escape` | `./rl game escape` | Agent starts behind its opponent and must escape |
| `mixed` | `./rl game mixed` | A scenario is selected at the beginning of each round |

Each preset has its own configuration file.

```text
config/rl/
├── match.cfg
├── play/
│   └── autoexec.cfg
├── normal/
│   └── autoexec.cfg
├── block/
│   └── autoexec.cfg
├── escape/
│   └── autoexec.cfg
└── mixed/
    └── autoexec.cfg
```

### 3.3 Preset Settings

| Setting | Description |
|---|---|
| `RL_PLAY_VS_HUMAN` | `1` assigns the RL agent to the AI rider for human play; `0` selects the headless arrangement |
| `RL_BLOCK_ESCAPE` | Selects the scenario type |
| `RL_CLOSE_STARTS` | `1` enables occasional close-encounter starts in eligible ordinary AI games |
| `RL_BLOCK_PERCENT` | Percentage of mixed-mode rounds using the block scenario |
| `RL_ESCAPE_PERCENT` | Percentage of mixed-mode rounds using the escape scenario |

#### Scenario Selection

The `RL_BLOCK_ESCAPE` setting determines which scenario is used.

| Value | Scenario |
|---:|---|
| `0` | Normal |
| `1` | Block |
| `2` | Escape |
| `3` | Mixed |

Set `RL_CLOSE_STARTS` to `0` when evaluating performance in an ordinary arena without additional close-start scenarios.

### 3.4 Configure Mixed Training

**File:** `config/rl/mixed/autoexec.cfg`

For example:

```text
RL_BLOCK_ESCAPE 3
RL_CLOSE_STARTS 0
RL_BLOCK_PERCENT 50
RL_ESCAPE_PERCENT 25
```

This produces the following distribution of rounds:

| Scenario | Probability |
|---|---:|
| Block | 50% |
| Escape | 25% |
| Normal | 25% |

The probability of a normal round is the remaining percentage:

```text
Normal = 100 - Block - Escape
```

Both percentages must be non-negative and their sum must not exceed 100.

> **Important:** These percentages determine the distribution of rounds, not the distribution of transitions in the replay buffer. Longer rounds naturally contribute more training experience.

### 3.5 Configuration Precedence

The root `autoexec.cfg` preserves the original direct-launch configuration.

When using `./rl`, modify:

- `config/rl/match.cfg` for shared settings.
- `config/rl/<preset>/autoexec.cfg` for scenario-specific settings.

If configuration changes appear to have no effect, check:

```text
build/<build-name>/var/autoexec.cfg
```

The engine reads this file afterwards, meaning conflicting settings may override the selected preset.

---

## 4. Training Configuration

### 4.1 Agent Modes

The launcher determines whether the agent trains, evaluates or plays against a human.

| Behaviour | Play | Evaluation | Training |
|---|---|---|---|
| Learning enabled | No | No | Yes |
| Exploration enabled | No | No | Yes |
| Saves training progress | No | No | Yes |
| Graphical game | Yes | No | No |
| Requires separate game launch | No | Yes | Yes |

### 4.2 Training Profiles

**File:** `src/tron/python/training_config.py`

Training profiles are defined in the `PROFILES` dictionary.

Profiles allow different learning and exploration strategies without modifying the underlying DQN.

| Setting | `standard` | `block_escape` |
|---|---|---|
| Purpose | General training | Specialised fine-tuning |
| Epsilon | Standard decay schedule | Fixed at `0.12` |
| Straight exploration weight | `0.90` | `0.60` |
| Left exploration weight | `0.05` | `0.20` |
| Right exploration weight | `0.05` | `0.20` |
| Learning rate | `1e-4` when fresh; restored when resumed | `5e-5` |
| Requires existing checkpoint | No | Yes |

#### Standard Profile

Used for general training, including training an agent from scratch.

```bash
./rl train standard CHECKPOINT.pt
```

Uses the standard DQN epsilon decay schedule and favours travelling straight during exploration.

#### Block/Escape Profile

Used for fine-tuning an existing agent, particularly when training specialised blocking and escaping behaviour.

```bash
./rl train block_escape CHECKPOINT.pt
```

The profile is defined as:

```python
"block_escape": TrainingSettings(
    fixed_epsilon=0.12,
    learning_rate_override=5e-5,
    exploration_weights=(0.60, 0.20, 0.20),
),
```

| Parameter | Purpose |
|---|---|
| `fixed_epsilon` | Probability of selecting an exploratory action |
| `learning_rate_override` | Learning rate applied after loading the checkpoint |
| `exploration_weights` | Relative probabilities of straight, left and right exploratory actions |

Setting `fixed_epsilon=None` restores the standard DQN epsilon decay schedule.

### 4.3 Understanding Exploration

Epsilon determines whether the agent explores or follows its learned policy.

With the `block_escape` profile:

```text
Decision
├── Exploit learned policy (88%)
└── Explore (12%)
    ├── Straight (60%)
    ├── Left     (20%)
    └── Right    (20%)
```

Assuming all three actions are available:

| Exploratory Action | Overall Probability |
|---|---:|
| Straight | 7.2% |
| Left | 2.4% |
| Right | 2.4% |
| Follow learned policy | 88% |

For example:

```text
P(exploratory left turn) = 0.12 × 0.20 = 0.024
```

The exploration weights apply **only when an exploratory action is selected**.

The learned policy can also choose to turn left or right. Consequently, these probabilities do not represent the agent's total action distribution.

Increasing epsilon increases the frequency of exploration. Changing the exploration weights changes which actions are favoured during exploration.

### 4.4 Adding a Training Profile

To introduce a new named training strategy:

1. Add a new entry to `PROFILES` in `training_config.py`.
2. Add the profile name to the accepted profiles in the `train)` branch of the root `rl` script.
3. Update the launcher's help text.
4. Decide whether the profile requires an existing checkpoint.

This allows new training experiments without modifying existing profiles or duplicating the DQN implementation.

---

## 5. DQN Implementation

**File:** `src/tron/python/DQN.py`

**Class:** `DoubleQNetwork`

Modify this file when changing the underlying learning algorithm rather than the configuration of an individual training experiment.

### 5.1 Hyperparameters

| Hyperparameter | Current Value | Location |
|---|---|---|
| Initial Adam learning rate | `1e-4` | `__init__()`, `torch.optim.Adam(...)` |
| Replay buffer capacity | `10,000` | `__init__()`, `deque(maxlen=...)` |
| Batch size | `32` | `self.batch_size` |
| Replay warm-up | `1,000` | `self.learning_starts` |
| Discount factor (gamma) | `0.995` | `self.gamma` |
| Multi-step return length | `3` | `self.n_steps` |
| Initial epsilon | `1.0` | `epsilon()` |
| Minimum standard epsilon | `0.05` | `epsilon()` |
| Epsilon decay duration | `50,000` steps after warm-up | `epsilon()` |
| Learning frequency | Every 5 environment steps once replay is ready | `observe()` |
| Target network synchronisation | Every 250 learning updates | `learn()` |

### 5.2 Hyperparameter Reference

| Parameter | Purpose |
|---|---|
| Learning rate | Controls the magnitude of network parameter updates |
| Replay capacity | Maximum number of stored training experiences |
| Batch size | Number of experiences sampled per learning update |
| Replay warm-up | Initial experience collection period before learning |
| Discount factor | Determines how strongly future rewards influence current decisions |
| Multi-step return | Determines how many successive rewards contribute to the multi-step return |
| Epsilon | Probability of exploring rather than exploiting the learned policy |
| Learning frequency | Controls how often the online network is updated |
| Target synchronisation | Controls how often the target network is updated |

### 5.3 Fresh vs. Resumed Training

Fresh and resumed agents behave differently.

A fresh agent uses the constructor defaults defined in `DQN.py`.

A resumed agent restores saved training state through `load()`, including:

- Network parameters.
- Optimiser state.
- Replay buffer and replay capacity.
- Batch size.
- Replay warm-up.
- Discount factor.
- Saved training progress.

Consequently, changing a constructor default does not necessarily change that parameter when resuming from a checkpoint.

For example, changing the initial Adam learning rate in `DQN.py` may have no effect on a resumed agent because the saved optimiser state restores its previous learning rate.

This is why the fine-tuning learning rate override is applied **after** loading the checkpoint.

---

## 6. Checkpoint Management

### 6.1 Checkpoint Location

All checkpoints are stored in:

```text
src/tron/python/checkpoints/
```

Pass only the checkpoint filename to the launcher.

Correct:

```bash
./rl play blocking_agent_v1.pt
```

Do not pass the full checkpoint path.

### 6.2 Current Experiment Checkpoints

| Checkpoint | Purpose |
|---|---|
| `full_observation_3step_territory_shaped_fresh_v1.pt` | Original baseline agent |
| `blocking_agent_v1.pt` | Working copy for specialised block/escape fine-tuning |

Keep the original baseline unchanged so that improvements or regressions introduced during fine-tuning can be measured.

### 6.3 Checkpoint Behaviour

| Operation | Behaviour |
|---|---|
| Train with `standard` and an unused filename | Creates a fresh agent |
| Train with `standard` and an existing filename | Resumes the existing agent |
| Train with `block_escape` and an existing filename | Fine-tunes the existing agent |
| Evaluate a checkpoint | Loads it without learning or exploration |
| Play against a checkpoint | Loads it without learning or exploration |

To start a separate fine-tuning experiment, create a new working copy of the baseline with a different filename.

The `cp -n` command does not reset an existing checkpoint. If the destination has already been trained, subsequent training resumes that experiment.

### 6.4 Automatic Saving

**File:** `src/tron/python/rl_agent.py`

Training checkpoints are saved:

- Every **10,000 completed transitions**.
- On normal Python exit through a registered exit handler.

The checkpoint specified in the training command is also the destination for subsequent training saves.

---

## 7. Source Code Reference

### Python Components

| File | Responsibility |
|---|---|
| `src/tron/python/training_config.py` | Named training profiles and experiment-specific overrides |
| `src/tron/python/DQN.py` | Double DQN, network architecture, action selection, replay and learning |
| `src/tron/python/agents.py` | Adapts game observations and transitions to the DQN |
| `src/tron/python/rl_agent.py` | Python server, agent selection, training-loop integration and checkpoint management |

Modify `AGENT_TYPE` in `rl_agent.py` when changing which agent implementation is instantiated.

Changes to action selection and learning updates belong in `DQN.py`, rather than the agent adapter or Python server.

### C++ Components

| File | Responsibility |
|---|---|
| `src/tron/RL_config.h` | Sensor geometry, decision rate and base win/loss rewards |
| `gGame.cpp` | Game-side logic, including RL-related scenario handling |

### General Project Structure

```text
Repository Root/
├── rl                          # Unified launcher
├── autoexec.cfg                # Legacy direct-launch configuration
│
├── config/rl/
│   ├── match.cfg               # Shared game rules
│   ├── play/                   # Human play
│   ├── normal/                 # Standard arena
│   ├── block/                  # Blocking drill
│   ├── escape/                 # Escape drill
│   └── mixed/                  # Mixed scenarios
│
├── src/tron/
│   ├── RL_config.h             # C++ RL configuration
│   └── python/
│       ├── training_config.py  # Training profiles
│       ├── DQN.py              # Learning algorithm
│       ├── agents.py           # Agent adapter
│       ├── rl_agent.py         # Server and training loop
│       ├── checkpoints/        # Saved agents
│       └── .venv/              # Python environment
│
└── build/
    ├── native/                 # Graphical game build
    └── test_server_g++/        # Headless game build
```

---

## Automated Experiment Evaluation (opt-in)

The `experiment` command keeps one Python agent and one dedicated game running
through training and periodic greedy evaluation.

**Terminal 1 (Python):**

```bash
TRON_TRAIN_STEPS=60000 ./rl experiment standard experiment_agent.pt E01 E01-R1
```

**Terminal 2 (headless game):**

```bash
./rl game normal
```

The defaults are a 60,000-training-decision budget; evaluations at steps 0,
1,000, 5,000, and every 10,000 steps, plus final evaluation. Checkpoint
batches have 30 completed games and final evaluation has 100. Evaluation
starts **after the current training round finishes**, so `actual_train_step`
may exceed `planned_step`.

Override the schedule as needed:

```bash
TRON_TRAIN_STEPS=80000 TRON_EVAL_INTERVAL=5000 \
TRON_EVAL_EPISODES=30 TRON_FINAL_EVAL_EPISODES=100 \
./rl experiment standard experiment_agent.pt E02 E02-R1
```

Results appear in `results/rl/<RUN_ID>/evaluation_episodes.csv` and
`evaluation_batches.csv`. Paste the **batch** CSV data into columns A–N of
the workbook's Evaluation Batches sheet (not the header). The episode CSV
preserves the raw outcomes as an audit trail.

Use a different `RUN_ID` for each fresh run; experiment mode deliberately
refuses to overwrite existing CSV results. A single rolling `.pt` checkpoint
is used for training saves and at normal exit; intermediate model snapshots
are **not** saved. 

---

## 8. Building and Troubleshooting

### 8.1 When to Rebuild

| Change | Required Action |
|---|---|
| Game configuration (`.cfg`) | Restart the relevant processes |
| Python implementation (`.py`) | Restart the relevant processes |
| Training profile | Restart the Python agent |
| Checkpoint selection | Restart the session with the desired checkpoint |
| C++ implementation or headers | Rebuild both game builds and restart |

Changes to C++ files, including `RL_config.h`, `gGame.cpp` and registered game settings, require recompilation.

Run from the repository root:

```bash
make -C build/native -j"$(nproc)" &&
make -C build/test_server_g++ -j"$(nproc)"
```

### 8.2 Launcher Permissions

If the launcher does not have execute permission:

```bash
chmod +x rl
```

### 8.3 Required Directories

The launcher assumes the following directories already exist:

```text
build/native/
build/test_server_g++/
src/tron/python/.venv/
```

### 8.4 Common Problems

| Problem | What to Check |
|---|---|
| Launcher will not execute | Run `chmod +x rl` |
| Headless game cannot connect to Python | Start the Python agent before the game |
| Port already in use | Ensure no other RL session is running on port `9999` |
| Game configuration changes are ignored | Check for conflicting settings in `build/<build-name>/var/autoexec.cfg` |
| Python changes are ignored | Restart the Python agent |
| C++ changes are ignored | Rebuild both game builds |
| Learning rate changes have no effect | The resumed checkpoint may restore the saved optimiser state |
| Training unexpectedly resumes an old agent | Check whether the checkpoint filename already exists |
| Block or escape scenarios do not initialise correctly | Verify that the match contains two teams with one rider each |
| Cannot launch another evaluation game | Restart Python after the previous game sends `EXIT` |

### 8.5 General Workflow

When conducting a new training experiment:

1. Preserve the original baseline checkpoint.
2. Create a separate working checkpoint.
3. Select or configure the training profile.
4. Select or configure the game preset.
5. Start the Python agent.
6. Start the game environment.
7. Train the agent.
8. Evaluate the resulting checkpoint with learning and exploration disabled.
9. Compare its performance against the original baseline under identical match settings.
