# Tron Reinforcement Learning Agent

Run all commands from the repository root using the `./rl` launcher.

## Contents

- [Running the Agent](#running-the-agent)
- [Automated Experiments](#automated-experiments)
- [Game Settings](#game-settings)
- [Training Scenarios](#training-scenarios)
- [Training Hyperparameters](#training-hyperparameters)
- [Checkpoint Management](#checkpoint-management)
- [Troubleshooting](#troubleshooting)

---

## Running the Agent

### Command Reference

| Command | Purpose |
|---|---|
| `./rl train PROFILE CHECKPOINT` | Train or resume an agent |
| `./rl experiment PROFILE CHECKPOINT EXPERIMENT_ID RUN_ID` | Train with automatic evaluation and CSV logging |
| `./rl eval CHECKPOINT` | Evaluate without learning or exploration |
| `./rl game PRESET` | Start a headless game |
| `./rl watch CHECKPOINT` | Watch the agent compete against the built-in AI |
| `./rl play CHECKPOINT` | Play against the agent |
| `./rl --help` | Display available commands |

**Headless sessions require two terminals.** Start Python first, followed by the game.

### Quick Start

| Task | Terminal 1 — Python | Terminal 2 — Game |
|---|---|---|
| Train from scratch | `./rl train standard agent_v1.pt` | `./rl game normal` |
| Fine-tune | `./rl train block_escape agent_v1.pt` | `./rl game mixed` |
| Evaluate | `./rl eval agent_v1.pt` | `./rl game normal` |
| Experiment | `./rl experiment standard agent_v1.pt E01 E01-r01` | `./rl game normal` |

The training profile and game preset are independent. Any supported training profile can be paired with any headless game preset.

### Graphical Gameplay

Watch an agent play:

```bash
./rl watch agent_v1.pt
```

Play against an agent:

```bash
./rl play agent_v1.pt
```

Both commands start Python automatically with learning and exploration disabled.

---

## Automated Experiments

The `experiment` command alternates between training and evaluation automatically, records performance and stops after the final evaluation.

### Running an Experiment

**Terminal 1**

```bash
./rl experiment standard reference_v1.pt REF REF-r01
```

**Terminal 2**

```bash
./rl game normal
```

| Argument | Example | Purpose |
|---|---|---|
| Profile | `standard` | Training behaviour |
| Checkpoint | `reference_v1.pt` | Model to create or resume |
| Experiment ID | `REF` | Identifies the experiment configuration |
| Run ID | `REF-r01` | Identifies an individual run |

Use a unique run ID for each run. For independent repetitions, also use a fresh checkpoint filename and a different seed.

### Experiment Parameters

Override these directly in Terminal 1.

| Variable | Default | Description |
|---|---:|---|
| `TRON_TRAIN_STEPS` | `60000` | Total training decision budget |
| `TRON_EVAL_INTERVAL` | `10000` | Decisions between evaluations |
| `TRON_EVAL_EPISODES` | `30` | Games per intermediate evaluation |
| `TRON_FINAL_EVAL_EPISODES` | `100` | Games in the final evaluation |
| `TRON_DRAW_DECISIONS` | `1200` | Loss duration threshold for reporting a draw |
| `TRON_EVAL_IQ` | `40` | Opponent IQ recorded in the CSV |
| `TRON_SEED` | `67` | Python and PyTorch random seed |

**Example — custom experiment**

```bash
TRON_TRAIN_STEPS=100000 \
TRON_EVAL_INTERVAL=10000 \
TRON_EVAL_EPISODES=30 \
TRON_FINAL_EVAL_EPISODES=100 \
TRON_DRAW_DECISIONS=1200 \
TRON_EVAL_IQ=40 \
TRON_SEED=123 \
./rl experiment standard E01_r02.pt E01 E01-r02
```

### Evaluation Behaviour

- Evaluations occur at 0, 1,000, 5,000 and every configured interval, followed by a final evaluation.
- Evaluation begins after the current training round finishes.
- Learning and exploration are disabled during evaluation.
- Automated evaluations always use ordinary starting positions, regardless of the training scenario.
- Evaluation decisions are excluded from the training budget.

### Results

```text
results/rl/<RUN_ID>/
├── evaluation_batches.csv
└── evaluation_episodes.csv
```

| File | Contents |
|---|---|
| `evaluation_batches.csv` | Aggregate wins, losses, draws, discounted returns and episode lengths per evaluation |
| `evaluation_episodes.csv` | Individual episode results, including raw and reported outcomes |

**Caveats**

- `TRON_EVAL_IQ` records metadata only. Set the actual difficulty using `SP_AI_IQ` in `match.cfg`.
- Losses lasting at least `TRON_DRAW_DECISIONS` are reported as draws. Original outcomes remain available in the episode CSV.
- `TRON_SEED` does not control the C++ game's random number generator.
- Training budgets are cumulative. Resuming at 40k with a 60k budget gives approximately 20k additional training decisions.
- Intermediate evaluations do not create separate model checkpoints.

---

## Game Settings

**File:** `config/rl/match.cfg`

Shared across all game presets.

| Setting | Default | Description |
|---|---:|---|
| `SP_AI_IQ` | `40` | Opponent difficulty |
| `SP_AUTO_IQ` | `0` | Automatic difficulty adjustment |
| `SP_NUM_AIS` | `1` | Number of AI opponents |
| `SP_AUTO_AIS` | `0` | Automatic opponent count adjustment |
| `SP_MIN_PLAYERS` | `2` | Minimum player count |
| `SP_SIZE_FACTOR` | `-5` | Arena size. Lower values produce smaller arenas |
| `CYCLE_RUBBER` | `10` | Rubber capacity |
| `SP_WALLS_LENGTH` | `250` | Trail length in world units. Use `-1` for unlimited trails |
| `SP_WALLS_STAY_UP_DELAY` | `0` | Seconds trails remain after death |
| `SP_FINISH_TYPE` | `0` | Express round ending |
| `RL_FAST_TRAINING` | `1` | Accelerated headless simulation |

Keep game settings consistent when comparing experiments, particularly arena size, opponent difficulty, rubber and trail length.

---

## Training Scenarios

**Files:** `config/rl/<preset>/autoexec.cfg`

Each preset includes `match.cfg` before applying its own settings.

| Preset | Description |
|---|---|
| `normal` | Standard matches with occasional close starts |
| `block` | Agent starts ahead and must trap its opponent, then turn away and survive |
| `escape` | Agent starts behind and must escape a scripted blocking manoeuvre |
| `mixed` | Random selection of scenarios each round |
| `watch` | Graphical agent versus built-in AI |
| `play` | Graphical human versus agent |

### Scenario Parameters

| Setting | Description |
|---|---|
| `RL_BLOCK_ESCAPE` | `0` Normal, `1` Block, `2` Escape, `3` Mixed |
| `RL_CLOSE_STARTS` | Enables close encounters in approximately 25% of eligible normal rounds |
| `RL_BLOCK_PERCENT` | Percentage of mixed rounds dedicated to blocking |
| `RL_ESCAPE_PERCENT` | Percentage of mixed rounds dedicated to escaping |
| `RL_BLOCK_SEAL_GAP` | Maximum remaining gap accepted when sealing a block |
| `RL_NORMAL_ROUND_LIMIT` | Normal-round time limit in simulated seconds. `0` disables it |
| `RL_PLAY_VS_HUMAN` | Enables human versus agent gameplay |

### Configuring Mixed Training

**File:** `config/rl/mixed/autoexec.cfg`

Current configuration:

```cfg
INCLUDE rl/match.cfg
RL_PLAY_VS_HUMAN 0
RL_CLOSE_STARTS 1
RL_BLOCK_ESCAPE 3

RL_BLOCK_PERCENT 0
RL_ESCAPE_PERCENT 50

RL_BLOCK_SEAL_GAP 2
```

Normal rounds receive the remaining percentage.

| Block | Escape | Normal |
|---:|---:|---:|
| 0 | 50 | 50 |
| 30 | 30 | 40 |
| 50 | 25 | 25 |
| 75 | 0 | 25 |

### Scenario Caveats

- Mixed percentages apply to rounds. Longer rounds contribute more transitions to replay memory.
- Block and escape scenarios require two teams with one rider each.
- The blocking scenario randomises the initial distance to the outer trail between 1 and 7 units.
- The standalone block preset uses a seal gap of `1`. The mixed preset uses `2`.
- The normal preset currently enables close starts. Set `RL_CLOSE_STARTS 0` for ordinary starts exclusively during manual evaluation.

---

## Training Hyperparameters

### Training Profiles

**File:** `src/tron/python/training_config.py`

| Parameter | `standard` | `block_escape` |
|---|---:|---:|
| Existing checkpoint required | No | Yes |
| Learning rate | `1e-4` when fresh | `1e-4` override |
| Epsilon | `1.0 → 0.05` | Fixed `0.12` |
| Straight exploration weight | `0.90` | `0.60` |
| Left exploration weight | `0.05` | `0.20` |
| Right exploration weight | `0.05` | `0.20` |

Modify the corresponding entry in `PROFILES` to adjust these settings.

```python
"block_escape": TrainingSettings(
    fixed_epsilon=0.12,
    learning_rate_override=1e-4,
    exploration_weights=(0.60, 0.20, 0.20),
),
```

- `fixed_epsilon=None` uses the standard decay schedule.
- `learning_rate_override` is applied after loading the checkpoint.
- Exploration weights apply only when selecting exploratory actions.

### Double DQN Parameters

**File:** `src/tron/python/DQN.py`  
**Class:** `DoubleQNetwork`

| Hyperparameter | Default | Location |
|---|---:|---|
| Adam learning rate | `1e-4` | `__init__()` |
| Discount factor | `0.995` | `self.gamma` |
| Multi-step return | `3` | `self.n_steps` |
| Replay capacity | `10000` | `self.memory` |
| Batch size | `32` | `self.batch_size` |
| Replay warm-up | `1000` | `self.learning_starts` |
| Initial epsilon | `1.0` | `epsilon()` |
| Minimum epsilon | `0.05` | `epsilon()` |
| Linear epsilon decay | `50000` steps after warm-up | `epsilon()` |
| Learning frequency | Every 5 training decisions | `observe()` |
| Target network update | Every 250 learning updates | `learn()` |
| Gradient clipping | `10.0` | `learn()` |
| Loss function | Smooth L1 | `learn()` |

### Rewards and Decision Frequency

**File:** `src/tron/RL_config.h`

| Parameter | Default | Description |
|---|---:|---|
| `WIN_REWARD` | `10.0` | Winning a round |
| `LOSS_REWARD` | `-10.0` | Losing a round |
| `STEP_REWARD` | `-0.01` | Reward per decision |
| `TRANSITION_RATE` | `20` | Decisions per simulated second |

Additional rewards defined in `src/tron/gGame.cpp`:

| Outcome | Reward |
|---|---:|
| Normal-round timeout | `-1.0` |
| Survival without completing a block | `0.0` terminal reward |
| Escape scenario step reward | `-0.01` per decision |

### Territory Shaping

**File:** `src/tron/python/DQN.py` → `learn()`

Territory shaping is currently enabled through the training target.

```python
targets = rewards + discounts * next_q + shaping
```

To disable territory shaping:

```python
targets = rewards + discounts * next_q
```

To adjust its strength, multiply `shaping` by the desired coefficient.

```python
targets = rewards + discounts * next_q + 0.5 * shaping
```

Territory observations remain available to the network in all three configurations. Reported episode returns exclude the shaping term.

---

## Checkpoint Management

Checkpoints are stored in:

```text
src/tron/python/checkpoints/
```

Pass only the `.pt` filename to the launcher.

### Creating a Separate Training Copy

Preserve an existing agent before fine-tuning:

```bash
cp -n -- \
    src/tron/python/checkpoints/agent_v1.pt \
    src/tron/python/checkpoints/agent_v2.pt
```

Then resume training using the new filename:

```bash
./rl train standard agent_v2.pt
```

### Saving and Resuming

- Training automatically saves every 10,000 training decisions and on normal Python exit.
- Each save updates the same checkpoint.
- Existing checkpoints restore network weights, optimiser state, replay memory, training progress, gamma, batch size and replay warm-up.
- Constructor changes to restored parameters may have no effect when resuming.
- Use a fresh checkpoint filename when testing independent hyperparameter configurations.

---

## Troubleshooting

### Applying Changes

| Change | Required action |
|---|---|
| `.cfg` settings | Restart the game |
| Python files or training profiles | Restart Python |
| C++ files or headers | Rebuild and restart |
| Experiment parameters | Start a new experiment session |

### Rebuilding

```bash
make -C build/native -j"$(nproc)" &&
make -C build/test_server_g++ -j"$(nproc)"
```

### Common Issues

| Problem | Solution |
|---|---|
| Permission denied | Run `chmod +x rl` |
| Game cannot connect | Start Python before the headless game |
| Port already in use | Close existing RL sessions using port `9999` |
| Unexpected training resume | Use an unused checkpoint filename |
| Learning rate appears unchanged | Check the restored optimiser state and profile override |
| Game settings ignored | Check preset overrides and `build/<build-name>/var/autoexec.cfg` |
| Experiment results already exist | Use a unique run ID |
| Experiment immediately starts final evaluation | Check the checkpoint's existing training step count |
| `loss=None` | Expected between gradient updates. Verify that `updates` increases |
| Cannot launch another evaluation | Restart Python after the previous game exits |

### Useful File Locations

| File | Purpose |
|---|---|
| `rl` | Launcher and supported commands |
| `config/rl/match.cfg` | Shared game settings |
| `config/rl/<preset>/autoexec.cfg` | Scenario settings |
| `src/tron/python/training_config.py` | Training profiles |
| `src/tron/python/DQN.py` | Network, hyperparameters and reward shaping |
| `src/tron/python/experiment_runner.py` | Evaluation schedule and CSV logging |
| `src/tron/python/rl_agent.py` | Training loop, communication and saving |
| `src/tron/python/observations.py` | Observation preparation and territory calculations |
| `src/tron/RL_config.h` | Rewards, sensors and decision frequency |
| `src/tron/gGame.cpp` | Scenario generation and episode handling |
| `src/tron/gRLBlockEscape.h` | Blocking and escaping rules |
