Python is run using its interpreter, slower than compiled but thats fine, this is way more convenient.

# Setup

(In /python directory)

## Create virtual environment
$ python -m venv .venv 

## Activate virtual environment

LINUX: 
```
source .venv/bin/activate
```
WINDOWS:
```
.venv/Scripts/activate
```

## Install python libraries
Put the libraries you need in requirements.txt, e.g Pytorch.

$ pip install -r requirements.txt


# Information
PORT - is the port the TCP stream uses,  currently 9999. Will need to change this if your device has a program that uses this port already for some reason.

## src/tron/gGame.cpp
This is where the C++ communicates with rl_agent.py lines 3761-3835.

## RL_config.h
Contains adjustable settings for the agent such as the number of rays, and transition-rate which controls how often we skip timesteps when taking transitions (in case the model slows it down too much).

# Running baseline agents

Baseline agents measure the environment and provide a comparison with the trained DQN. Run all commands from the repository root.

## 1. Build the game

```bash
make -C src armagetronad_main
```

The executable is `./src/armagetronad_main`.

## 2. Start a baseline server

In terminal A, choose a baseline and run one of these:

```bash
python3 src/tron/python/baselines.py serve random --episodes 100 --verbose
python3 src/tron/python/baselines.py serve random-lite --episodes 100 --p-turn 0.04 --seed 1 --verbose
python3 src/tron/python/baselines.py serve heuristic --episodes 100 --front-threshold 0.35 --cooldown 3 --verbose
python3 src/tron/python/baselines.py serve lookahead --episodes 100 --cone 35 --safe-dist 0.5 --verbose
```

Wait until terminal A prints:

```text
[baseline] agent=... listening on 127.0.0.1:9999
```

Do not start `rl_agent.py` in a baseline run. The baseline process replaces it on port 9999.

## 3. Start the game

In terminal B:

```bash
SDL_AUDIODRIVER=dummy ./src/armagetronad_main --userconfigdir "$PWD"
```

Keep both terminals running. Only one process may listen on port 9999.

## 4. Stop the experiment

Exit the game normally, then press `Ctrl+C` in terminal A if the baseline server is still running.

## 5. Summarize results

Baseline runs create timestamped CSV files in `baseline_results/`.

```bash
python3 src/tron/python/baselines.py summarise baseline_results/*.csv
python3 src/tron/python/baselines.py summarise baseline_results/*.csv --markdown
```

Record the baseline name and parameters alongside the CSV for meaningful comparisons.

## Troubleshooting

- `Address already in use`: stop another baseline or `rl_agent.py` process using port 9999.
- `Invalid message length`: rebuild the C++ executable and restart both processes.
- No episodes in the CSV: keep the game running until at least one round ends and check terminal A for errors.
- Wrong executable: use `./src/armagetronad_main` from the repository root.