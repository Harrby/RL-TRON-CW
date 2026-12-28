import csv
import os
import re
from pathlib import Path


BATCH_FIELDS = [
    "experiment_id", "run_id", "phase", "planned_step", "actual_train_step",
    "opponent_iq", "n_episodes", "wins", "losses", "draws",
    "sum_discounted_return", "sum_length_decisions", "python_seed",
]
EPISODE_FIELDS = [
    "experiment_id", "run_id", "phase", "planned_step", "actual_train_step",
    "evaluation_episode", "game_episode_id", "raw_outcome", "reported_outcome",
    "length_decisions", "discounted_extrinsic_return", "truncated",
]
TRAINING_FIELDS = ["experiment_id", "run_id", "episode", "actual_train_step", "opponent_iq", "raw_outcome", "reported_outcome", "discounted_extrinsic_return", "length_decisions", "truncated"]

def _positive_int(name, default):
    value = int(os.environ.get(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _identifier(name, default):
    value = os.environ.get(name, default)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"{name} must contain only letters, digits, _ or -")
    return value


class ExperimentController:
    def __init__(self, *, start_step, gamma, output_root):
        self.experiment_id = _identifier("TRON_EXPERIMENT_ID", "reference")
        self.run_id = _identifier("TRON_RUN_ID", "reference-R1")
        self.budget = _positive_int("TRON_TRAIN_STEPS", 110_000) # 60000
        self.interval = _positive_int("TRON_EVAL_INTERVAL", 10_000)
        self.checkpoint_episodes = _positive_int("TRON_EVAL_EPISODES", 30)
        self.final_episodes = _positive_int("TRON_FINAL_EVAL_EPISODES", 100)
        self.draw_decisions = _positive_int("TRON_DRAW_DECISIONS", 1200)
        self.opponent_iq = int(os.environ.get("TRON_EVAL_IQ", "40"))
        self.python_seed = int(os.environ.get("TRON_SEED", "67"))
        self.gamma = float(gamma)
        self.output_dir = Path(output_root) / self.run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.batches_csv = self.output_dir / "evaluation_batches.csv"
        self.episodes_csv = self.output_dir / "evaluation_episodes.csv"
        self.training_csv = self.output_dir / "training_episodes.csv"
        self.training_episode = 0

        # Never append duplicate results to a previous experiment run
        if self.batches_csv.exists() or self.episodes_csv.exists() or self.training_csv.exists():
            raise FileExistsError(
                f"Evaluation CSV files already exist in {self.output_dir}. Use a new TRON_RUN_ID for a new experiment run"
            )
        for path, fields in ((self.batches_csv, BATCH_FIELDS), (self.episodes_csv, EPISODE_FIELDS), (self.training_csv, TRAINING_FIELDS)):
            with path.open("w", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fieldnames=fields).writeheader()

        # Include the initial, early, regular and final checkpoints when in range
        milestones = sorted(set(
            [0, self.budget]
            + [s for s in (1000, 5000) if s < self.budget]
            + list(range(self.interval, self.budget, self.interval))
        ))
        self.remaining = [s for s in milestones if s > start_step]
        self.phase = "train"
        self.batch = None
        if start_step == 0 or start_step >= self.budget:
            self._start_evaluation(0 if start_step == 0 else self.budget, start_step)

        print(f"[EXPERIMENT] run={self.run_id} budget={self.budget} "
              f"milestones={milestones} start={start_step} "
              f"phase={self.phase} results={self.output_dir}", flush=True)

    def phase_code(self):
        return {"train": 0, "eval": 1, "stop": 2}[self.phase]

    def _start_evaluation(self, planned, actual):
        final = planned == self.budget
        self.batch = {
            "phase": "final" if final else "checkpoint",
            "planned_step": planned,
            "actual_train_step": actual,
            "target": self.final_episodes if final else self.checkpoint_episodes,
            "episodes": 0, "wins": 0, "losses": 0, "draws": 0,
            "return_sum": 0.0, "length_sum": 0,
        }
        self.phase = "eval"
        print(f"[EVAL START] planned={planned} actual={actual} "
              f"episodes={self.batch['target']}", flush=True)

    def episode_finished(self, *, training_steps, episode_id, length, discounted_return, outcome, truncated):
        if self.phase == "train":
            #-------- Actually store information for training episodes -------------
            self.training_episode += 1
            reported = ("draw" if outcome == "loss" and length >= self.draw_decisions else outcome)

            with self.training_csv.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=TRAINING_FIELDS)
                writer.writerow({
                    "experiment_id": self.experiment_id,
                    "run_id": self.run_id,
                    "episode": self.training_episode,
                    "actual_train_step": training_steps,
                    "opponent_iq": self.opponent_iq,
                    "raw_outcome": outcome,
                    "reported_outcome": reported,
                    "discounted_extrinsic_return": f"{discounted_return:.8f}",
                    "length_decisions": length,
                    "truncated": truncated,
                })
                
            #------------------------------------------------------------------------------------
            if training_steps >= self.budget:
                self._start_evaluation(self.budget, training_steps)
            elif self.remaining and training_steps >= self.remaining[0]:
                planned = self.remaining.pop(0)
                self._start_evaluation(planned, training_steps)
            return self.phase_code()

        if self.phase != "eval":
            return self.phase_code()

        if truncated or outcome not in ("win", "loss", "draw"):
            print(f"[EVAL SKIPPED] episode={episode_id} "
                  f"outcome={outcome} truncated={truncated}", flush=True)
            return self.phase_code()

        batch = self.batch
        reported = ("draw" if outcome == "loss" and length >= self.draw_decisions else outcome)
        batch[{"win": "wins", "loss": "losses", "draw": "draws"}[reported]] += 1
        batch["episodes"] += 1
        batch["return_sum"] += discounted_return
        batch["length_sum"] += length

        with self.episodes_csv.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=EPISODE_FIELDS)
            writer.writerow({
                "experiment_id": self.experiment_id,
                "run_id": self.run_id,
                "phase": batch["phase"],
                "planned_step": batch["planned_step"],
                "actual_train_step": batch["actual_train_step"],
                "evaluation_episode": batch["episodes"],
                "game_episode_id": episode_id,
                "raw_outcome": outcome,
                "reported_outcome": reported,
                "length_decisions": length,
                "discounted_extrinsic_return": f"{discounted_return:.8f}",
                "truncated": False,
            })

        if batch["episodes"] != batch["target"]:
            return self.phase_code()

        with self.batches_csv.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=BATCH_FIELDS)
            writer.writerow({
                "experiment_id": self.experiment_id,
                "run_id": self.run_id,
                "phase": batch["phase"],
                "planned_step": batch["planned_step"],
                "actual_train_step": batch["actual_train_step"],
                "opponent_iq": self.opponent_iq,
                "n_episodes": batch["episodes"],
                "wins": batch["wins"],
                "losses": batch["losses"],
                "draws": batch["draws"],
                "sum_discounted_return": f"{batch['return_sum']:.8f}",
                "sum_length_decisions": batch["length_sum"],
                "python_seed": self.python_seed,
            })

        print(f"[EVAL COMPLETE] planned={batch['planned_step']} "
              f"actual={batch['actual_train_step']} "
              f"W/L/D={batch['wins']}/{batch['losses']}/{batch['draws']}",
              flush=True)
        self.batch = None
        if batch["phase"] == "final":
            self.phase = "stop"
            print("[EXPERIMENT COMPLETE] final evaluation saved", flush=True)
        else:
            self.phase = "train"
        return self.phase_code()
