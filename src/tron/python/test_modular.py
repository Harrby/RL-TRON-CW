"""Run with the project interpreter. No game or existing checkpoints required."""
import csv
import json
import math
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

import DQN
from exploration import scheduled_epsilon, exploration_policy
from experiment_runner import ExperimentController
from training_config import REF, PROFILES


def inputs():
    return dict(features=torch.rand(36), local_grid=torch.zeros(4, 64, 64),
                global_grid=torch.zeros(5, 32, 32),
                available_actions=torch.tensor([False, True, False]))


class ModularTests(unittest.TestCase):
    def test_baseline(self):
        self.assertEqual(PROFILES["DUEL"], replace(REF, dueling=True))
        self.assertEqual(PROFILES["LEARN-N1"], replace(REF, n_steps=1))
        self.assertEqual((REF.gamma, REF.n_steps, REF.territory_shaping), (0.995, 3, 1.0))
        self.assertEqual((REF.batch_size, REF.replay_capacity, REF.learn_every), (32, 10000, 5))
        self.assertFalse(REF.dueling or REF.success_samples or REF.cyclic_exploration or REF.tactical_exploration)
        self.assertAlmostEqual(scheduled_epsilon(REF, 51000, 1000), 0.525)
        self.assertAlmostEqual(scheduled_epsilon(REF, 101000, 1000), 0.05)

    def test_profiles(self):
        state = inputs()
        for name, settings in PROFILES.items():
            with self.subTest(profile=name), patch.object(DQN, "SETTINGS", settings):
                model = DQN.DoubleQNetwork()
                self.assertEqual(model.get_action(state, False), 1)
                self.assertEqual(model.get_action(state, True), 1)
                for i in range(model.batch_size):
                    model.observe(state, 1, 1.0, state, i == model.batch_size - 1, won=True)
                self.assertAlmostEqual(model.memory[0][-1], settings.gamma ** settings.n_steps)
                self.assertFalse(model.n_step_buffer)
                self.assertEqual(bool(model.success_memory), bool(settings.success_samples))
                self.assertTrue(math.isfinite(model.learn()))
                self.assertEqual(model.learning_updates, 1)

    def test_hidden_territory(self):
        net = DQN.FullObservationQNetwork(settings=PROFILES["TERR-10"])
        state = inputs()
        def forward():
            return net(*(state[k].unsqueeze(0) for k in ("features", "local_grid", "global_grid")))
        a = forward()
        state["features"][-3:] += 42
        torch.testing.assert_close(a, forward())
        self.assertEqual(PROFILES["TERR-10"].territory_shaping, 1)
        self.assertEqual(PROFILES["TERR-01"].territory_shaping, 0)

    def test_exploration(self):
        p = PROFILES["proactive"]
        state = inputs()
        state["global_grid"][3, 1, 1] = state["global_grid"][4, 2, 1] = 1
        self.assertAlmostEqual(scheduled_epsilon(p, 201000, 1000), 0.30)
        self.assertTrue(exploration_policy(p, 201000, 1000, state)[2])
        self.assertFalse(exploration_policy(REF, 201000, 1000, state)[2])

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as root, patch.object(DQN, "MODE", "train"):
            path = Path(root) / "test.pt"
            with patch.object(DQN, "SETTINGS", replace(REF, dueling=True, global_grid=False)):
                model = DQN.DoubleQNetwork()
                model.observe(inputs(), 1, 10, None, True)
                model.save(path)
                other = DQN.DoubleQNetwork()
                other.load(path)
                self.assertEqual(len(other.memory), 1)
            with patch.object(DQN, "SETTINGS", REF):
                with self.assertRaises(ValueError):
                    DQN.DoubleQNetwork().load(path)
                with patch.object(DQN, "MODE", "eval"):
                    loaded = DQN.DoubleQNetwork()
                    loaded.load(path)
                    self.assertTrue(loaded.dueling)
                    self.assertIsNone(loaded.online_network.global_encoder)
                    self.assertEqual(loaded.get_action(inputs(), False), 1)

    def test_runner(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {}, clear=True):
            run = ExperimentController(start_step=0, gamma=REF.gamma, output_root=root)
            self.assertEqual(run.remaining, [1000, 5000] + list(range(10000, 110001, 10000)))
            self.assertEqual((run.checkpoint_episodes, run.final_episodes), (30, 100))
            self.assertEqual(json.loads((run.output_dir / "settings.json").read_text())["budget"], 110000)
            for i in range(30):
                run.episode_finished(training_steps=0, episode_id=i, length=1200,
                                     discounted_return=0, outcome="loss", truncated=False)
            self.assertEqual(run.phase, "train")
            with run.batches_csv.open() as f:
                row = next(csv.DictReader(f))
                self.assertEqual((len(row), row["draws"]), (13, "30"))


if __name__ == "__main__":
    unittest.main()
