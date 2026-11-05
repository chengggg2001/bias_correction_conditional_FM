"""Numerical scheduler checks and a tiny CPU-only synthetic trainer check."""
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lr_schedule import cosine_multiplier, learning_rates, make_lr_scheduler

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "scripts"


class LearningRateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def optimizer(self):
        velocity = torch.nn.Parameter(torch.tensor(1.0))
        encoder = torch.nn.Parameter(torch.tensor(1.0))
        return torch.optim.AdamW([
            {"params": [velocity], "lr": 0.001, "name": "velocity"},
            {"params": [encoder], "lr": 0.001, "name": "encoder"},
        ])

    def test_cosine_endpoints_and_no_restart(self):
        self.assertEqual(cosine_multiplier(0, 100, 0.01), 1.0)
        self.assertAlmostEqual(cosine_multiplier(50, 100, 0.01), 0.505)
        self.assertAlmostEqual(cosine_multiplier(100, 100, 0.01), 0.01)
        self.assertEqual(cosine_multiplier(200, 100, 0.01), 0.01)
        factors = [cosine_multiplier(epoch, 100, 0.01) for epoch in range(101)]
        self.assertTrue(all(a >= b for a, b in zip(factors, factors[1:])))
        for epochs, floor in ((0, 0.01), (10, -1), (10, 1.1), (10, math.nan)):
            with self.subTest(epochs=epochs, floor=floor), self.assertRaises(ValueError):
                cosine_multiplier(0, epochs, floor)

    def test_both_parameter_groups_decay_and_resume_exactly(self):
        optimizer = self.optimizer()
        scheduler, config = make_lr_scheduler(optimizer, "cosine", 4, 0.01)
        self.assertEqual(learning_rates(optimizer), {"velocity": 0.001, "encoder": 0.001})
        for _ in range(2):
            optimizer.step()
            scheduler.step()
        payload = {
            "optimizer_state": copy.deepcopy(optimizer.state_dict()),
            "lr_scheduler_state": copy.deepcopy(scheduler.state_dict()),
            "lr_scheduler_config": config,
        }
        self.assertAlmostEqual(learning_rates(optimizer)["velocity"], 0.000505)
        restored_optimizer = self.optimizer()
        # The new epochs argument must not reset the original four-epoch horizon.
        restored_scheduler, restored_config = make_lr_scheduler(
            restored_optimizer, "cosine", 1, 0.01, payload
        )
        restored_optimizer.load_state_dict(payload["optimizer_state"])
        restored_scheduler.load_state_dict(payload["lr_scheduler_state"])
        self.assertEqual(restored_config, config)
        for _ in range(4):
            optimizer.step()
            scheduler.step()
            restored_optimizer.step()
            restored_scheduler.step()
            self.assertEqual(learning_rates(optimizer), learning_rates(restored_optimizer))
            self.assertEqual(restored_scheduler.last_epoch, scheduler.last_epoch)
        for rate in learning_rates(optimizer).values():
            self.assertAlmostEqual(rate, 0.00001)

    def test_resume_rejects_incompatible_schedule(self):
        optimizer = self.optimizer()
        _, config = make_lr_scheduler(optimizer, "cosine", 100, 0.01)
        saved = {"lr_scheduler_config": config, "lr_scheduler_state": {}}
        for mode, floor, payload in (
            ("none", 0.01, saved), ("cosine", 0.1, saved),
            ("cosine", 0.01, {"epoch": 5}),
        ):
            with self.subTest(mode=mode, floor=floor), self.assertRaises(ValueError):
                make_lr_scheduler(self.optimizer(), mode, 100, floor, payload)

    def test_synthetic_training_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory(prefix="afm_lr_smoke_") as temporary:
            root = Path(temporary)
            arrays = root / "arrays"
            arrays.mkdir()
            random = np.random.default_rng(42)
            np.save(arrays / "dates.npy", np.array([
                "1980-01-01", "2020-12-31", "2021-01-01", "2022-01-01",
            ], dtype="datetime64[D]"))
            np.save(arrays / "wrf_21ch_xesmf_bilinear_float16.npy",
                    random.uniform(0.1, 3, size=(4, 21, 8, 8)).astype(np.float16))
            np.save(arrays / "tccip_005_vector.npy",
                    random.uniform(0, 20, size=(4, 64)).astype(np.float32))
            np.save(arrays / "tccip_005_valid_mask.npy", np.ones((8, 8), dtype=bool))
            output = root / "output"
            command = [
                sys.executable, "-B", str(ROOT / "train_cnn_afm_mlp.py"),
                "--source-project-dir", str(PROJECT),
                "--arrays-dir", str(arrays), "--output-dir", str(output),
                "--initial", "wrf_encoder", "--velocity-condition", "wrf",
                "--wrf-input", "wrf_regridded", "--velocity-model", "cnn",
                "--encoder-base-channels", "4", "--velocity-base-channels", "8",
                "--depth", "2", "--epochs", "2", "--batch-size", "1",
                "--num-workers", "0", "--train-time-samples", "8",
                "--learning-rate", "0.001", "--encoder-learning-rate", "0.001",
                "--encoder-dropout", "0", "--velocity-dropout", "0",
                "--encoder-penalty-lambda", "0.2", "--base-noise-std", "1",
                "--sigma-update-interval", "0", "--fair-eval-samples", "1",
                "--fair-eval-interval", "1", "--mc-eval-samples", "1",
                "--max-train-batches", "1", "--max-val-batches", "1",
                "--lr-decay", "cosine", "--lr-min-ratio", "0.01",
                "--sampler", "rk4", "--steps", "100", "--no-inference-next",
            ]
            environment = {
                **os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
                "MPLCONFIGDIR": str(root / "matplotlib"),
            }
            result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            history = json.loads((output / "history.json").read_text())
            self.assertEqual(len(history), 2)
            for key in ("learning_rate", "encoder_learning_rate"):
                self.assertAlmostEqual(history[0][key], 0.001)
                self.assertAlmostEqual(history[1][key], 0.000505)
            self.assertAlmostEqual(history[-1]["learning_rates_next_epoch"]["velocity"], 0.00001)
            self.assertTrue((output / "learning_rate_curve.png").is_file())
            checkpoint_path = output / "lowest_sigma.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["lr_scheduler_config"], {
                "mode": "cosine", "epochs": 2, "min_ratio": 0.01,
            })
            self.assertEqual(checkpoint["lr_scheduler_state"]["last_epoch"], checkpoint["epoch"])
            self.assertEqual(checkpoint["training_args"]["train_time_samples"], 8)
            self.assertEqual(checkpoint["training_args"]["sampler"], "rk4")
            self.assertEqual(checkpoint["training_args"]["steps"], 100)
            saved_epoch = checkpoint["epoch"]
            resumed_command = command.copy()
            resumed_command[resumed_command.index("--epochs") + 1] = "1"
            resumed_command.extend(("--resume-checkpoint", str(checkpoint_path)))
            result = subprocess.run(resumed_command, env=environment, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            resumed = json.loads((output / "history.json").read_text())
            self.assertEqual(resumed[-1]["epoch"], saved_epoch + 1)
            expected = 0.001 * cosine_multiplier(saved_epoch, 2, 0.01)
            self.assertAlmostEqual(resumed[-1]["learning_rate"], expected)
            self.assertAlmostEqual(resumed[-1]["encoder_learning_rate"], expected)


if __name__ == "__main__":
    unittest.main()
