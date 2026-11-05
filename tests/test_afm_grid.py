"""Check the scientific grid and launcher behavior without importing PyTorch."""
import ast
import copy
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_afm_grid as grid


class GridTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(grid.DEFAULT_CONFIG.read_text())
        self.plan = grid.build_plan(self.config)

    def test_exact_41_combinations_and_unique_directories(self):
        self.assertEqual(self.plan["run_count"], 41)
        self.assertEqual(self.plan["group_counts"], {
            "wrf_condition_none": 3, "wrf_condition_wrf": 3,
            "wrf_encoder_condition_none": 16,
            "wrf_encoder_condition_wrf": 16, "noise_condition_wrf": 3,
        })
        self.assertEqual(len({run["output_dir"] for run in self.plan["runs"]}), 41)
        self.assertTrue(all(run["sigma_ema_beta"] == 0.9 for run in self.plan["runs"]))

    def test_fixed_initials_have_no_encoder_sweep_or_penalty(self):
        fixed = [run for run in self.plan["runs"] if run["initial"] != "wrf_encoder"]
        self.assertEqual(len(fixed), 9)
        for group in {run["group"] for run in fixed}:
            rows = [run for run in fixed if run["group"] == group]
            self.assertEqual({run["velocity_dropout"] for run in rows}, {0, 0.1, 0.2})
        for run in fixed:
            self.assertEqual(run["encoder_penalty_lambda"], 0)
            self.assertIsNone(run["encoder_dropout"])
            self.assertNotIn("--encoder-dropout", run["command"])
            self.assertNotIn("--encoder-weight", run["command"])

    def test_learned_initials_cover_full_cartesian_product(self):
        expected = set(itertools.product((0, 0.2, 0.5, 1), (0, 0.1), (0, 0.1)))
        for condition in ("none", "wrf"):
            rows = [run for run in self.plan["runs"]
                    if run["initial"] == "wrf_encoder" and run["velocity_condition"] == condition]
            self.assertEqual({
                (run["encoder_penalty_lambda"], run["encoder_dropout"], run["velocity_dropout"])
                for run in rows
            }, expected)
            for run in rows:
                command = run["command"]
                self.assertEqual(command[command.index("--encoder-weight") + 1], "trained")

    def test_commands_match_declared_parameters_and_existing_trainer_options(self):
        trainer = Path(self.plan["trainer_script"])
        tree = ast.parse(trainer.read_text())
        accepted = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                accepted.update(arg.value for arg in node.args
                                if isinstance(arg, ast.Constant) and isinstance(arg.value, str))
                if any(isinstance(keyword.value, ast.Attribute) and keyword.value.attr == "BooleanOptionalAction"
                       for keyword in node.keywords):
                    accepted.update("--no-" + arg.value[2:] for arg in node.args
                                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                                    and arg.value.startswith("--"))
        for run in self.plan["runs"]:
            command = run["command"]
            flags = [part for part in command if part.startswith("--")]
            self.assertEqual(len(flags), len(set(flags)))
            self.assertTrue(set(flags) <= accepted, set(flags) - accepted)
            for flag, key in (
                ("--sigma-ema-beta", "sigma_ema_beta"),
                ("--encoder-penalty-lambda", "encoder_penalty_lambda"),
                ("--velocity-dropout", "velocity_dropout"),
            ):
                self.assertEqual(float(command[command.index(flag) + 1]), run[key])
            if run["encoder_dropout"] is not None:
                self.assertEqual(float(command[command.index("--encoder-dropout") + 1]), run["encoder_dropout"])
            self.assertIn("--inference-next", flags)
            for flag, expected in (
                ("--epochs", "3000"), ("--fair-eval-interval", "1"),
                ("--train-time-samples", "8"), ("--learning-rate", "0.001"),
                ("--encoder-learning-rate", "0.001"), ("--lr-decay", "cosine"),
                ("--lr-min-ratio", "0.01"), ("--sampler", "rk4"), ("--steps", "100"),
            ):
                self.assertEqual(command[command.index(flag) + 1], expected)
            self.assertEqual(command[command.index("--output-dir") + 1], run["output_dir"])

    def test_custom_config_resolves_project_relative_to_its_own_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            config_dir = Path(temporary) / "project/configs"
            config_dir.mkdir(parents=True)
            config = copy.deepcopy(self.config)
            plan = grid.build_plan(config, config_dir=config_dir)
            self.assertEqual(Path(plan["project_dir"]), config_dir.parent)
            self.assertEqual(Path(plan["arrays_dir"]), config_dir.parent / "data/arrays_1980_2022")

    def test_invalid_grid_and_shared_overrides_are_rejected(self):
        for section, key, value in (
            ("fixed_initial", "encoder_penalty_lambda", 0.2),
            ("fixed_initial", "velocity_dropout", [0, 0]),
            ("learned_initial", "encoder_dropout", [1]),
            ("learned_initial", "encoder_penalty_lambda", [float("nan")]),
            ("common", "encoder_dropout", 0.9),
            ("common", "sigma_ema_beta", 0.1),
                ("common", "lr_min_ratio", -0.01),
                ("common", "lr_decay", "unknown"),
        ):
            config = copy.deepcopy(self.config)
            config[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                grid.build_plan(config)
        config = copy.deepcopy(self.config)
        config["sigma_ema_beta"] = 1.1
        with self.assertRaises(ValueError):
            grid.build_plan(config)

    def test_preview_exports_manifest_without_creating_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "results"
            manifest = root / "review/plan.json"
            commands = root / "review/commands.txt"
            result = subprocess.run([
                sys.executable, str(Path(grid.__file__)), "--output-root", str(output),
                "--write-manifest", str(manifest), "--write-commands", str(commands),
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(output.exists())
            self.assertEqual(json.loads(manifest.read_text())["run_count"], 41)
            self.assertEqual(len(commands.read_text().splitlines()), 41)

    def test_selected_execution_logs_and_refuses_existing_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "project"
            (project / "scripts").mkdir(parents=True)
            trainer = project / "scripts/train_cnn_afm_mlp.py"
            trainer.write_text("print('fake trainer completed; no model was trained')\n")
            arrays = root / "arrays"
            arrays.mkdir()
            for name in grid.TRAINING_FILES + grid.INFERENCE_FILES:
                (arrays / name).touch()
            command = [
                sys.executable, str(Path(grid.__file__)), "--execute", "--run-id", "1",
                "--project-dir", str(project), "--arrays-dir", str(arrays),
                "--trainer-script", str(trainer),
                "--output-root", str(root / "results"), "--python", sys.executable,
            ]
            first = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            statuses = list((root / "results").glob("*/*/run_status.json"))
            self.assertEqual(len(statuses), 1)
            status_path = statuses[0]
            self.assertEqual(json.loads(status_path.read_text())["state"], "completed")
            self.assertIn("fake trainer completed", status_path.with_name("train.log").read_text())
            saved = json.loads(status_path.with_name("run_config.json").read_text())
            self.assertEqual(saved["sigma_ema_beta"], 0.9)
            before = status_path.read_text()
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("Output already exists", second.stderr)
            self.assertEqual(status_path.read_text(), before)

    def test_invalid_run_selection_has_no_outputs(self):
        for selected in (["0"], ["42"], ["1", "1"]):
            with tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / "results"
                result = subprocess.run([
                    sys.executable, str(Path(grid.__file__)), "--execute",
                    "--output-root", str(output), "--run-id", *selected,
                ], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
