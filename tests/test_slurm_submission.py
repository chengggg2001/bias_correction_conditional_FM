"""Exercise generated Slurm scripts and quota handling without contacting Slurm."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_afm_grid as grid
import submit_afm_slurm as submitter


class SlurmSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.project = self.root / "hchuang/project"
        (self.project / "configs").mkdir(parents=True)
        (self.project / "slurm").mkdir()
        (self.project / "slurm/run_afm_experiment.sh").write_text("#!/bin/bash\n")
        self.config = self.project / "configs/grid.json"
        config = json.loads(grid.DEFAULT_CONFIG.read_text())
        self.config.write_text(json.dumps(config))
        self.submission = self.root / "submission"
        self.submission.mkdir()
        self.state = {"schema_version": 1, "config_sha256": "test", "runs": {}}
        self.state_path = self.submission / "submission_state.json"
        self.scripts = {i: self.submission / f"{i}.sbatch" for i in range(1, 42)}

    def test_pi_scripts_use_new_checkout_paths_and_full_configuration(self):
        training_python = self.project / "env/bin/python"
        scripts, config = submitter.prepare_jobs(self.config, self.submission, "pi", str(training_python), user="hchuang")
        self.assertEqual(len(scripts), 41)
        for number, path in scripts.items():
            text = path.read_text()
            for flag in ("--account=pi_iss", "--qos=pi_qos", "--time=7-00:00:00", "--gres=gpu:1"):
                self.assertIn(flag, text)
            self.assertNotIn("/home/peter102723", text)
            self.assertIn(str(self.project), text)
            result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        frozen = json.loads(config.read_text())
        self.assertEqual(frozen["common"]["epochs"], 3000)
        self.assertEqual(frozen["common"]["fair_eval_interval"], 1)
        self.assertEqual(frozen["output_root"], str(self.project / "runs/comparison_001"))
        # A native trainer must not receive the staging-only source-project flag.
        plan = grid.build_plan(frozen)
        self.assertNotIn("--source-project-dir", plan["runs"][0]["command"])

    def test_basic_profile_and_selected_run_numbers(self):
        scripts, _ = submitter.prepare_jobs(self.config, self.submission, "basic", sys.executable,
                                            user="someone", run_ids=[7, 41])
        self.assertEqual(set(scripts), {7, 41})
        self.assertIn("--qos=basic_qos", scripts[7].read_text())
        self.assertIn("--time=1-00:00:00", scripts[7].read_text())

    def test_changed_frozen_configuration_is_rejected(self):
        submitter.prepare_jobs(self.config, self.submission, "pi", sys.executable, user="hchuang")
        config = json.loads(self.config.read_text())
        config["common"]["epochs"] = 123
        self.config.write_text(json.dumps(config))
        with self.assertRaisesRegex(RuntimeError, "differs"):
            submitter.prepare_jobs(self.config, self.submission, "pi", sys.executable, user="hchuang")

    def test_existing_three_jobs_leave_seven_pi_slots(self):
        accepted = []
        def fake(script):
            accepted.append(script)
            return str(1000 + len(accepted))
        with redirect_stdout(io.StringIO()):
            submitted = submitter.fill_slots(self.state, self.state_path, self.scripts,
                                             occupied=3, limit=10, submit=fake)
        self.assertEqual(submitted, 7)
        self.assertEqual(len(self.state["runs"]), 7)

    def test_full_queue_does_not_submit(self):
        def forbidden(_):
            self.fail("sbatch must not be called")
        self.assertEqual(submitter.fill_slots(self.state, self.state_path, self.scripts,
                                             occupied=5, limit=5, submit=forbidden), 0)

    def test_restart_skips_recorded_submissions(self):
        self.state["runs"]["1"] = {"state": "submitted", "job_id": "1001"}
        accepted = []
        with redirect_stdout(io.StringIO()):
            submitter.fill_slots(self.state, self.state_path, self.scripts, occupied=4, limit=5,
                                  submit=lambda script: accepted.append(script) or "1002")
        self.assertEqual(accepted, [self.scripts[2]])

    def test_quota_race_is_not_recorded_as_accepted(self):
        def changed(_):
            raise submitter.QuotaChanged("QOSMaxSubmitJobPerUserLimit")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(submitter.fill_slots(self.state, self.state_path, self.scripts,
                occupied=0, limit=5, submit=changed), 0)
        self.assertEqual(self.state["runs"], {})

    def test_ambiguous_submission_blocks_blind_retry(self):
        def uncertain(_):
            raise RuntimeError("connection lost")
        with self.assertRaises(RuntimeError):
            submitter.fill_slots(self.state, self.state_path, self.scripts, occupied=0, limit=5, submit=uncertain)
        config = self.submission / "config.json"
        config.write_text("{}")
        self.state["config_sha256"] = __import__("hashlib").sha256(config.read_bytes()).hexdigest()
        submitter.write_json(self.state_path, self.state)
        with self.assertRaisesRegex(RuntimeError, "Uncertain"):
            submitter.load_state(self.state_path, config)

    def test_query_failure_does_not_look_like_an_empty_queue(self):
        result = subprocess.CompletedProcess([], 1, "", "controller unavailable")
        with patch.object(submitter.subprocess, "run", return_value=result), self.assertRaises(RuntimeError):
            submitter.user_job_count("hchuang")

    def test_array_elements_are_counted_separately(self):
        result = subprocess.CompletedProcess([], 0, "100_1\n100_2\n101\n", "")
        with patch.object(submitter.subprocess, "run", return_value=result) as command:
            self.assertEqual(submitter.user_job_count("hchuang"), 3)
        self.assertIn("--array", command.call_args.args[0])

    def test_second_watcher_lock_is_rejected(self):
        with submitter.submission_lock(self.submission):
            with self.assertRaises(RuntimeError), submitter.submission_lock(self.submission):
                pass

    def test_prepare_only_never_calls_a_slurm_controller(self):
        with patch.object(submitter.getpass, "getuser", return_value="hchuang"), \
                patch.object(grid, "source_commit", return_value=None), \
                patch.object(submitter.subprocess, "run", side_effect=AssertionError("no controller calls")), \
                redirect_stdout(io.StringIO()):
            submitter.main(["--profile", "pi", "--config", str(self.config),
                            "--submission-dir", str(self.submission), "--prepare-only"])
        self.assertEqual(len(list((self.submission / "jobs").glob("*.sbatch"))), 41)

    def test_watcher_submits_all_41_without_duplicates(self):
        real_fill = submitter.fill_slots
        accepted = []
        def refill(state, state_path, scripts, **kwargs):
            def fake(script):
                accepted.append(script)
                return str(2000 + len(accepted))
            return real_fill(state, state_path, scripts, submit=fake, **kwargs)
        with patch.object(submitter.getpass, "getuser", return_value="hchuang"), \
                patch.object(grid, "source_commit", return_value=None), \
                patch.object(submitter.shutil, "which", return_value="slurm"), \
                patch.object(submitter, "user_job_count", return_value=0), \
                patch.object(submitter, "fill_slots", side_effect=refill), \
                patch.object(submitter.time, "sleep") as sleep, redirect_stdout(io.StringIO()):
            submitter.main(["--profile", "pi", "--config", str(self.config),
                            "--submission-dir", str(self.submission), "--watch"])
        self.assertEqual(len(accepted), 41)
        self.assertEqual(len(set(accepted)), 41)
        self.assertEqual(sleep.call_count, 4)


if __name__ == "__main__":
    unittest.main()
