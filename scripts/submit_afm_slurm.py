#!/usr/bin/env python3
"""Generate individual Slurm jobs and fill the user's available submission slots."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import getpass
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time

import run_afm_grid as grid

PROFILES = {
    "basic": {"account": "basic_iss", "qos": "basic_qos", "limit": 5, "time": "1-00:00:00"},
    "pi": {"account": "pi_iss", "qos": "pi_qos", "limit": 10, "time": "7-00:00:00"},
}


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_state(path, config_path):
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    state = json.loads(path.read_text()) if path.exists() else {
        "schema_version": 1, "config_sha256": digest, "runs": {}}
    if state["config_sha256"] != digest:
        raise RuntimeError("Configuration changed; use a new submission directory and output root.")
    uncertain = [key for key, row in state["runs"].items() if row["state"] != "submitted"]
    if uncertain:
        raise RuntimeError(f"Uncertain submissions {uncertain}; inspect the queue/state before retrying.")
    return state


@contextmanager
def submission_lock(root):
    lock = root / ".submit_lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError(f"Another submitter is active, or its lock remains: {lock}")
    try:
        (lock / "owner.json").write_text(json.dumps({
            "hostname": socket.gethostname(), "started_at_utc": datetime.now(timezone.utc).isoformat()}))
        yield
    finally:
        (lock / "owner.json").unlink(missing_ok=True)
        lock.rmdir()


def user_job_count(user):
    result = subprocess.run(["squeue", "--noheader", "--array", "--user", user, "--format=%i"],
                            text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"Queue query failed; no new jobs submitted:\n{result.stderr.strip()}")
    return sum(bool(line.strip()) for line in result.stdout.splitlines())


class QuotaChanged(Exception):
    pass


def submit_job(script):
    result = subprocess.run(["sbatch", "--parsable", str(script)], text=True,
                            capture_output=True, check=False)
    if result.returncode:
        if "QOSMaxSubmitJobPerUserLimit" in result.stderr:
            raise QuotaChanged(result.stderr.strip())
        raise RuntimeError(f"Submission failed:\n{result.stderr.strip()}")
    job_id = result.stdout.strip().split(";", 1)[0]
    if not job_id.isdigit():
        raise RuntimeError(f"Unexpected sbatch response; inspect the queue: {result.stdout!r}")
    return job_id


def fill_slots(state, state_path, scripts, *, occupied, limit, submit=submit_job):
    slots, submitted = max(0, limit - occupied), 0
    for number, script in scripts.items():
        key = str(number)
        if key in state["runs"]:
            continue
        if submitted >= slots:
            break
        state["runs"][key] = {"state": "submitting", "script": str(script),
                              "requested_at_utc": datetime.now(timezone.utc).isoformat()}
        write_json(state_path, state)
        try:
            job_id = submit(script)
        except QuotaChanged:
            del state["runs"][key]
            write_json(state_path, state)
            print("Submit quota changed; waiting for the next queue check.", flush=True)
            break
        except BaseException as error:
            state["runs"][key].update(state="uncertain", error=str(error))
            write_json(state_path, state)
            raise
        state["runs"][key].update(state="submitted", job_id=job_id)
        write_json(state_path, state)
        submitted += 1
        print(f"Experiment {number:03d} submitted: Job ID {job_id}", flush=True)
    return submitted


def prepare_jobs(config_path, root, profile_name, python, *, user, overrides=None,
                 partition="defq", maps_dir=None, run_ids=None):
    config_path, root = Path(config_path).resolve(), Path(root).resolve()
    config = json.loads(config_path.read_text())
    for key, value in (overrides or {}).items():
        if value is not None:
            config[key] = str(Path(value).expanduser().resolve())
    plan = grid.build_plan(config, str(Path(python).resolve()), config_dir=config_path.parent)
    profile = PROFILES[profile_name]
    selected = set(run_ids) if run_ids else {run["number"] for run in plan["runs"]}
    if not selected or not selected <= set(range(1, plan["run_count"] + 1)):
        raise ValueError(f"Run IDs must be from 1 to {plan['run_count']}")
    effective = {**config, **{key: plan[key] for key in ("project_dir", "arrays_dir", "output_root")},
                 "trainer_script": plan["trainer_script"], "common": plan["common"]}
    encoded = json.dumps(effective, indent=2) + "\n"
    root.mkdir(parents=True, exist_ok=True)
    frozen_config = root / "config.json"
    if frozen_config.exists() and frozen_config.read_text() != encoded:
        raise RuntimeError("Submission config differs; use --submission-dir and --output-root for a new run.")
    frozen_config.write_text(encoded)
    logs, jobs = root / "logs", root / "jobs"
    logs.mkdir(exist_ok=True)
    jobs.mkdir(exist_ok=True)
    maps = Path(maps_dir).resolve() if maps_dir else Path(plan["project_dir"]) / ".cache/cartopy"
    wrapper = Path(plan["project_dir"]) / "slurm/run_afm_experiment.sh"
    if not wrapper.is_file():
        raise FileNotFoundError(wrapper)
    scripts = {}
    for run in plan["runs"]:
        number = run["number"]
        if number not in selected:
            continue
        script = jobs / f"afm_{number:03d}.sbatch"
        directives = {
            "job-name": f"afm{number:03d}", "account": profile["account"],
            "partition": partition, "qos": profile["qos"], "nodes": 1,
            "ntasks": 1, "gres": "gpu:1", "cpus-per-task": 8, "mem": "32G",
            "time": profile["time"], "chdir": plan["project_dir"],
            "output": str(logs / f"afm{number:03d}_%j.out"),
            "error": str(logs / f"afm{number:03d}_%j.err"),
        }
        lines = ["#!/usr/bin/env bash"]
        lines.extend(f"#SBATCH --{key}={shlex.quote(str(value))}" for key, value in directives.items())
        lines.extend(("#SBATCH --no-requeue", "", "set -euo pipefail"))
        if plan["source_commit"]:
            lines.append("export AFM_SOURCE_COMMIT=" + shlex.quote(plan["source_commit"]))
        lines.append("exec " + shlex.join(["bash", str(wrapper), str(frozen_config),
                                           str(Path(python).resolve()), str(number), str(maps)]))
        script.write_text("\n".join(lines) + "\n")
        scripts[number] = script
    write_json(root / "plan.json", {"user": user, "profile": profile_name, **plan})
    return scripts, frozen_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--profile", choices=PROFILES, default="basic")
    parser.add_argument("--config", type=Path, default=grid.DEFAULT_CONFIG)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--arrays-dir", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--submission-dir", type=Path)
    parser.add_argument("--maps-dir", type=Path)
    parser.add_argument("--partition", default="defq")
    parser.add_argument("--run-id", type=int, nargs="+")
    parser.add_argument("--poll-seconds", type=int, default=60)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--prepare-only", action="store_true", help="Generate jobs without contacting Slurm (default)")
    args = parser.parse_args(argv)
    if args.poll_seconds < 10:
        parser.error("--poll-seconds must be at least 10")
    try:
        user = getpass.getuser()
        project = Path(__file__).resolve().parents[1]
        root = (args.submission_dir or project / ".slurm_submissions" / f"{args.profile}_{user}").resolve()
        root.mkdir(parents=True, exist_ok=True)
        with submission_lock(root):
            scripts, config = prepare_jobs(args.config, root, args.profile, args.python, user=user,
                overrides={"arrays_dir": args.arrays_dir, "output_root": args.output_root},
                partition=args.partition, maps_dir=args.maps_dir, run_ids=args.run_id)
            print(f"Prepared {len(scripts)} individual jobs for {user}: {root}", flush=True)
            if not (args.watch or args.once):
                print("No jobs submitted. Use --watch for continuous refill or --once for one batch.")
                return
            for command in ("squeue", "sbatch"):
                if shutil.which(command) is None:
                    raise RuntimeError(f"Command not found: {command}")
            state_path = root / "submission_state.json"
            state = load_state(state_path, config)
            limit = PROFILES[args.profile]["limit"]
            while not all(str(number) in state["runs"] for number in scripts):
                occupied = user_job_count(user)
                print(f"Your queued/running jobs: {occupied}; submit limit: {limit}", flush=True)
                fill_slots(state, state_path, scripts, occupied=occupied, limit=limit)
                if args.once or all(str(number) in state["runs"] for number in scripts):
                    break
                time.sleep(args.poll_seconds)
            print("Submission pass finished; accepted jobs may still be queued or running.", flush=True)
    except KeyboardInterrupt:
        print("\nWatcher stopped; accepted jobs keep running.", flush=True)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
