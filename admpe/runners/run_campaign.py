"""Schedule one experiment per GPU and one GP fit on the CPU.

Run from the workspace with its Python interpreter:
    .venv/bin/python -m admpe.runners.run_campaign --dry-run
    .venv/bin/python -m admpe.runners.run_campaign
    .venv/bin/python -m admpe.runners.run_campaign --status

Repeat the run command to resume. Interrupted fits restart from the beginning;
completed fits are reused. Failed jobs need --retry-failed.
"""

import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import tomllib


from admpe.runners.run_campaign_job import find_completed_result, read_json, write_json

REPO = Path(__file__).resolve().parents[2]
EXPERIMENT_CONFIG_ROOT = REPO / "experiment_configs"


def show_finished_experiments(config):
    """Print completed/expected counts and return one record per completed job.

    Proposed addition to run_campaign.py, using its existing helpers and REPO.
    Accepts an already parsed TOML configuration. Reads metadata and checks
    required artifact files, without loading models or starting experiments.
    """
    jobs = build_jobs(config)
    jobs_by_id = {job["id"]: job for job in jobs}

    # Allow a subset of the saved campaign, but reject changed job settings.
    plan_path = REPO / "data/campaigns" / config["exp_name"] / "plan.json"
    if plan_path.is_file():
        saved_jobs = {job["id"]: job for job in read_json(plan_path)["jobs"]}
        for job in jobs:
            if job["id"] in saved_jobs and job != saved_jobs[job["id"]]:
                raise ValueError(f"Config settings differ from the saved plan: {job['id']}")

    expected_counts = Counter()
    finished_counts = Counter()
    completed_paths = {}
    finished = []

    for job in jobs:
        settings = dict(job["settings"])
        dependency = job["depends_on"]
        excitation = jobs_by_id[dependency] if dependency else job
        system = settings["system_name"]
        objective = excitation["settings"]["excitation_objective"]
        experiment = "excitation" if job["kind"] == "excitation" else settings["model_type"]
        group = (system, objective, experiment)
        expected_counts[group] += 1

        root_name = "excitation_experiments" if job["kind"] == "excitation" else "modeling_experiments"
        settings["output_root"] = str(REPO / "data" / root_name)
        if dependency:
            dataset_path = completed_paths.get(dependency)
            if dataset_path is None:
                continue
            settings["dataset_paths"] = [dataset_path]

        path = find_completed_result(job["kind"], settings)
        if path is None:
            continue

        metadata = read_json(Path(path) / "experiment.json")
        completed_paths[job["id"]] = path
        finished_counts[group] += 1
        finished.append(
            dict(
                job_id=job["id"],
                kind=job["kind"],
                system=system,
                objective=objective,
                model=settings["model_type"],
                excitation_seed=excitation["settings"]["seeds"][0],
                model_seed=settings["seeds"][0] if dependency else None,
                elapsed_seconds=metadata.get("elapsed_seconds"),
                path=path,
            )
        )

    print(f"Campaign: {config['exp_name']}")
    print(f"Finished: {len(finished)} / {len(jobs)} jobs\n")
    print(f"{'System':<14} {'Objective':<30} {'Experiment':<22} {'Finished':>8} {'Expected':>8}")
    for group, expected in expected_counts.items():
        system, objective, experiment = group
        print(f"{system:<14} {objective:<30} {experiment:<22} {finished_counts[group]:>8} {expected:>8}")

    return finished


def build_jobs(config):
    """Expand the configuration into excitations and their dependent fits."""
    jobs = []
    for system in config["systems"]:
        for objective in config["objectives"]:
            for seed in config["excitation"]["seeds"]:
                name = f"{system}-{objective}-seed{seed}"
                settings = deepcopy(config["excitation"])
                settings.update(
                    system_name=system,
                    excitation_objective=objective,
                    seeds=[seed],
                    exp_name=settings.get("exp_name", config["exp_name"]),
                )
                jobs.append(
                    dict(id=f"excite-{name}", kind="excitation", device="gpu", depends_on=None, settings=settings)
                )
                for model in config["models"].values():
                    settings = deepcopy(model)
                    overrides = settings.pop("by_system", {}).get(system, {})
                    for key, values in overrides.items():
                        settings.setdefault(key, {}).update(values)
                    for model_seed in model["seeds"]:
                        fit = dict(settings, system_name=system, seeds=[model_seed], exp_name=config["exp_name"])
                        model_type = model["model_type"]
                        jobs.append(
                            dict(
                                id=f"{model_type}-{name}-fitseed{model_seed}",
                                kind="modeling",
                                depends_on=f"excite-{name}",
                                device="cpu" if model_type == "gp_transition" else "gpu",
                                settings=fit,
                            )
                        )
    if not jobs or len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("Choose nonempty, unique systems, objectives, and seeds.")
    # Generating datasets first keeps all GPUs busy; CPU fits can overlap.
    excitations = [job for job in jobs if job["kind"] == "excitation"]
    models = [job for job in jobs if job["kind"] == "modeling"]
    return excitations + models


def make_slots(hardware):
    """Reserve CPU threads for each GPU, then give the rest to one CPU fit."""
    gpu_ids = hardware["gpus"]
    if gpu_ids == "auto":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            gpu_ids = [] if visible in ("", "-1") else visible.split(",")
        else:
            result = subprocess.run(
                ["nvidia-smi", "-L"],
                check=True,
                text=True,
                capture_output=True,
                timeout=10,
            )

            devices = {}
            current_gpu = None

            for line in result.stdout.splitlines():
                match = re.search(r"\(UUID: ((?:GPU|MIG)-[^)]+)\)", line)
                if match is None:
                    continue

                uuid = match.group(1)
                if line.startswith("GPU "):
                    current_gpu = uuid
                    devices[current_gpu] = []
                elif line.lstrip().startswith("MIG ") and current_gpu is not None:
                    devices[current_gpu].append(uuid)

            gpu_ids = [uuid for parent, instances in devices.items() for uuid in (instances or [parent])]

    if not isinstance(gpu_ids, list) or len(set(map(str, gpu_ids))) != len(gpu_ids):
        raise ValueError("hardware.gpus must be 'auto' or a list of distinct GPU IDs.")
    cores = sorted(os.sched_getaffinity(0))
    per_gpu = hardware["cpu_threads_per_gpu"]
    if per_gpu < 1:
        raise ValueError("cpu_threads_per_gpu must be positive.")
    if gpu_ids:
        per_gpu = min(per_gpu, (len(cores) - 1) // len(gpu_ids))
        if per_gpu < 1:
            raise ValueError("Use fewer GPUs; each worker needs at least one CPU thread.")
    slots = []
    for gpu in gpu_ids:
        slots.append(dict(name=f"gpu-{gpu}", device="gpu", gpu=str(gpu), cores=cores[:per_gpu]))
        cores = cores[per_gpu:]
    slots.append(dict(name="cpu", device="cpu", gpu=None, cores=cores))
    return slots


def input_signature(config):
    """Detect changed code, dependencies, or reference data when resuming."""
    paths = []
    packages = [REPO / "admpe", REPO.parent / "DMPE/dmpe", REPO.parent / "exciting-environments/exciting_environments"]
    for package in packages:
        paths.extend(path for path in package.rglob("*.py") if ".ipynb_checkpoints" not in path.parts)
    paths.extend((REPO / "data/safely_excitable_sets").glob("*.npz"))
    validation = REPO / "data/validation_trajectories/safely_excitable_trajectories"
    for path in validation.rglob("experiment.json"):
        metadata = read_json(path)
        if metadata.get("status") == "completed" and metadata.get("system_name") in config["systems"]:
            paths.extend([path, path.parent / metadata.get("dataset_file", "dataset.npz")])
    lockfile = REPO.parent / "uv.lock"
    if lockfile.is_file():
        paths.append(lockfile)
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(REPO.parent)).encode())
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def stop_campaign(signum, frame):
    """Let the scheduler's cleanup handle both Ctrl+C and termination."""
    raise KeyboardInterrupt


def check_validation_data(config):
    """Check the rollout datasets that modeling jobs will actually load."""
    from admpe.data_management import _select_sequence_paths

    root = REPO / "data/validation_trajectories/safely_excitable_trajectories"
    checked = []

    for job in build_jobs(config):
        if job["kind"] != "modeling":
            continue

        settings = job["settings"]
        if not settings.get("perform_validation"):
            continue

        system = settings["system_name"]
        identifiers = settings.get("validation_data_identifiers")

        if identifiers is None:
            metric = settings.get("selection_metric") or ""
            if metric.startswith("rollout_"):
                raise ValueError(
                    f"{system}/{settings['model_type']}: rollout validation " "requires validation_data_identifiers."
                )
            continue

        selection = (system, identifiers)
        if selection in checked:
            continue

        paths = _select_sequence_paths(system, identifiers, root)
        for path in paths:
            metadata = read_json(path / "experiment.json")
            archive = path / metadata.get("dataset_file", "dataset.npz")
            if not archive.is_file():
                raise FileNotFoundError(f"Missing validation data: {archive}")

        checked.append(selection)


def start_job(job, slot, states, directory, lock_fd):
    """Write the job request and launch a fresh process with isolated devices."""
    job_dir = directory / job["id"]
    job_dir.mkdir(exist_ok=True)
    settings = deepcopy(job["settings"])
    settings["gpu_id"] = 0 if slot["device"] == "gpu" else -1
    if job["depends_on"]:
        settings["dataset_paths"] = [states[job["depends_on"]]["path"]]
    root_name = "excitation_experiments" if job["kind"] == "excitation" else "modeling_experiments"
    settings["output_root"] = str(REPO / "data" / root_name)
    request = dict(job=job, settings=settings, cores=slot["cores"], slot=slot["name"])
    write_json(job_dir / "request.json", request)
    env = os.environ.copy()
    env.pop("JAX_PLATFORM_NAME", None)
    env.update(
        CUDA_VISIBLE_DEVICES=slot["gpu"] or "",
        JAX_PLATFORMS="cuda" if slot["device"] == "gpu" else "cpu",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        PYTHONUNBUFFERED="1",
    )
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = str(len(slot["cores"]) if slot["device"] == "cpu" else 1)
    local_packages = [REPO, REPO.parent / "DMPE", REPO.parent / "exciting-environments"]
    env["PYTHONPATH"] = os.pathsep.join([*map(str, local_packages), env.get("PYTHONPATH", "")])
    with (job_dir / "job.log").open("a") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "admpe.runners.run_campaign_job", str(job_dir / "request.json")],
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(lock_fd,),
        )
    print(f"Started {job['id']} on {slot['name']}", flush=True)
    return process


def schedule(jobs, slots, directory, lock_fd, retry_failed):
    """Fill free slots, collect finished jobs, and repeat."""
    states = {}
    for job in jobs:
        path = directory / job["id"] / "result.json"
        state = read_json(path) if path.exists() else dict(status="pending")
        dependency = states.get(job["depends_on"], {}).get("path")
        root_name = "excitation_experiments" if job["kind"] == "excitation" else "modeling_experiments"
        settings = dict(job["settings"], output_root=str(REPO / "data" / root_name))
        if dependency:
            settings["dataset_paths"] = [dependency]
        completed = find_completed_result(job["kind"], settings) if not job["depends_on"] or dependency else None
        if completed:
            state.update(status="completed", path=completed)
            write_json(path, state)
        elif state["status"] == "completed":
            raise ValueError(f"Completed artifact is missing or changed: {job['id']}")
        elif state["status"] == "running" or retry_failed:
            state = dict(status="pending")
        states[job["id"]] = state
    pending = [job for job in jobs if states[job["id"]]["status"] == "pending"]
    active = {}
    try:
        while pending or active:
            for slot in slots:
                if slot["name"] in active:
                    continue
                for job in pending:
                    correct_device = job["device"] == slot["device"] or len(slots) == 1
                    dependency = job["depends_on"]
                    dependency_done = not dependency or states[dependency]["status"] == "completed"
                    if correct_device and dependency_done:
                        process = start_job(job, slot, states, directory, lock_fd)
                        active[slot["name"]] = (job, process)
                        states[job["id"]] = dict(status="running")
                        pending.remove(job)
                        break
            if not active:
                break  # Remaining jobs depend on failed or blocked excitations.
            time.sleep(1)
            for name, (job, process) in list(active.items()):
                if process.poll() is None:
                    continue
                path = directory / job["id"] / "result.json"
                state = (
                    read_json(path) if path.exists() else dict(status="failed", error="Worker exited without a result.")
                )
                if process.returncode or state["status"] != "completed":
                    state = dict(status="failed", error=state.get("error", f"Worker exit code {process.returncode}"))
                    write_json(path, state)
                states[job["id"]] = state
                del active[name]
                print(f"{job['id']}: {state['status']}", flush=True)
        for job in pending:
            state = dict(status="blocked", error=f"Dependency did not complete: {job['depends_on']}")
            write_json(directory / job["id"] / "result.json", state)
            states[job["id"]] = state
    finally:
        # Workers retain the campaign lock if the coordinator is killed abruptly.
        for job, process in active.values():
            if process.poll() is None:
                process.terminate()
        for job, process in active.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    print(dict(Counter(state["status"] for state in states.values())), flush=True)
    return 0 if all(state["status"] == "completed" for state in states.values()) else 1


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--overview", action="store_true", help="Show completed experiments for this config")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()

    config_path = EXPERIMENT_CONFIG_ROOT / args.config
    try:
        config_text = config_path.read_text()
    except FileNotFoundError:
        config_path = args.config
        config_text = config_path.read_text()

    config = tomllib.loads(config_text)

    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", config["exp_name"]):
        raise ValueError("Use an experiment name starting with a letter, digit, or underscore.")
    directory = REPO / "data/campaigns" / config["exp_name"]

    if args.overview:
        show_finished_experiments(config)
        return 0

    jobs = build_jobs(config)
    if args.status:
        if not (directory / "plan.json").exists():
            print("This campaign has not started.")
            return 0
        saved_jobs = read_json(directory / "plan.json")["jobs"]
        states = []
        for job in saved_jobs:
            path = directory / job["id"] / "result.json"
            state = read_json(path) if path.exists() else dict(status="pending")
            states.append(state)
            if state["status"] in ("failed", "blocked"):
                print(f"{job['id']}: {state.get('error', '')}")
        print(dict(Counter(state["status"] for state in states)))
        return 0
    print("Jobs:", dict(Counter(job["settings"]["model_type"] for job in jobs)))
    print("Joint state-action coverage:", config["excitation"]["alg_overrides"]["consider_action_distribution"])
    print("GPUs:", config["hardware"]["gpus"])
    print("Campaign state and logs:", directory)
    if args.dry_run:
        return 0
    slots = make_slots(config["hardware"])
    check_validation_data(config)
    directory.parent.mkdir(parents=True, exist_ok=True)
    # One lock covers all campaigns; children inherit it until they exit.
    with (directory.parent / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another campaign or surviving worker is still running.") from None
        directory.mkdir(exist_ok=True)
        plan = dict(jobs=jobs, input_sha256=input_signature(config))
        path = directory / "plan.json"

        if path.exists():
            saved = read_json(path)
            if saved != plan:
                archive = directory / "plan_history" / f"plan-{time.time_ns()}.json"
                write_json(archive, saved)

                print(
                    "WARNING: Campaign differs from its saved plan.\n"
                    + "\n".join(plan_change_details(saved, plan))
                    + "\nContinuing; completed results may be reused "
                    "under their original settings." + f"\nPrevious plan archived at: {archive}",
                    file=sys.stderr,
                    flush=True,
                )

        if not path.exists():
            for root in ("excitation_experiments", "modeling_experiments"):
                if any((REPO / "data" / root).glob(f"*-{config['exp_name']}-*-seed*")):
                    raise ValueError("This experiment name already has artifacts; choose a new exp_name.")
        write_json(path, plan)
        signal.signal(signal.SIGTERM, stop_campaign)
        return schedule(jobs, slots, directory, lock.fileno(), args.retry_failed)


def plan_change_details(saved, current):
    def fields(old, new, prefix):
        for key in sorted(old.keys() | new.keys()):
            name = f"{prefix}.{key}"
            if key not in old:
                yield f"{name}: <missing> -> {new[key]!r}"
            elif key not in new:
                yield f"{name}: {old[key]!r} -> <removed>"
            elif isinstance(old[key], dict) and isinstance(new[key], dict):
                yield from fields(old[key], new[key], name)
            elif old[key] != new[key]:
                yield f"{name}: {old[key]!r} -> {new[key]!r}"

    old_jobs = {job["id"]: job for job in saved["jobs"]}
    new_jobs = {job["id"]: job for job in current["jobs"]}
    details = []

    for job_id in sorted(old_jobs.keys() | new_jobs.keys()):
        if job_id not in old_jobs:
            details.append(f"[parameterization] Added job: {job_id}")
        elif job_id not in new_jobs:
            details.append(f"[parameterization] Removed job: {job_id}")
        else:
            details.extend(
                f"[parameterization] {change}" for change in fields(old_jobs[job_id], new_jobs[job_id], job_id)
            )

    if saved["jobs"] == current["jobs"]:
        details.append("[parameterization] unchanged")
    elif old_jobs == new_jobs:
        details.append("[job order] changed; job settings are unchanged")

    before = saved.get("input_sha256")
    after = current.get("input_sha256")
    if before == after:
        details.append("[checksum] unchanged")
    else:
        details.append(f"[checksum] changed: {before} -> {after}")

    return details


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Stopped. Run the same command to resume.")
        sys.exit(130)
