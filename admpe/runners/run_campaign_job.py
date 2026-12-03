"""Execute one request. Heavy scientific imports happen after device setup."""

import json
import os
from pathlib import Path
import re
import sys
import time
import traceback


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    """Replace a complete JSON file so an interruption cannot truncate it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def find_completed_result(kind, settings):
    """Recover results even if a worker stopped just after saving artifacts."""
    system = settings["system_name"]
    model = settings["model_type"]
    tag = settings["exp_name"]
    seed = settings["seeds"][0]
    if kind == "excitation":
        prefix = f"{system}-{settings['excitation_objective']}-{model}-{tag}"
        sampling_mode = settings.get("sampling_mode", "trajectory")
        required = (
            ["transitions.npz", "estimator.eqx"]
            if sampling_mode == "direct"
            else ["trajectory.npz", "estimator.eqx", "model.eqx"]
        )
    else:
        prefix = f"modeling-{system}-{model}-{tag}"
        required = ["model.eqx"]
    matches = []
    for path in Path(settings["output_root"]).glob(f"{prefix}-*-seed{seed}"):
        if not re.fullmatch(rf"{re.escape(prefix)}-[0-9a-f]{{8}}-seed{seed}", path.name):
            continue
        metadata = read_json(path / "experiment.json")
        if metadata.get("status") != "completed":
            continue
        if kind == "excitation" and metadata.get("sampling_mode", "trajectory") != sampling_mode:
            continue
        if (
            kind == "modeling"
            and Path(metadata["dataset_path"]).resolve() != Path(settings["dataset_paths"][0]).resolve()
        ):
            continue
        if metadata.get("system_name") != system or metadata.get("seed") != seed or metadata.get("model_type") != model:
            raise ValueError(f"Artifact metadata does not match its name: {path}")
        if metadata.get("exp_id") != path.name:
            raise ValueError(f"Artifact folder and experiment ID disagree: {path}")
        if kind == "excitation":
            if metadata["excitation_objective"] != settings["excitation_objective"]:
                raise ValueError(f"Wrong excitation objective: {path}")
            alg = metadata["params"]["alg_params"]
            if alg["consider_action_distribution"] != settings["alg_overrides"]["consider_action_distribution"]:
                raise ValueError(f"Wrong target dimensionality: {path}")
        if not all((path / name).is_file() for name in required):
            raise ValueError(f"Incomplete artifact files: {path}")
        matches.append(str(path.resolve()))
    if len(matches) > 1:
        raise ValueError(f"Multiple completed artifacts match this job: {matches}")
    return matches[0] if matches else None


def run_one_job(kind, settings):
    """Keep experiment arguments close to the existing runner APIs."""
    if kind == "excitation":
        from admpe.runners.excitation_experiment import run_excitation_experiment

        if settings.get("sampling_mode", "trajectory") == "trajectory":
            import optax

            settings["alg_overrides"]["excitation_optimizer"] = optax.adabelief(settings.pop("learning_rate"))
        return run_excitation_experiment(**settings)
    else:
        from admpe.runners.modeling_experiment import run_modeling_experiment

        return run_modeling_experiment(**settings)


def main(request_path):
    request_path = Path(request_path)
    request = read_json(request_path)
    settings = request["settings"]
    result_path = request_path.with_name("result.json")
    started = time.time()
    state = dict(status="running", slot=request["slot"], cpu_ids=request["cores"], started_at=started)
    write_json(result_path, state)
    try:
        os.sched_setaffinity(0, request["cores"])
        # The coordinator configured visible devices before this Python started.
        os.environ["JAX_ENABLE_X64"] = "true" if settings.get("use_f64", False) else "false"
        path = find_completed_result(request["job"]["kind"], settings)
        if path is None:
            paths = run_one_job(request["job"]["kind"], settings)
            if len(paths) != 1:
                raise RuntimeError(f"Expected one result, received {paths}")
            path = str(Path(paths[0]).resolve())
            if find_completed_result(request["job"]["kind"], settings) != path:
                raise RuntimeError("The runner did not produce the expected completed artifact.")
        write_json(result_path, dict(state, status="completed", path=path, elapsed_seconds=time.time() - started))
        return 0
    except Exception as error:
        write_json(
            result_path,
            dict(
                state, status="failed", error=f"{type(error).__name__}: {error}", elapsed_seconds=time.time() - started
            ),
        )
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
