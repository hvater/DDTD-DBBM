"""Prepare fixed rollout-validation windows from completed excitation runs."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from admpe.runners.run_campaign_job import find_completed_result, write_json

REPO = Path(__file__).resolve().parents[3]


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_excitation_validation(
    config: dict,
    *,
    identifier: str,
    horizon: int = 49,
    windows_per_run: int = 500,
    source_root: str | Path | None = None,
    output_root: str | Path | None = None,
) -> Path:
    """Prepare or reuse one collection for the configured excitation runs.

    Each source run becomes a separate validation group. Windows contain
    horizon + 1 observations and horizon actions, preserving source dtypes.
    Changed sources or parameters require a new collection identifier.

    Returns the collection directory. Does not import JAX or initialize a GPU.
    """
    if (
        not isinstance(identifier, str)
        or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", identifier)
        or identifier == "_incomplete"
    ):
        raise ValueError("Provide a safe identifier other than '_incomplete'.")

    for name, value in (("horizon", horizon), ("windows_per_run", windows_per_run)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    systems = config["systems"]
    objectives = config["objectives"]
    seeds = config["excitation"]["seeds"]
    for name, values in (
        ("systems", systems),
        ("objectives", objectives),
        ("seeds", seeds),
    ):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{name} must be nonempty and unique.")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Excitation seeds must be integers in [0, 2**32).")

    source_root = Path(source_root if source_root is not None else REPO / "data/excitation_experiments").resolve()
    output_root = Path(
        output_root if output_root is not None else REPO / "data/validation_trajectories/safely_excitable_trajectories"
    ).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)

    runs = []
    environments = {}

    for system in sorted(systems):
        for objective in sorted(objectives):
            for seed in sorted(seeds):
                settings = deepcopy(config["excitation"])
                settings.update(
                    system_name=system,
                    excitation_objective=objective,
                    seeds=[seed],
                    exp_name=config["exp_name"],
                    output_root=str(source_root),
                )
                source = find_completed_result("excitation", settings)
                if source is None:
                    raise FileNotFoundError(f"No completed excitation run for " f"{system}/{objective}/seed{seed}.")

                source = Path(source)
                metadata_bytes = (source / "experiment.json").read_bytes()
                metadata = json.loads(metadata_bytes)

                environment = metadata["params"]["env_params"]
                if not isinstance(environment, dict):
                    raise ValueError(f"Missing environment parameters: {source}")
                if environments.setdefault(system, environment) != environment:
                    raise ValueError(f"Incompatible environment parameters: {source}")

                n_observations = metadata["n_time_steps"]
                if n_observations != config["excitation"]["n_time_steps"]:
                    raise ValueError(f"Configured/source trajectory lengths differ: {source}")

                n_starts = n_observations - horizon
                if n_starts < windows_per_run:
                    raise ValueError(
                        f"{source.name}: only {max(n_starts, 0)} distinct windows "
                        f"of {horizon} transitions are available."
                    )

                starts = np.linspace(
                    0,
                    n_starts - 1,
                    num=windows_per_run,
                    dtype=np.int64,
                )
                if len(np.unique(starts)) != windows_per_run:
                    raise ValueError(f"Window starts are not unique: {source}")

                signal_name = f"excitation_{objective}_seed{seed}"
                source_uuid = source.name.rsplit("-", 2)[1]
                exp_id = f"{system}-{signal_name}-{identifier}" f"-{source_uuid}-seed{seed}"
                runs.append(
                    dict(
                        exp_id=exp_id,
                        system_name=system,
                        signal_name=signal_name,
                        source_dataset_exp_id=metadata["exp_id"],
                        source_dataset_path=str(source),
                        source_excitation_objective=objective,
                        source_excitation_seed=seed,
                        source_metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest(),
                        source_trajectory_sha256=_sha256(source / "trajectory.npz"),
                        source_n_observations=n_observations,
                        window_starts=starts.tolist(),
                    )
                )

    spec = dict(
        schema_version=1,
        identifier=identifier,
        source_exp_name=config["exp_name"],
        horizon=horizon,
        windows_per_run=windows_per_run,
        environments=environments,
        runs=runs,
    )
    target = output_root / identifier

    if target.exists():
        manifest = json.loads((target / "manifest.json").read_text())
        if manifest.get("spec") != spec:
            raise FileExistsError(f"Collection inputs or parameters changed: {target}. " "Use a new identifier.")

        artifacts = manifest.get("artifacts", {})
        expected = {run["exp_id"] for run in runs}
        actual = {path.parent.name for path in target.rglob("experiment.json")}
        if set(artifacts) != expected or actual != expected:
            raise ValueError(f"Collection artifacts do not match its manifest: {target}")

        for exp_id, hashes in artifacts.items():
            for name in ("experiment.json", "dataset.npz"):
                path = target / exp_id / name
                if not path.is_file() or _sha256(path) != hashes[name]:
                    raise ValueError(f"Missing or changed validation artifact: {path}")
        return target

    # if target does not alredy exist, create it:
    incomplete_root = output_root / "_incomplete"
    incomplete_root.mkdir(parents=True, exist_ok=True)
    dimensions = {}
    artifacts = {}

    with TemporaryDirectory(
        prefix=f"{identifier}-",
        dir=incomplete_root,
    ) as temporary:
        staging = Path(temporary) / identifier
        staging.mkdir()

        for run in runs:
            source = Path(run["source_dataset_path"])
            with np.load(source / "trajectory.npz", allow_pickle=False) as archive:
                observations = archive["observations"]
                actions = archive["actions"]

            if (
                observations.ndim != 2
                or actions.ndim != 2
                or observations.shape[0] != run["source_n_observations"]
                or observations.shape[0] != actions.shape[0] + 1
                or observations.shape[1] < 1
                or actions.shape[1] < 1
            ):
                raise ValueError(f"Invalid observation/action dimensions: {source}")

            if not np.isfinite(observations).all() or not np.isfinite(actions).all():
                raise ValueError(f"Non-finite observations or actions: {source}")

            shape = (observations.shape[1], actions.shape[1])
            if dimensions.setdefault(run["system_name"], shape) != shape:
                raise ValueError(f"Incompatible state/action dimensions: {source}")

            # Detect a source being modified while preparation is running.
            if (
                _sha256(source / "trajectory.npz") != run["source_trajectory_sha256"]
                or _sha256(source / "experiment.json") != run["source_metadata_sha256"]
            ):
                raise ValueError(f"Source changed during preparation: {source}")

            directory = staging / run["exp_id"]
            directory.mkdir()
            starts = run["window_starts"]

            np.savez_compressed(
                directory / "dataset.npz",
                observations=np.stack([observations[start : start + horizon + 1] for start in starts]),
                actions=np.stack([actions[start : start + horizon] for start in starts]),
            )

            metadata = dict(
                run,
                status="completed",
                dataset_file="dataset.npz",
                n_sequences=windows_per_run,
                n_time_steps=horizon + 1,
                n_steps=horizon,
                env_params=environments[run["system_name"]],
            )
            write_json(directory / "experiment.json", metadata)

            artifacts[run["exp_id"]] = {name: _sha256(directory / name) for name in ("experiment.json", "dataset.npz")}

        write_json(
            staging / "manifest.json",
            dict(spec=spec, artifacts=artifacts),
        )
        staging.rename(target)

    return target
