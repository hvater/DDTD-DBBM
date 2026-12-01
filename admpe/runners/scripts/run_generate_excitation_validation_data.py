from pathlib import Path
import tomllib

from admpe.evaluation.test_trajectories.excitation_test_trajectories import (
    prepare_excitation_validation,
)

config_path = Path("A-DMPE/experiment_configs/test_pmsm_longer_trajectories.toml")
config = tomllib.loads(config_path.read_text())

collection = prepare_excitation_validation(
    config,
    identifier="pmsm_excitation_all25_h49_v1",
    horizon=49,
    windows_per_run=500,
)
print(collection)
