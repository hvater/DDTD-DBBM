import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


from admpe.evaluation.test_trajectories.generate_test_trajectories import (
    run_testing_dataset_experiment,
)
from admpe.data_management import VALIDATION_TRAJECTORIES_ROOT

##############################################################

use_safely_excitable_set = True

if use_safely_excitable_set:
    output_root = VALIDATION_TRAJECTORIES_ROOT / "safely_excitable_trajectories"
else:
    output_root = VALIDATION_TRAJECTORIES_ROOT / "box_constrained_trajectories"
output_root.mkdir(parents=True, exist_ok=True)

##############################################################

system_name = "pmsm_nominal"


run_testing_dataset_experiment(
    system_name=system_name,
    signal_name="rhc",
    seed=555555,
    exp_name="ses_val_rhc",
    use_f64=False,
    gpu_id=1,
    n_sequences=1000,
    n_time_steps=100,  # 100 if system_name == "cart_pole" else 500,
    batch_size=1000,
    signal_overrides=dict(
        horizon=20,
        n_opt_steps=50,
        lr=3e-2,
        target_steps_min=10,
        target_steps_max=25,
        n_targets=25,
    ),
    use_safely_excitable_set=use_safely_excitable_set,
    noise_variance=0.0,
    max_attempts=int(1e6),
    output_root=output_root,
)
