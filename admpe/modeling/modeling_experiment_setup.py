import jax
import optax
import equinox as eqx

from dmpe.models.model_training import ModelTrainer

from admpe.excitation.excitation_experiment_setup import SUPPORTED_SYSTEMS, apply_overrides
from admpe.modeling.modeling_parameterization import fetch_parameterization

# TODO: differentiate between different types, i.e., simulation or 1step prediction etc.
SUPPORTED_MODELS = ["bounded_neural_euler", "neural_euler", "gru", "gp_transition", "gp_sequence"]


def setup_parameterization(
    train_data, model_type, featurize, proposed_model_class, *, model_overrides, model_trainer_overrides
):
    model_params, model_trainer_params, model_class = fetch_parameterization(
        train_data["metadata"]["system_name"],
        model_type,
        featurize,
        proposed_model_class,
    )
    model_trainer_params = apply_overrides(model_trainer_params, model_trainer_overrides)
    model_params = apply_overrides(model_params, model_overrides)

    if train_data["metadata"].get("sampling_mode", "trajectory") == "direct":
        if not model_type.startswith(("neural_euler", "bounded_neural_euler")):
            raise ValueError("Direct-transition training currently supports neural Euler models.")

        if model_trainer_params["sequence_length"] != 2:
            raise ValueError(
                "Direct transitions require sequence_length=2 "
                "(one prediction step). Use neural_euler_large_1 "
                "or override sequence_length=2."
            )

    if model_type == "gp_transition":
        n_available = train_data["actions"].shape[0]
        max_points = model_trainer_params["max_train_points"]

        if n_available < 1 or max_points < 1:
            raise ValueError("Need training transitions and a positive max_train_points.")

        model_params["n_train_points"] = min(n_available, max_points)
        params = dict(
            model_params=model_params,
            model_trainer_params=model_trainer_params,
            model_class=model_class,
        )
    else:
        n_iters = model_trainer_params["n_iters"]
        del model_trainer_params["n_iters"]

        params = dict(
            model_trainer_params=model_trainer_params,
            model_params=model_params,
            model_class=model_class,
            n_iters=n_iters,
        )
    return params


def setup_experiment(model_type, seed, params):

    if (
        model_type.startswith("neural_euler")
        or model_type.startswith("bounded_neural_euler")
        or model_type.startswith("gru")
    ):
        model_key, loader_key = jax.random.split(jax.random.PRNGKey(seed))
        params["model_params"]["key"] = model_key
        model = params["model_class"](**params["model_params"])
        model_trainer = ModelTrainer(**params["model_trainer_params"])
        opt_state = model_trainer.model_optimizer.init(eqx.filter(model, eqx.is_inexact_array))
        return model, model_trainer, opt_state, loader_key, params
    elif model_type == "gp_transition":
        model = params["model_class"](**params["model_params"])
        return model, None, None, None, params
    else:
        raise NotImplementedError()
