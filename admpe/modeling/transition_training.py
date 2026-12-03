"""Train on independent transitions using the existing model update."""

import equinox as eqx
import jax
import jax.numpy as jnp

from dmpe.models.model_training import make_step


@eqx.filter_jit
def fit_transition_batches(
    model,
    model_trainer,
    observations,
    actions,
    next_observations,
    opt_state,
    loader_key,
):
    loader_key, batch_key = jax.random.split(loader_key)
    indices = jax.random.randint(
        batch_key,
        shape=(
            model_trainer.n_train_steps,
            model_trainer.training_batch_size,
        ),
        minval=0,
        maxval=observations.shape[0],
    )
    dynamic_model, static_model = eqx.partition(model, eqx.is_array)

    def update(carry, batch_indices):
        dynamic_model, opt_state = carry
        model = eqx.combine(dynamic_model, static_model)

        paired_observations = jnp.stack(
            (
                observations[batch_indices],
                next_observations[batch_indices],
            ),
            axis=1,
        )
        model, opt_state, loss = make_step(
            model,
            paired_observations,
            actions[batch_indices, None, :],
            model_trainer.tau,
            opt_state,
            model_trainer.featurize,
            model_trainer.model_optimizer,
        )
        dynamic_model, _ = eqx.partition(model, eqx.is_array)
        return (dynamic_model, opt_state), loss

    (dynamic_model, opt_state), losses = jax.lax.scan(update, (dynamic_model, opt_state), indices)
    model = eqx.combine(dynamic_model, static_model)
    return model, opt_state, losses.mean(), loader_key
