from typing import Callable
import math
from functools import partial

import jax
import jax.numpy as jnp
import optax
import equinox as eqx
import jax_tqdm

import exciting_environments as excenvs
from dmpe.models.model_utils import simulate_ahead_with_env

from admpe.pmsm import (
    NominalSpeedPMSM,
    FastNominalSpeedPMSM,
    PMSMPlanningModel,
)
from admpe.sets import sample_from_set

SUPPORTED_SIGNALS = ("ocp",)

OCP_DEFAULTS = dict(
    n_starts=4,
    n_opt_steps=5_000,
    state_tolerance=1e-3,
    action_tolerance=1e-3,
    lr_init=1e-1,
    lr_decay_rate=0.1,
    lr_end=1e-4,
    horizon_factor=1.5,  # to ensure that the remaining trajectory stays within bounds
)


def generate_initial_actions(action_key, n_starts, n_steps, action_dim):
    return jax.random.uniform(
        key=action_key,
        shape=(n_starts, n_steps, action_dim),
        minval=-1,
        maxval=1,
    )


def loss_function(
    actions: jax.Array,
    target: jax.Array,
    init_obs: jax.Array,
    penalty_function: Callable,
    featurize: Callable,
    env: excenvs.CoreEnvironment,
    n_eval_steps: int,
    *,
    planning_model=None,
):
    if planning_model is None:
        init_state = env.generate_state_from_observation(init_obs)
        observations, _ = simulate_ahead_with_env(env, init_obs, init_state, actions)
    else:
        observations = planning_model(init_obs, actions)

    # only evaluate the first n_eval_steps observations for the loss
    # the rest is only considered for the penalties
    evaluated_observations = observations[1 : n_eval_steps + 1]

    sq_distances = jnp.sum((featurize(evaluated_observations) - featurize(target[None])) ** 2, axis=-1)
    loss = jnp.min(sq_distances)
    # loss = jnp.sum((featurize(observations[-1, :]) - featurize(target)) ** 2)
    penalties = penalty_function(observations, actions) * 1e3
    return loss + penalties


@eqx.filter_jit
def optimize_actions(
    proposed_actions: jax.Array,
    target: jax.Array,
    init_obs: jax.Array,
    gradient_function: Callable,
    penalty_function: Callable,
    featurize: Callable,
    env: excenvs.CoreEnvironment,
    optimizer: optax.GradientTransformation,
    n_opt_steps: int,
):
    opt_state = optimizer.init(proposed_actions)

    @jax_tqdm.loop_tqdm(n_opt_steps, print_rate=min(10, n_opt_steps))
    def body_fun(i, carry):
        proposed_actions, opt_state = carry
        grad = gradient_function(
            proposed_actions,
            target,
            init_obs,
            penalty_function,
            featurize,
            env,
        )
        updates, opt_state = optimizer.update(grad, opt_state, proposed_actions)
        proposed_actions = optax.apply_updates(proposed_actions, updates)

        return (proposed_actions, opt_state)

    proposed_actions, _ = jax.lax.fori_loop(0, n_opt_steps, body_fun, (proposed_actions, opt_state))
    return proposed_actions


@eqx.filter_jit
def optimize_actions_multistart(
    proposed_actions: jax.Array,
    target: jax.Array,
    init_obs: jax.Array,
    loss_function: Callable,
    penalty_function: Callable,
    featurize: Callable,
    env: excenvs.CoreEnvironment,
    optimizer: optax.GradientTransformation,
    n_opt_steps: int,
) -> tuple[jax.Array, jax.Array]:

    gradient_function = eqx.filter_grad(loss_function)
    actions = eqx.filter_vmap(optimize_actions, in_axes=(0, None, None, None, None, None, None, None, None))(
        proposed_actions, target, init_obs, gradient_function, penalty_function, featurize, env, optimizer, n_opt_steps
    )

    losses = eqx.filter_vmap(loss_function, in_axes=(0, None, None, None, None, None))(
        actions, target, init_obs, penalty_function, featurize, env
    )
    selection_losses = jnp.where(jnp.isfinite(losses), losses, jnp.inf)
    best_idx = jnp.argmin(selection_losses)
    return actions[best_idx], losses[best_idx]


def get_candidate_batch_function(
    env: excenvs.CoreEnvironment,
    params,
    optimizer,
    featurize,
    loss_function,
    penalty_function,
    data_key,
    safe_state_set,
    state_tolerance=1e-3,
    action_tolerance=1e-3,
):

    n_eval_steps = params["n_steps"]
    n_plan_steps = math.ceil(params["signal_params"]["horizon_factor"] * n_eval_steps)

    prefix_loss = partial(loss_function, n_eval_steps=n_eval_steps)

    if isinstance(env, NominalSpeedPMSM):
        planning_env = FastNominalSpeedPMSM(
            nominal_rpm=env.nominal_rpm,
            tau=env.tau,
            process_noise_variance=0.0,
            flux_interpolator=env.flux_interpolator,
        )
        planning_model = PMSMPlanningModel(env=planning_env)
        prefix_loss = partial(
            prefix_loss,
            planning_model=planning_model,
        )

    n_starts = params["signal_params"]["n_starts"]
    n_opt_steps = params["signal_params"]["n_opt_steps"]

    def generate_candidate(candidate_id):
        key = jax.random.fold_in(data_key, candidate_id)

        action_key, state_key, target_key = jax.random.split(key, 3)

        proposed_actions = generate_initial_actions(action_key, n_starts, n_plan_steps, env.action_dim)
        if proposed_actions.shape != (n_starts, n_plan_steps, env.action_dim):
            raise ValueError("Initial_actions have an unexpected shape.")

        # TODO: make intital state and target observation safe

        if params["deterministic_initial_state"] or safe_state_set is None:
            initial_state = env.init_state(
                state_key,
                deterministic_state=params["deterministic_initial_state"],
            )
            initial_observation = env.generate_observation(initial_state)
            initial_sample_ok = True
        else:
            sample_key, noise_key = jax.random.split(state_key)
            initial_observation, initial_sample_ok = sample_from_set(sample_key, safe_state_set)
            initial_state = env.generate_state_from_observation(
                initial_observation,
                key=noise_key,
            )

        if safe_state_set is None:
            target_observation = jax.random.uniform(
                key=target_key,
                shape=(env.obs_dim,),
                minval=-1,
                maxval=1,
            )
            target_sample_ok = True
        else:
            target_observation, target_sample_ok = sample_from_set(target_key, safe_state_set)

        chosen_actions, losses = optimize_actions_multistart(
            proposed_actions,
            target_observation,
            initial_observation,
            prefix_loss,
            penalty_function,
            featurize,
            env,
            optimizer,
            n_opt_steps,
        )

        observations, _ = simulate_ahead_with_env(env, initial_observation, initial_state, chosen_actions)

        state_excess = jnp.max(jax.nn.relu(jnp.abs(observations) - 1))
        action_excess = jnp.max(jax.nn.relu(jnp.abs(chosen_actions) - 1))

        finite = (
            jnp.all(jnp.isfinite(observations))
            & jnp.all(jnp.isfinite(chosen_actions))
            & jnp.all(jnp.isfinite(state_excess))
            & jnp.all(jnp.isfinite(action_excess))
        )

        valid = finite & (state_excess <= state_tolerance) & (action_excess <= action_tolerance)
        valid = valid & initial_sample_ok & target_sample_ok

        if isinstance(env, NominalSpeedPMSM):
            physical_penalty = penalty_function(observations, chosen_actions)
            valid = valid & jnp.all(jnp.isfinite(physical_penalty)) & jnp.all(physical_penalty <= 0.0)

        # only return the steps that were optimized for hitting the target
        # the remaining optimized values are only needed for constraint adherence
        observations = observations[: n_eval_steps + 1]
        chosen_actions = chosen_actions[:n_eval_steps]

        return observations, chosen_actions, state_excess, action_excess, valid, proposed_actions, target_observation

    return jax.jit(jax.vmap(generate_candidate))
