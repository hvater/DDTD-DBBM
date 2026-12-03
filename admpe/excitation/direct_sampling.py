"""Draw independent transitions using the existing KDE excitation targets."""

import equinox as eqx
import jax
import jax.numpy as jnp

from dmpe.utils.density_estimation import DensityEstimate
from admpe.enum import ExcitationObjective
from admpe.excitation.excitation_experiment_setup import (
    apply_overrides,
    setup_environment,
    construct_target_distribution,
)
from admpe.excitation.excitation_parameterization import fetch_parameterization


@eqx.filter_jit
def _draw_kde_batch(key, centers, weights, bandwidth, n_samples):
    component_key, gaussian_key = jax.random.split(key)
    indices = jax.random.choice(component_key, centers.shape[0], shape=(n_samples,), p=weights)
    offsets = bandwidth * jax.random.normal(
        gaussian_key,
        shape=(n_samples, centers.shape[1]),
        dtype=centers.dtype,
    )
    return centers[indices] + offsets


def _sample_continuous_kde(
    key,
    centers,
    weights,
    bandwidth,
    n_samples,
    *,
    is_admissible=None,
    max_batches=1000,
):
    """Draw from the Gaussian KDE, optionally conditioned on admissibility."""
    if is_admissible is None:
        return _draw_kde_batch(key, centers, weights, bandwidth, n_samples), {
            "n_proposed": n_samples,
            "n_accepted": n_samples,
        }

    proposal_size = min(4096, max(128, n_samples))
    chunks = []
    n_kept = n_proposed = n_accepted = 0
    for _ in range(max_batches):
        key, draw_key = jax.random.split(key)
        proposals = _draw_kde_batch(draw_key, centers, weights, bandwidth, proposal_size)
        accepted = is_admissible(proposals)
        n_proposed += proposal_size
        n_accepted += int(accepted.sum())
        selected = proposals[accepted][: n_samples - n_kept]
        if selected.shape[0]:
            chunks.append(selected)
            n_kept += selected.shape[0]
        if n_kept == n_samples:
            return jnp.concatenate(chunks), {
                "n_proposed": n_proposed,
                "n_accepted": n_accepted,
            }

    raise RuntimeError(f"Only collected {n_kept}/{n_samples} admissible samples " f"after {n_proposed} KDE proposals.")


@eqx.filter_jit
def _label_transitions(
    env,
    observations,
    actions,
    noise_keys,
    batch_size,
):
    def label(sample):
        obs, action, noise_key = sample
        state = env.generate_state_from_observation(obs, key=noise_key)
        next_obs, _ = env.step(state, action)
        return next_obs

    return jax.lax.map(
        label,
        (observations, actions, noise_keys),
        batch_size=batch_size,
    )


def sample_direct_transitions(
    system_name,
    excitation_objective,
    seed,
    n_samples,
    *,
    noise_variance=None,
    constrain_to_ses=False,
    alg_overrides=None,
    batch_size=128,
    restrict_to_admissible=True,
    max_sampling_batches=1000,
):
    """Return parameters, independent transitions, and their empirical KDE.

    Draw continuous samples from the Gaussian mixture defining the existing
    KDE target. By default, reject proposals that violate admissibility.
    Successors are simulated independently and kept without clipping.
    """
    excitation_objective = ExcitationObjective(excitation_objective)
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    if not isinstance(max_sampling_batches, int) or max_sampling_batches < 1:
        raise ValueError("max_sampling_batches must be a positive integer.")

    env, penalty_function, _, env_params, _ = setup_environment(system_name, "perfect", noise_variance)
    defaults, _, _ = fetch_parameterization(system_name, "perfect", excitation_objective)
    alg_params = apply_overrides(defaults, alg_overrides)

    if not alg_params["consider_action_distribution"]:
        raise ValueError("Direct sampling requires consider_action_distribution=True.")
    if alg_params["target_distribution"] is not None:
        raise ValueError("The target is constructed from excitation_objective.")
    alg_params["penalty_function"] = penalty_function

    target, details = construct_target_distribution(
        alg_params,
        env,
        excitation_objective,
        penalty_function,
        system_name,
        constrain_to_ses,
        return_details=True,
    )
    bandwidth = target.bandwidth[0]
    if not bool(jnp.isfinite(bandwidth) & (bandwidth > 0)):
        raise ValueError("KDE bandwidth must be finite and positive.")
    alg_params["target_distribution"] = target.p[0]

    is_admissible = None
    if restrict_to_admissible:
        ses = None
        if constrain_to_ses:
            from admpe.sets import SafelyExcitableSet

            ses, _ = SafelyExcitableSet.from_system_name(system_name)

        @eqx.filter_jit
        def is_admissible(points):
            valid = jnp.all(jnp.isfinite(points), axis=-1)
            valid &= jax.vmap(lambda z: penalty_function(z[None, : env.obs_dim], z[None, env.obs_dim :]) == 0)(points)
            if ses is not None:
                valid &= ses.contains(points)
            return valid

    sample_key, noise_key = jax.random.split(jax.random.PRNGKey(seed))
    samples, sampling_stats = _sample_continuous_kde(
        sample_key,
        details["kernel_centers"],
        details["kernel_weights"],
        bandwidth,
        n_samples,
        is_admissible=is_admissible,
        max_batches=max_sampling_batches,
    )

    observations = samples[:, : env.obs_dim]
    actions = samples[:, env.obs_dim :]
    next_observations = _label_transitions(
        env, observations, actions, jax.random.split(noise_key, n_samples), batch_size
    )
    if not bool(jnp.all(jnp.isfinite(next_observations))):
        raise FloatingPointError("A sampled transition produced a nonfinite successor.")

    estimator = DensityEstimate.from_dataset(
        samples[None],
        points_per_dim=alg_params["points_per_dim"],
        z_min=-alg_params["grid_extend"],
        z_max=alg_params["grid_extend"],
        bandwidth=alg_params["bandwidth"],
    )

    params = dict(
        seed=seed,
        n_time_steps=n_samples + 1,
        n_samples=n_samples,
        env_params=env_params,
        alg_params=alg_params,
        model_params=None,
        model_trainer_params=None,
        planning_solver=None,
        sampling_rule="iid_continuous_gaussian_kde",
        constrain_to_ses=constrain_to_ses,
        restrict_to_admissible=restrict_to_admissible,
        **sampling_stats,
    )
    data = dict(
        observations=observations,
        actions=actions,
        next_observations=next_observations,
        kernel_centers=details["kernel_centers"],
        kernel_weights=details["kernel_weights"],
    )
    return params, data, estimator
