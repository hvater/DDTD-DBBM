import jax
import jax.numpy as jnp

from dmpe.utils.density_estimation import (
    DensityEstimate,
    gaussian_kernel,
)


def uniform_kde_target(
    joint_grid,
    source_mask,
    *,
    points_per_dim,
    grid_extend,
    bandwidth,
):
    """Return a normalized joint target from equally weighted source points."""
    source_points = joint_grid[source_mask]

    if source_points.shape[0] == 0:
        raise ValueError("No source points remain after restriction.")

    density = DensityEstimate.from_dataset(
        source_points[None],
        points_per_dim=points_per_dim,
        z_min=-grid_extend,
        z_max=grid_extend,
        bandwidth=bandwidth,
    )

    return density


def weighted_kde_target(
    joint_grid,
    source_mask,
    source_weights=None,
    *,
    bandwidth,
    grid_batch_size=128,
):
    """Return a KDE object using weights defined on the joint source grid."""
    sources = joint_grid[source_mask]

    if sources.shape[0] == 0:
        raise ValueError("No source points remain after restriction.")

    weights = (
        jnp.ones(sources.shape[0], dtype=sources.dtype)
        if source_weights is None
        else jnp.asarray(source_weights)[source_mask].reshape(-1)
    )

    total = weights.sum()
    valid = jnp.all(jnp.isfinite(weights) & (weights >= 0)) & jnp.isfinite(total) & (total > 0)
    if not bool(valid):
        raise ValueError("Source weights must be finite, nonnegative, " "and have positive total.")

    weights = weights / total

    def evaluate(z):
        kernels = gaussian_kernel(z - sources, bandwidth)
        return jnp.dot(kernels, weights)

    p = jax.lax.map(
        evaluate,
        joint_grid,
        batch_size=grid_batch_size,
    )

    return DensityEstimate(
        p=p[None, :, None],
        z_g=joint_grid,
        bandwidth=jnp.asarray([bandwidth]),
        n_observations=jnp.asarray([sources.shape[0]]),
    )
