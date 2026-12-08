from math import factorial
from importlib.resources import files
import numpy as np
from scipy.io import loadmat
from scipy.interpolate import BSpline, RectBivariateSpline

import jax
import jax.numpy as jnp
import equinox as eqx


def construct_spline_interpolation(
    degree=5,
    rms_tol=0.05,
    *,
    dtype=jnp.float32,
):
    """Construct the BRUSA flux interpolator.

    rms_tol: RMS flux fitting tolerance in mWb, shared by both fluxes.
    """
    if not isinstance(degree, (int, np.integer)) or not 1 <= degree <= 5:
        raise ValueError("degree must be an integer between 1 and 5.")

    tolerance_wb = float(rms_tol) * 1e-3
    if not np.isfinite(tolerance_wb) or tolerance_wb < 0:
        raise ValueError("rms_tol must be finite and nonnegative.")

    resource = files("exciting_environments.pmsm").joinpath("LUT_BRUSA_jax_grad.mat")
    with resource.open("rb") as stream:
        raw = loadmat(stream)

    i_d = np.asarray(raw["i_d_vec"], dtype=np.float64).ravel()
    i_q = np.asarray(raw["i_q_vec"], dtype=np.float64).ravel()

    splines = {}
    for name in ("Psi_d", "Psi_q"):
        values = np.asarray(raw[name], dtype=np.float64).T

        splines[name] = RectBivariateSpline(
            i_d,
            i_q,
            values,
            kx=int(degree),
            ky=int(degree),
            s=values.size * tolerance_wb**2,
        )

    return FluxInterpolator(
        splines["Psi_d"],
        splines["Psi_q"],
        dtype=dtype,
    )


class FluxInterpolator(eqx.Module):
    """Horner evaluation of two fitted flux surfaces.

    Input: JAX array [i_d, i_q] in A.
    Outputs: [Psi_d, Psi_q] in Wb and the inductance matrix in H.
    Outside the domain, boundary polynomial pieces are continued.
    """

    kx: int = eqx.field(static=True)
    ky: int = eqx.field(static=True)

    breaks_d: jax.Array
    breaks_q: jax.Array
    inverse_d: jax.Array
    inverse_q: jax.Array

    patches: jax.Array

    def __init__(self, psi_d_spline, psi_q_spline, *, dtype=jnp.float32):
        splines = (psi_d_spline, psi_q_spline)
        self.kx, self.ky = map(int, psi_d_spline.degrees)

        if tuple(psi_q_spline.degrees) != (self.kx, self.ky):
            raise ValueError("Both flux fits must use the same spline degrees.")

        knots = [spline.get_knots() for spline in splines]
        for td, tq in zip(*knots):
            if not np.array_equal(td[[0, -1]], tq[[0, -1]]):
                raise ValueError("Both flux fits must cover the same domain.")

        xd = np.union1d(knots[0][0], knots[1][0])
        xq = np.union1d(knots[0][1], knots[1][1])

        surfaces = []

        for spline, (tx, ty) in zip(splines, knots):
            nx = len(tx) - self.kx - 1
            ny = len(ty) - self.ky - 1
            coefficients = spline.get_coeffs().reshape(nx, ny)

            pd = self._basis_polynomials(tx, self.kx, xd)
            pq = self._basis_polynomials(ty, self.ky, xq)

            surfaces.append(
                np.einsum(
                    "sai,ij,tbj->stab",
                    pd,
                    coefficients,
                    pq,
                    optimize=True,
                )
            )

        self.breaks_d = jnp.asarray(xd, dtype=dtype)
        self.breaks_q = jnp.asarray(xq, dtype=dtype)
        self.inverse_d = jnp.asarray(1.0 / np.diff(xd), dtype=dtype)
        self.inverse_q = jnp.asarray(1.0 / np.diff(xq), dtype=dtype)
        self.patches = jnp.asarray(np.stack(surfaces, axis=-1), dtype=dtype)

    @staticmethod
    def _basis_polynomials(knots, degree, breaks):
        """Expand each basis polynomial in normalized cell coordinates."""
        n_coeffs = len(knots) - degree - 1
        basis = BSpline(knots, np.eye(n_coeffs), degree)

        left = breaks[:-1]
        width = np.diff(breaks)

        # Taylor coefficients, ordered from highest to lowest power.
        return np.stack(
            [basis(left, nu=order) * width[:, None] ** order / factorial(order) for order in range(degree, -1, -1)],
            axis=1,
        )

    def _evaluate(self, currents):
        currents = jnp.asarray(currents, dtype=self.patches.dtype)

        lower = jnp.stack((self.breaks_d[0], self.breaks_q[0]))
        upper = jnp.stack((self.breaks_d[-1], self.breaks_q[-1]))

        # Boundary point at which to evaluate values and slopes.
        point = jnp.where(
            currents < lower,
            lower,
            jnp.where(currents > upper, upper, currents),
        )

        ix = jnp.searchsorted(self.breaks_d, point[0], side="right") - 1
        iy = jnp.searchsorted(self.breaks_q, point[1], side="right") - 1
        ix = jnp.clip(ix, 0, len(self.inverse_d) - 1)
        iy = jnp.clip(iy, 0, len(self.inverse_q) - 1)

        scale_d = self.inverse_d[ix]
        scale_q = self.inverse_q[iy]

        u = (point[0] - self.breaks_d[ix]) * scale_d
        v = (point[1] - self.breaks_q[iy]) * scale_q

        # Normalized distances beyond the bounds; zero inside.
        delta_u = (currents[0] - point[0]) * scale_d
        delta_v = (currents[1] - point[1]) * scale_q

        coefficients = self.patches[ix, iy]

        rows = coefficients[:, 0, :]
        rows_dv = jnp.zeros_like(rows)

        for b in range(1, self.ky + 1):
            rows_dv = rows_dv * v + rows
            rows = rows * v + coefficients[:, b, :]

        # First-order extension in the q direction.
        rows = rows + delta_v * rows_dv

        flux = rows[0]
        du = jnp.zeros_like(flux)
        dv = rows_dv[0]
        du_dv = jnp.zeros_like(flux)

        for a in range(1, self.kx + 1):
            du = du * u + flux
            du_dv = du_dv * u + dv
            flux = flux * u + rows[a]
            dv = dv * u + rows_dv[a]

        # First-order extension in the d direction.
        # The mixed derivative keeps corner joins consistent.
        flux = flux + delta_u * du
        dv = dv + delta_u * du_dv

        inductances = jnp.stack(
            (
                du * scale_d,
                dv * scale_q,
            ),
            axis=-1,
        )

        return flux, inductances

    @eqx.filter_jit
    def __call__(self, currents):
        return self._evaluate(currents)

    @eqx.filter_jit
    def get_flux(self, currents):
        return self._evaluate(currents)[0]

    @eqx.filter_jit
    def get_inductances(self, currents):
        return self._evaluate(currents)[1]
