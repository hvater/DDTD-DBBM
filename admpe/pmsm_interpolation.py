from math import factorial
from importlib.resources import files
import numpy as np
from scipy.io import loadmat
from scipy.interpolate import BSpline, RectBivariateSpline

import jax
import jax.numpy as jnp
import equinox as eqx
from equinox.internal import unvmap_all


def construct_spline_interpolation(
    degree=5,
    rms_tol=0.05,
    *,
    dtype=jnp.float32,
    transition_width=20.0,
):
    """Construct the BRUSA flux interpolator.

    rms_tol: RMS flux fitting tolerance in mWb, shared by both fluxes.
    transition_width: Exterior band width in A, either scalar or (d, q).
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
        transition_width=transition_width,
    )


class FluxInterpolator(eqx.Module):
    """Evaluate fitted flux surfaces with smooth exterior continuation.

    Input: JAX array [i_d, i_q] in A.
    Outputs: [Psi_d, Psi_q] in Wb and the inductance matrix in H.
    Outside the domain, C4 bands blend boundary polynomials into tangent
    continuations. Edges become linear in the exterior coordinate; corners
    become affine in both coordinates. The fitted domain is unchanged.
    Interior evaluations use Horner's method. Under vmap this fast path is
    selected only when every point in the mapped group is inside; mixed
    groups use the continuation formula, which is valid on both sides.

    The two-dimensional blend combines the original polynomial, the two
    edge tangents, and the corner tangent plane, with weights respectively
    (1-w_d)(1-w_q), w_d(1-w_q), (1-w_d)w_q, and w_d*w_q. Tail slopes come
    from the fit; smoothness alone does not guarantee positive inductance.

    The complete map is C4 when the input splines have degree five and
    simple interior knots. Lower-degree input splines retain their original
    interior regularity. Band widths are in A and need not equal knot spacing.
    """

    kx: int = eqx.field(static=True)
    ky: int = eqx.field(static=True)

    breaks_d: jax.Array
    breaks_q: jax.Array
    inverse_d: jax.Array
    inverse_q: jax.Array

    patches: jax.Array
    transition_width: jax.Array

    def __init__(
        self,
        psi_d_spline,
        psi_q_spline,
        *,
        dtype=jnp.float32,
        transition_width=20.0,
    ):
        widths = np.asarray(transition_width, dtype=np.float64)
        if widths.shape not in ((), (2,)) or not np.isfinite(widths).all() or np.any(widths <= 0):
            raise ValueError("transition_width must be positive and finite: scalar or (d, q), in A.")
        self.transition_width = jnp.asarray(np.broadcast_to(widths, (2,)), dtype=dtype)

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

    @staticmethod
    def _powers(coordinate, degree):
        """Monomials and their derivatives, ordered for the stored patches."""
        powers = [jnp.ones_like(coordinate)]
        for _ in range(degree):
            powers.append(powers[-1] * coordinate)
        values = jnp.stack(powers[::-1])
        derivatives = jnp.stack(
            [order * powers[order - 1] for order in range(degree, 0, -1)] + [jnp.zeros_like(coordinate)]
        )
        return values, derivatives

    @staticmethod
    def _smoothstep(t):
        """Degree-nine step with derivatives 1..4 zero at both endpoints."""
        # Evaluate on [0, 1/2] and reflect to avoid cancellation near one.
        # A minimum would split its derivative at the midpoint tie; the
        # explicit branch keeps autodiff consistent with the analytic slope.
        small = jnp.where(t <= 0.5, t, 1.0 - t)
        value = small**5 * (126.0 + small * (-420.0 + small * (540.0 + small * (-315.0 + 70.0 * small))))
        weight = jnp.where(t <= 0.5, value, 1.0 - value)
        complement = jnp.where(t <= 0.5, 1.0 - value, value)
        derivative = 630.0 * t**4 * (1.0 - t) ** 4
        return weight, complement, derivative

    def _continuation_basis(self, current, breaks, cell_left, scale, width, degree):
        """Bounded polynomial part A, boundary slope B, and tangent offset a.

        In one dimension the extended basis is A + a*B. Return physical
        current derivatives of A and a as well. Wherever a is nonzero,
        the boundary coordinate is fixed, so B has zero normal derivative.
        """
        lower, upper = breaks[0], breaks[-1]
        below, above = current < lower, current > upper
        boundary_current = jnp.clip(current, lower, upper)

        # displacement outside the fitted domain
        offset = (current - boundary_current) * scale

        distance = jnp.where(below, lower - current, jnp.where(above, current - upper, 0.0))
        t = jnp.minimum(distance / width, 1.0)

        weight, complement, derivative = self._smoothstep(t)
        direction = jnp.where(below, -1.0, jnp.where(above, 1.0, 0.0))
        weight_derivative = direction * derivative / width

        # Polynomial powers are evaluated only within the finite band,
        # including in inactive JAX branches. Far tails use linear offsets.
        bounded_current = jnp.clip(current, lower - width, upper + width)
        coordinate = (bounded_current - cell_left) * scale
        boundary = jnp.where(below, 0.0, jnp.where(above, 1.0, coordinate))
        values, derivatives = self._powers(coordinate, degree)
        boundary_values, boundary_derivatives = self._powers(boundary, degree)

        bounded = complement * values + weight * boundary_values
        bounded_derivative = complement * derivatives * scale + weight_derivative * (boundary_values - values)
        linear_offset = weight * offset
        offset_derivative = weight_derivative * offset + weight * scale
        return bounded, boundary_derivatives, linear_offset, bounded_derivative, offset_derivative

    def _evaluate(self, currents):
        currents = jnp.asarray(currents, dtype=self.patches.dtype)

        ix = jnp.searchsorted(self.breaks_d, currents[0], side="right") - 1
        iy = jnp.searchsorted(self.breaks_q, currents[1], side="right") - 1
        ix = jnp.clip(ix, 0, len(self.inverse_d) - 1)
        iy = jnp.clip(iy, 0, len(self.inverse_q) - 1)

        scale_d = self.inverse_d[ix]
        scale_q = self.inverse_q[iy]
        coefficients = self.patches[ix, iy]

        inside = (
            (currents[0] >= self.breaks_d[0])
            & (currents[0] <= self.breaks_d[-1])
            & (currents[1] >= self.breaks_q[0])
            & (currents[1] <= self.breaks_q[-1])
        )
        # A mapped predicate makes lax.cond evaluate both branches. Reducing
        # over vmap axes keeps one actual branch for the whole mapped group.
        # The continuation remains valid for interior points in mixed groups.
        return jax.lax.cond(
            unvmap_all(inside),
            lambda: self._evaluate_interior(currents, ix, iy, scale_d, scale_q, coefficients),
            lambda: self._evaluate_continuation(currents, ix, iy, scale_d, scale_q, coefficients),
        )

    def _evaluate_interior(self, currents, ix, iy, scale_d, scale_q, coefficients):
        """Original Horner evaluation and analytic Jacobian inside the table."""
        u = (currents[0] - self.breaks_d[ix]) * scale_d
        v = (currents[1] - self.breaks_q[iy]) * scale_q
        rows = coefficients[:, 0, :]
        rows_dv = jnp.zeros_like(rows)

        for b in range(1, self.ky + 1):
            rows_dv = rows_dv * v + rows
            rows = rows * v + coefficients[:, b, :]

        flux = rows[0]
        du = jnp.zeros_like(flux)
        dv = rows_dv[0]
        for a in range(1, self.kx + 1):
            du = du * u + flux
            flux = flux * u + rows[a]
            dv = dv * u + rows_dv[a]

        return flux, jnp.stack((du * scale_d, dv * scale_q), axis=-1)

    def _evaluate_continuation(self, currents, ix, iy, scale_d, scale_q, coefficients):
        """Smooth exterior evaluation, also valid throughout the fitted domain."""

        ad, bd, offset_d, dad, doffset_d = self._continuation_basis(
            currents[0], self.breaks_d, self.breaks_d[ix], scale_d, self.transition_width[0], self.kx
        )
        aq, bq, offset_q, daq, doffset_q = self._continuation_basis(
            currents[1], self.breaks_q, self.breaks_q[iy], scale_q, self.transition_width[1], self.ky
        )

        def contract(d_basis, q_basis):
            return jnp.einsum("a,abf,b->f", d_basis, coefficients, q_basis)

        slope_d = contract(bd, aq)
        slope_q = contract(ad, bq)
        # A tensor product of full tangent bases would also contain
        # offset_d*offset_q*contract(bd, bq). Omit that mixed-offset term:
        # beyond both bands the result is the corner's tangent plane.
        flux = contract(ad, aq) + offset_d * slope_d + offset_q * slope_q
        inductances = jnp.stack(
            (
                contract(dad, aq) + doffset_d * slope_d + offset_q * contract(dad, bq),
                contract(ad, daq) + offset_d * contract(bd, daq) + doffset_q * slope_q,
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
