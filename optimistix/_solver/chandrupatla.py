from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, PyTree, Scalar

from .._custom_types import Aux, Fn
from .._root_find import AbstractRootFinder
from .._solution import RESULTS


def _safe_div(a, b):
    zero = b == 0
    return jnp.where(zero, 0.0, a / jnp.where(zero, 1.0, b))


class _ChandrupatlaState(eqx.Module):
    # The bracket is `[x1, x2]`, with `f1` and `f2` of opposite sign (or zero). `x1` is
    # the most recent point, and `x3` is the point that was dropped from the bracket
    # at the last step.
    x1: Scalar
    f1: Scalar
    x2: Scalar
    f2: Scalar
    x3: Scalar
    f3: Scalar
    # Where the next evaluation is made, as a fraction of the way from `x1` to `x2`.
    t: Scalar
    # Records a failure; `terminate` reports it, and `postprocess` returns NaN.
    result: RESULTS


class Chandrupatla(AbstractRootFinder[Scalar, Scalar, Aux, _ChandrupatlaState]):
    """Chandrupatla's method of root finding. This may only be used with functions
    `R->R`, i.e. functions with scalar input and scalar output.

    This requires the following `options`:

    - `lower`: The lower bound on the interval which contains the root.
    - `upper`: The upper bound on the interval which contains the root.

    Which are passed as, for example,
    `optimistix.root_find(..., options=dict(lower=0, upper=1))`. The function must
    change sign (or be zero) between `lower` and `upper`; either way round is fine.

    This algorithm keeps a bracket `[x1, x2]` around the root, as
    [`optimistix.Bisection`][] does. At each step it fits an inverse quadratic
    interpolation through the three most recent points, and evaluates the function
    where that curve crosses zero. It does this only when
    Chandrupatla's (1997) condition says that this will shrink the bracket quickly, and
    bisects otherwise. For smooth functions this typically needs far fewer function
    evaluations than bisection, which is the point of using it when evaluating the
    function is expensive. For badly behaved functions it is never much worse than
    bisection. The implementation follows Scherer's presentation of the method.

    The initial value `y0` passed to [`optimistix.root_find`][] is the first point at
    which the function is evaluated, as it is for `optimistix.Bisection`. If it is
    not strictly between `lower` and `upper` then the midpoint is used instead.

    The solve stops once the bracket has width at most `atol + rtol * |x|`, or
    ``4 * eps * |x|`` for the floating-point precision `eps` (whichever is larger), or
    once the function is exactly zero at a point. The point with the smaller value of
    `|fn|` is returned. If the root is exactly zero then `atol=0` makes the solve run
    until `max_steps`, unless the function evaluates to exactly zero there.

    The `aux` output is the one from the last step's evaluation of `fn`, which is not
    necessarily at the returned value, and is zero if no step was taken. The gradient
    of a failed solve is not meaningful.

    Failures are reported through the `result` of the solve, rather than raised
    inside the solve, so that for example `jax.vmap` solves each element of a batch
    independently. If `throw=False` then the value is NaN for any element for which
    there is a failure:

    - if `fn(lower)` and `fn(upper)` have the same strict sign then the result is
        `optimistix.RESULTS.root_not_bracketed`;
    - if `lower`, `upper`, `y0` or any evaluated function value is not finite then
        the result is `optimistix.RESULTS.nonfinite`. (Only function values of `inf`
        or `-inf` are allowed; they cause the step to be a bisection.)

    ??? cite "References"

        Chandrupatla, T. R. (1997). A new hybrid quadratic/bisection algorithm for
        finding the zero of a nonlinear function without using derivatives. Advances
        in Engineering Software, 28(3), 145-149.

        Scherer, P. O. J. (2016). Computational Physics (2nd ed.), Springer.
    """

    rtol: float
    atol: float
    # All norms are the same for scalars.
    norm: ClassVar[Callable[[PyTree], Scalar]] = jnp.abs

    def _converged(self, x1, f1, x2, f2):
        """Returns the better endpoint, whether to stop, and the minimum value of `t`,
        which keeps the next evaluation at least `tol` away from the endpoints.
        """
        use1 = jnp.abs(f1) < jnp.abs(f2)
        xm = jnp.where(use1, x1, x2)
        fm = jnp.where(use1, f1, f2)
        width = jnp.abs(x2 - x1)
        eps = jnp.finfo(width.dtype).eps
        scale = jnp.abs(xm)
        # `tol` is half of the tolerance on the width of the bracket.
        tol = jnp.maximum(2 * eps * scale, 0.5 * (self.atol + self.rtol * scale))
        return xm, (fm == 0) | (2 * tol >= width), _safe_div(tol, width)

    def init(
        self,
        fn: Fn[Scalar, Scalar, Aux],
        y: Scalar,
        args: PyTree,
        options: dict[str, Any],
        f_struct: jax.ShapeDtypeStruct,
        aux_struct: PyTree[jax.ShapeDtypeStruct],
        tags: frozenset[object],
    ) -> _ChandrupatlaState:
        lower = jnp.asarray(options["lower"], f_struct.dtype)
        upper = jnp.asarray(options["upper"], f_struct.dtype)
        del options, aux_struct
        if jnp.shape(y) != () or jnp.shape(lower) != () or jnp.shape(upper) != ():
            raise ValueError(
                "Chandrupatla can only be used to find the roots of a function taking "
                "a scalar input."
            )
        if not isinstance(f_struct, jax.ShapeDtypeStruct) or f_struct.shape != ():
            raise ValueError(
                "Chandrupatla can only be used to find the roots of a function "
                "producing a scalar output."
            )
        lower_val, _ = fn(lower, args)
        upper_val, _ = fn(upper, args)
        nonfinite = (
            ~(jnp.isfinite(lower) & jnp.isfinite(upper) & jnp.isfinite(y))
            | jnp.isnan(jnp.array([lower_val, upper_val])).any()
        )
        not_bracketed = jnp.sign(lower_val) * jnp.sign(upper_val) > 0
        result = RESULTS.where(
            nonfinite,
            RESULTS.nonfinite,
            RESULTS.where(
                not_bracketed, RESULTS.root_not_bracketed, RESULTS.successful
            ),
        )
        t = _safe_div(y - lower, upper - lower)
        t = jnp.where((t > 0) & (t < 1), t, 0.5)
        return _ChandrupatlaState(
            lower, lower_val, upper, upper_val, upper, upper_val, t, result
        )

    def step(
        self,
        fn: Fn[Scalar, Scalar, Aux],
        y: Scalar,
        args: PyTree,
        options: dict[str, Any],
        state: _ChandrupatlaState,
        tags: frozenset[object],
    ) -> tuple[Scalar, _ChandrupatlaState, Aux]:
        del y, options
        x1, f1, x2, f2 = state.x1, state.f1, state.x2, state.f2
        x_new = x1 + state.t * (x2 - x1)
        f_new, aux = fn(x_new, args)

        # Shrink the bracket to `[x_new, x1]` or `[x_new, x2]`, whichever has a sign
        # change. The other endpoint is dropped, and becomes `x3`.
        same = jnp.sign(f_new) == jnp.sign(f1)
        x1, f1, x2, f2, x3, f3 = (
            x_new,
            f_new,
            jnp.where(same, x2, x1),
            jnp.where(same, f2, f1),
            jnp.where(same, x1, x2),
            jnp.where(same, f1, f2),
        )
        y_new, _, t_min = self._converged(x1, f1, x2, f2)

        # Inverse quadratic interpolation if the point is in the region where it
        # converges quickly (Chandrupatla's condition), else bisection. Non-finite
        # values are zeroed so that every ratio is finite, and since they do not
        # satisfy the condition they result in bisection.
        finite = jnp.isfinite(f1) & jnp.isfinite(f2) & jnp.isfinite(f3)
        g1, g2, g3 = (jnp.where(finite, f, 0.0) for f in (f1, f2, f3))
        # The condition below is false at `xi = 0` and `xi = 1`, which `clip` maps
        # out-of-range values to.
        xi = jnp.clip(_safe_div(x1 - x2, x3 - x2), 0, 1)
        phi = _safe_div(g1 - g2, g3 - g2)
        interpolate = finite & (1 - jnp.sqrt(1 - xi) < phi) & (phi < jnp.sqrt(xi))
        t_interp = _safe_div(g1, g2 - g1) * _safe_div(g3, g2 - g3) + _safe_div(
            x3 - x1, x2 - x1
        ) * _safe_div(g1, g3 - g1) * _safe_div(g2, g3 - g2)
        t = jnp.clip(jnp.where(interpolate, t_interp, 0.5), t_min, 1 - t_min)

        result = RESULTS.where(jnp.isnan(f_new), RESULTS.nonfinite, state.result)
        new_state = _ChandrupatlaState(x1, f1, x2, f2, x3, f3, t, result)
        return y_new, new_state, aux

    def terminate(
        self,
        fn: Fn[Scalar, Scalar, Aux],
        y: Scalar,
        args: PyTree,
        options: dict[str, Any],
        state: _ChandrupatlaState,
        tags: frozenset[object],
    ) -> tuple[Bool[Array, ""], RESULTS]:
        del fn, y, args, options
        _, converged, _ = self._converged(state.x1, state.f1, state.x2, state.f2)
        # The loop stops by itself when `state.result` is a failure.
        return converged, state.result

    def postprocess(
        self,
        fn: Fn[Scalar, Scalar, Aux],
        y: Scalar,
        aux: Aux,
        args: PyTree,
        options: dict[str, Any],
        state: _ChandrupatlaState,
        tags: frozenset[object],
        result: RESULTS,
    ) -> tuple[Scalar, Aux, dict[str, Any]]:
        best, _, _ = self._converged(state.x1, state.f1, state.x2, state.f2)
        failed = state.result != RESULTS.successful
        return jnp.where(failed, jnp.nan, best), aux, {}


Chandrupatla.__init__.__doc__ = """**Arguments:**

- `rtol`: Relative tolerance for terminating solve.
- `atol`: Absolute tolerance for terminating solve.
"""
