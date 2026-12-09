import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
import pytest


# Each is (fn, lower, upper, root), with `fn` increasing across the bracket.
_problems = (
    (lambda x, _: jnp.cos(x) - x, 0.0, 1.0, 0.7390851332151607),
    (lambda x, _: x**3 - 2 * x - 5, 2.0, 3.0, 2.0945514815423265),
    (lambda x, _: jnp.exp(x) - 3, -5.0, 5.0, jnp.log(3.0)),
    (lambda x, _: jnp.tanh(10 * (x - 0.3)), -1.0, 2.0, 0.3),
    (lambda x, _: 2 - 1 / x, 0.1, 10.0, 0.5),
)


def _solve(solver, fn, lower, upper, y0=None, **kwargs):
    y0 = 0.5 * (lower + upper) if y0 is None else y0
    options = dict(lower=lower, upper=upper)
    return optx.root_find(fn, solver, y0, options=options, **kwargs)


@pytest.mark.parametrize("fn, lower, upper, root", _problems)
@pytest.mark.parametrize("sign", [1, -1])
def test_vs_bisection(fn, lower, upper, root, sign):
    # `sign=-1` flips the sign convention: `fn(lower) > 0 > fn(upper)`.
    signed_fn = lambda x, args: sign * fn(x, args)
    tol = 1e-10
    bisection = _solve(optx.Bisection(tol, tol), signed_fn, lower, upper)
    chandrupatla = _solve(optx.Chandrupatla(tol, tol), signed_fn, lower, upper)
    assert chandrupatla.result == optx.RESULTS.successful
    assert jnp.allclose(chandrupatla.value, root, rtol=1e-8, atol=1e-8)
    assert chandrupatla.stats["num_steps"] < bisection.stats["num_steps"] // 3


def test_flat_root_not_much_worse_than_bisection():
    # Chandrupatla's method is slow if the function is flat at the root, but bounded.
    fn = lambda x, _: x**9
    bisection = _solve(optx.Bisection(1e-12, 1e-12), fn, -1.0, 1.3)
    chandrupatla = _solve(optx.Chandrupatla(1e-12, 1e-12), fn, -1.0, 1.3)
    assert jnp.allclose(chandrupatla.value, 0, atol=1e-10)
    assert chandrupatla.stats["num_steps"] <= 1.25 * bisection.stats["num_steps"]


@pytest.mark.parametrize("y0", [-5.0, 5.0, 0.0, 0.2, 0.999])
def test_initial_point(y0):
    # `y0` is the first point evaluated if inside the bracket, else the midpoint.
    points = []

    def fn(x, _):
        jax.debug.callback(points.append, x)
        return x - 0.3

    sol = _solve(optx.Chandrupatla(1e-10, 1e-10), fn, 0.0, 1.0, y0=y0)
    assert jnp.allclose(sol.value, 0.3)
    # The first two calls are the endpoints, the third is the first trial point.
    assert jnp.allclose(points[2], y0 if 0 < y0 < 1 else 0.5)


@pytest.mark.parametrize("root", [0.0, 1.0])
def test_root_at_endpoint(root):
    sol = _solve(optx.Chandrupatla(1e-10, 1e-10), lambda x, _: x - root, 0.0, 1.0)
    assert sol.result == optx.RESULTS.successful
    assert sol.value == root
    assert sol.stats["num_steps"] == 0


def test_not_bracketed():
    solver = optx.Chandrupatla(1e-10, 1e-10)
    sol = _solve(solver, lambda x, _: x**2 + 1, -1.0, 1.0, throw=False)
    assert sol.result == optx.RESULTS.root_not_bracketed
    assert jnp.isnan(sol.value)
    with pytest.raises(eqx.EquinoxRuntimeError, match="not contained in the bracket"):
        _solve(solver, lambda x, _: x**2 + 1, -1.0, 1.0)


def test_nan_in_interior():
    fn = lambda x, _: jnp.where(jnp.abs(x - 0.4) < 0.3, jnp.nan, x - 0.2)
    sol = _solve(optx.Chandrupatla(1e-10, 1e-10), fn, 0.0, 1.0, throw=False)
    assert sol.result == optx.RESULTS.nonfinite
    assert jnp.isnan(sol.value)


@pytest.mark.parametrize("nan_at", [0.0, 1.0])
def test_nan_at_endpoint_only(nan_at):
    fn = lambda x, _: jnp.where(x == nan_at, jnp.nan, x - 0.2)
    sol = _solve(optx.Chandrupatla(1e-10, 1e-10), fn, 0.0, 1.0, throw=False)
    assert sol.result == optx.RESULTS.nonfinite
    assert sol.stats["num_steps"] == 0
    assert jnp.isnan(sol.value)


def test_infinite_function_values():
    # The function is infinite at an endpoint, and the first interpolation is not
    # possible.
    fn = lambda x, _: 1 / x - 2
    sol = _solve(optx.Chandrupatla(1e-10, 1e-10), fn, 0.0, 4.0)
    assert sol.result == optx.RESULTS.successful
    assert jnp.allclose(sol.value, 0.5)


@pytest.mark.parametrize("atol, rtol", [(1e-3, 0.0), (0.0, 1e-3), (1e-3, 1e-3)])
def test_tolerances(atol, rtol):
    # The returned point is the end of a bracket of width at most `atol + rtol * |x|`,
    # and `fn` is steep here, so `fn` is small there too.
    fn = lambda x, _: jnp.exp(x) - 3
    sol = _solve(optx.Chandrupatla(rtol, atol), fn, -5.0, 5.0)
    root = jnp.log(3.0)
    assert jnp.abs(sol.value - root) <= atol + rtol * jnp.abs(root)
    # The final bracket is no wider than the tolerance, and not much narrower.
    width = jnp.abs(sol.state.x2 - sol.state.x1)
    tol = jnp.maximum(atol + rtol * jnp.abs(sol.value), 4 * jnp.finfo(width.dtype).eps)
    assert width <= tol
    assert width > tol / 1e3
    tight = _solve(optx.Chandrupatla(rtol / 1e3, atol / 1e3), fn, -5.0, 5.0)
    assert sol.stats["num_steps"] < tight.stats["num_steps"]


@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
@pytest.mark.parametrize("which", ["lower", "upper", "y0"])
def test_nonfinite_bounds_and_y0(bad, which):
    lower, upper, y0 = 0.0, 3.0, 1.0
    if which == "lower":
        lower = bad
    elif which == "upper":
        upper = bad
    else:
        y0 = bad
    solver = optx.Chandrupatla(1e-10, 1e-10)
    sol = _solve(solver, lambda x, _: x - 1.5, lower, upper, y0=y0, throw=False)
    assert sol.result == optx.RESULTS.nonfinite
    assert jnp.isnan(sol.value)


@pytest.mark.parametrize("y0", [0.5, 9.0])
def test_reversed_bracket_and_y0(y0):
    fn = lambda x, _: x - 1.0
    sol = _solve(optx.Chandrupatla(1e-10, 1e-10), fn, 3.0, -2.0, y0=y0)
    assert jnp.allclose(sol.value, 1.0)


def test_max_steps():
    sol = _solve(
        optx.Chandrupatla(0.0, 0.0),
        lambda x, _: x**3,
        -1.0,
        2.0,
        max_steps=5,
        throw=False,
    )
    assert sol.result == optx.RESULTS.nonlinear_max_steps_reached
    assert jnp.isfinite(sol.value)


def test_jit_and_vmap():
    # Each element of the batch is solved independently: one is not bracketed, and one
    # has an endpoint that is the root.
    lowers = jnp.array([0.0, 0.0, 1.0, 0.0])
    uppers = jnp.array([1.0, 1.0, 2.0, 1.0])
    shifts = jnp.array([0.3, 2.0, 1.0, 0.0])  # Root at `shift`.
    solver = optx.Chandrupatla(1e-10, 1e-10)

    @jax.jit
    @jax.vmap
    def run(lower, upper, shift):
        fn = lambda x, shift: x - shift
        options = dict(lower=lower, upper=upper)
        return optx.root_find(
            fn, solver, 0.5 * (lower + upper), shift, options=options, throw=False
        )

    sol = run(lowers, uppers, shifts)
    assert jnp.allclose(sol.value, jnp.array([0.3, jnp.nan, 1.0, 0.0]), equal_nan=True)
    successful = optx.RESULTS.successful
    not_bracketed = optx.RESULTS.root_not_bracketed
    assert (sol.result == successful).tolist() == [True, False, True, True]
    assert (sol.result == not_bracketed).tolist() == [False, True, False, False]


def test_float32():
    fn = lambda x, _: x**3 - 2 * x - 5
    lower, upper = jnp.float32(2.0), jnp.float32(3.0)
    sol = _solve(optx.Chandrupatla(0.0, 0.0), fn, lower, upper)
    assert sol.value.dtype == jnp.float32
    assert sol.result == optx.RESULTS.successful
    assert jnp.allclose(sol.value, 2.0945514815423265, rtol=1e-6)


def test_aux_and_args():
    def fn(x, a):
        return x**3 - a, x

    solver = optx.Chandrupatla(1e-12, 1e-12)
    options = dict(lower=0.0, upper=3.0)
    sol = optx.root_find(fn, solver, 1.0, 8.0, options=options, has_aux=True)
    assert jnp.allclose(sol.value, 2.0)
    assert sol.aux is not None


def test_implicit_gradient():
    # The root of `x^3 = a` is `a^(1/3)`, with derivative `1 / (3 a^(2/3))`.
    solver = optx.Chandrupatla(1e-12, 1e-12)
    options = dict(lower=0.0, upper=3.0)

    def root(a):
        return optx.root_find(
            lambda x, a: x**3 - a, solver, 1.0, a, options=options
        ).value

    a = jnp.array(8.0)
    assert jnp.allclose(jax.grad(root)(a), 1 / (3 * a ** (2 / 3)))


def test_scalar_only():
    solver = optx.Chandrupatla(1e-10, 1e-10)
    with pytest.raises(ValueError, match="scalar input"):
        optx.root_find(
            lambda x, _: x,
            solver,
            0.5,
            options=dict(lower=jnp.zeros(2), upper=jnp.ones(2)),
        )
