"""Crank-Nicolson (linear term) + Heun (nonlinear term) for  M a' = L a + N(a)."""
import jax
import jax.numpy as jnp


def cn_heun(solve_A, apply_B, N, a0, steps):
    """Returns the coefficients at every time step, (steps + 1, ...).

    solve_A(r) = A^{-1} r  with  A = M/dt - L/2
    apply_B(a) = B a       with  B = M/dt + L/2
    N(a)       = nonlinear term + forcing

    Predictor:  A a_tilde = B a^t + N(a^t)
    Corrector:  A a^{t+1} = B a^t + (N(a^t) + N(a_tilde)) / 2
    """
    def step(a, _):
        Ba, Na = apply_B(a), N(a)
        a_tilde = solve_A(Ba + Na)
        a_new = solve_A(Ba + (Na + N(a_tilde)) / 2)
        return a_new, a_new

    _, traj = jax.lax.scan(step, a0, None, length=steps)
    return jnp.concatenate([a0[None], traj])
