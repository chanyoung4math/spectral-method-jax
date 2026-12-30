"""Vorticity form of the incompressible Navier-Stokes equations on the torus [0, 2 pi]^2:
    w_t + div(u w) = (1/Re) Laplace(w) + f,   w = v_x - u_y,   div(u) = 0
Kolmogorov forcing f = -n cos(n y), n = 1.

Fourier in space (pseudo-spectral, 2/3 dealiasing), Crank-Nicolson + Heun in time:
    w_hat' = -|k|^2/Re w_hat + N(w_hat),   N(w_hat) = -i k . F(u w) + f_hat
"""
import argparse
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from src.cn_heun import cn_heun
from src.fourier import Fourier2D
from src.plot import plot_2d


@partial(jax.jit, static_argnames=("sp", "steps"))
def solve(sp, w0, f, Re, T, steps):
    """Returns the vorticity on the grid at every time step, (steps + 1, Nx, Nx)."""
    dt = T / steps
    A = 1 / dt + sp.k2 / (2 * Re)  # diagonal in Fourier space
    B = 1 / dt - sp.k2 / (2 * Re)
    f_hat = sp.to_coeff(f)

    def N(w_hat):
        w = sp.to_nodal(w_hat)
        u, v = sp.velocity(w_hat)
        return -1j * (sp.kx * sp.to_coeff(u * w) + sp.ky * sp.to_coeff(v * w)) + f_hat

    traj = cn_heun(lambda r: r / A, lambda a: B * a, N, sp.to_coeff(w0), steps)
    return jax.vmap(sp.to_nodal)(traj)


def forcing(sp, n=1):
    return -n * jnp.cos(n * sp.Y)


def relative_errors(w, w_ref):
    """w, w_ref: (times, n, n). Returns relative L2 and Linf errors, each (times,)."""
    norm = lambda a, order: jnp.linalg.norm(a.reshape(len(a), -1), ord=order, axis=1)
    return [norm(w - w_ref, order) / norm(w_ref, order) for order in (2, jnp.inf)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--Nx", type=int, default=64)
    parser.add_argument("--Re", type=float, default=200.0)
    parser.add_argument("--T", type=float, default=0.5)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    Re, T, steps = args.Re, args.T, round(args.T / args.dt)

    sp = Fourier2D(args.Nx)
    w0 = sp.grf(jax.random.PRNGKey(args.seed))

    # Reference: twice the resolution and 16 times smaller dt
    sp_ref = Fourier2D(2 * args.Nx)
    w_ref = solve(sp_ref, sp.refine(w0, 2), forcing(sp_ref), Re, T, 16 * steps)[::16]

    print(f"Time refinement on the reference grid (Re={Re:g}, T={T:g})")
    prev = None
    for k in [1, 2, 4]:
        w = solve(sp_ref, sp.refine(w0, 2), forcing(sp_ref), Re, T, k * steps)[-1]
        err = jnp.linalg.norm(w - w_ref[-1]) / jnp.linalg.norm(w_ref[-1])
        rate = "" if prev is None else f"  rate {np.log2(prev / err):.2f}"
        print(f"  dt={T / (k * steps):.5f}  Rel L2 {err:.3e}{rate}")
        prev = err

    w = solve(sp, w0, forcing(sp), Re, T, steps)

    # The solution is a Fourier series: evaluate it on a grid 8 times finer for the errors and figure
    idx = jnp.array([steps // 5, steps // 2, steps])
    w_fine = jax.vmap(lambda w: sp.refine(w, 8))(w[idx])
    w_ref_fine = jax.vmap(lambda w: sp_ref.refine(w, 4))(w_ref[idx])
    rel_l2, rel_linf = relative_errors(w_fine, w_ref_fine)
    times = [int(i) * T / steps for i in idx]
    print(f"Nx={args.Nx}, dt={args.dt:g}")
    for t, e2, einf in zip(times, rel_l2, rel_linf):
        print(f"  t={t:.2f}  Rel L2 {e2:.1e}  Rel Linf {einf:.1e}")

    plot_2d(np.array(w_fine), np.array(w_ref_fine), rel_l2, rel_linf, times,
            f"2D Navier-Stokes (vorticity),  Re = {Re:g},  Nx = {args.Nx},  dt = {args.dt:g}",
            "NS_2D", f"solution_Re_{Re:g}_Nx_{args.Nx}_seed_{args.seed}")
