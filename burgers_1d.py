"""u_t + (u^2/2)_x = nu u_xx on (-1, 1),  u(+-1, t) = 0,  u(x, 0) = -sin(pi x).

Legendre-Galerkin in space, Crank-Nicolson + Heun in time:
    M a' = -nu S a + N(a),   N(a) = (u^2/2, phi')
"""
import argparse

import jax
import jax.numpy as jnp
import numpy as np

from src.cn_heun import cn_heun
from src.legendre import LegendreGalerkin
from src.plot import plot_1d


def solve(sp, u0, nu, T, steps):
    """Returns nodal values at every time step, (steps + 1, nodes)."""
    dt = T / steps
    A_lu = jax.scipy.linalg.lu_factor(sp.M / dt + nu / 2 * sp.S)  # factorized once
    B = sp.M / dt - nu / 2 * sp.S
    N = lambda a: sp.dphi @ (sp.w * sp.to_nodal(a) ** 2 / 2)
    traj = cn_heun(lambda r: jax.scipy.linalg.lu_solve(A_lu, r), lambda a: B @ a, N, sp.to_coeff(u0), steps)
    return sp.to_nodal(traj)


def exact(x, t, nu):
    """Cole-Hopf solution by Gauss-Hermite quadrature."""
    s, w = np.polynomial.hermite.hermgauss(150)
    y = np.asarray(x)[..., None] - np.sqrt(4 * nu * t) * s
    e = -np.cos(np.pi * y) / (2 * np.pi * nu)
    g = w * np.exp(e - e.max(axis=-1, keepdims=True))
    return -(g * np.sin(np.pi * y)).sum(-1) / g.sum(-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--N_basis", type=int, default=64)
    parser.add_argument("--nu", type=float, default=0.02)
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    nu, T, steps = args.nu, args.T, args.steps

    def run(N_basis, steps):
        sp = LegendreGalerkin(N_basis)
        u = solve(sp, -jnp.sin(jnp.pi * sp.x), nu, T, steps)
        return sp, u, sp.relative_l2(u[-1], exact(sp.x, T, nu))

    print(f"Time refinement (N_basis={3 * args.N_basis})")
    prev = None
    for k in [1, 2, 4, 8]:
        err = run(3 * args.N_basis, k * steps)[2]
        rate = "" if prev is None else f"  rate {np.log2(prev / err):.2f}"
        print(f"  steps={k * steps:5d}  Rel L2 {err:.3e}{rate}")
        prev = err

    print(f"Space refinement (steps={32 * steps})")
    for N_basis in [args.N_basis // 4, args.N_basis // 2, args.N_basis, 3 * args.N_basis // 2]:
        print(f"  N_basis={N_basis:4d}  Rel L2 {run(N_basis, 32 * steps)[2]:.3e}")

    sp, u, _ = run(args.N_basis, steps)
    idx = [steps // 4, steps // 2, 3 * steps // 4, steps]
    times = [i * T / steps for i in idx]
    plot_1d(np.array(sp.x), np.array(u[jnp.array(idx)]), np.array([exact(sp.x, t, nu) for t in times]), times,
            rf"$u_t + u u_x = \nu u_{{xx}}$,  $\nu$ = {nu:g},  N = {args.N_basis},  steps = {steps}",
            "Burgers_1D", f"solution_nu_{nu:g}_N_{args.N_basis}")
