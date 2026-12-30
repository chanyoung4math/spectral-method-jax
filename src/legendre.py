"""1D Legendre-Galerkin basis with homogeneous Dirichlet conditions on (-1, 1)."""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import eval_legendre, roots_jacobi

jax.config.update("jax_enable_x64", True)


class LegendreGalerkin:
    """phi_k = L_k - L_{k+2},  phi_k' = -(2k + 3) L_{k+1},  k = 0, ..., N_basis - 1."""

    def __init__(self, N_basis=64):
        self.N_basis = N_basis
        # Legendre-Gauss-Lobatto nodes, enough to integrate u^2 phi' exactly (no aliasing)
        n = 3 * N_basis // 2 + 4
        x = np.concatenate([[-1.0], roots_jacobi(n - 2, 1, 1)[0], [1.0]])
        w = 2 / (n * (n - 1) * eval_legendre(n - 1, x) ** 2)
        k = np.arange(N_basis)[:, None]

        self.x, self.w = jnp.array(x), jnp.array(w)
        self.phi = jnp.array(eval_legendre(k, x) - eval_legendre(k + 2, x))  # (N_basis, n)
        self.dphi = jnp.array(-(2 * k + 3) * eval_legendre(k + 1, x))
        self.M = (self.phi * self.w) @ self.phi.T    # mass, pentadiagonal
        self.S = (self.dphi * self.w) @ self.dphi.T  # stiffness, diagonal

    def to_coeff(self, u):
        """Nodal values -> coefficients (L2 projection)."""
        return jnp.linalg.solve(self.M, self.phi @ (self.w * u))

    def to_nodal(self, a):
        """Coefficients (..., N_basis) -> nodal values (..., n)."""
        return a @ self.phi

    def relative_l2(self, u, u_true):
        return jnp.sqrt(self.w @ (u - u_true) ** 2 / (self.w @ u_true**2))
