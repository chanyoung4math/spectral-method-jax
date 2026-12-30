"""2D Fourier basis on the torus [0, 2 pi]^2."""
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


class Fourier2D:
    def __init__(self, Nx=64):
        self.Nx = Nx
        x = 2 * jnp.pi * jnp.arange(Nx) / Nx
        self.X, self.Y = jnp.meshgrid(x, x, indexing="ij")
        k = jnp.fft.fftfreq(Nx, 1 / Nx)  # integer wavenumbers
        self.kx, self.ky = jnp.meshgrid(k, k, indexing="ij")
        self.k2 = self.kx**2 + self.ky**2
        self.k2_inv = jnp.where(self.k2 > 0, 1 / jnp.where(self.k2 > 0, self.k2, 1), 0)
        # 2/3 rule: products of two kept modes do not alias onto kept modes
        k_max = (Nx - 1) // 3
        self.dealias = (jnp.abs(self.kx) <= k_max) & (jnp.abs(self.ky) <= k_max)

    def to_coeff(self, w):
        return jnp.fft.fft2(w) * self.dealias

    def to_nodal(self, w_hat):
        return jnp.fft.ifft2(w_hat).real

    def velocity(self, w_hat):
        """Solve -Laplace(psi) = w, then u = psi_y, v = -psi_x."""
        psi_hat = w_hat * self.k2_inv
        return self.to_nodal(1j * self.ky * psi_hat), self.to_nodal(-1j * self.kx * psi_hat)

    def grf(self, key, sigma=9.0, tau=3.0, alpha=2.5):
        """Zero-mean sample of N(0, sigma^2 (-Laplace + tau^2)^{-alpha}), limited to the kept modes."""
        noise_hat = self.to_coeff(jax.random.normal(key, (self.Nx, self.Nx)))
        sqrt_eig = (sigma * (self.k2 + tau**2) ** (-alpha / 2)) * (self.k2 > 0)
        return self.to_nodal(noise_hat * sqrt_eig) * self.Nx / (2 * jnp.pi)

    def refine(self, w, factor):
        """Evaluate the same trigonometric polynomial on a grid `factor` times finer."""
        n, m = self.Nx, factor * self.Nx
        pad = (m - n) // 2
        w_hat = jnp.pad(jnp.fft.fftshift(self.to_coeff(w)), pad)
        return jnp.fft.ifft2(jnp.fft.ifftshift(w_hat)).real * factor**2
