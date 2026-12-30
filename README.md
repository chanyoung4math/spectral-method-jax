# spectral-method-jax

Time-dependent nonlinear PDEs with spectral methods in JAX. The linear term is treated by Crank-Nicolson and the nonlinear term by Heun's method, so every step solves two linear systems with the same fixed matrix and no Newton iteration is needed.

## Usage

```bash
pip install jax scipy matplotlib

CUDA_VISIBLE_DEVICES=0 python burgers_1d.py  # Legendre-Galerkin  -> figure/Burgers_1D/
CUDA_VISIBLE_DEVICES=0 python ns_2d.py       # Fourier            -> figure/NS_2D/
```

- `burgers_1d.py`: `--N_basis 64 --nu 0.02 --T 1.0 --steps 200`
- `ns_2d.py`: `--Nx 64 --Re 200 --T 0.5 --dt 0.01 --seed 0`

## Time stepping: Crank-Nicolson + Heun (`src/cn_heun.py`)

After the space discretization, both problems have the form

```math
M \dot\alpha = L\alpha + N(\alpha)
```

with a linear diffusion term $`L`$ and a nonlinear term $`N`$. Define the fixed matrices

```math
A = \tfrac{1}{\Delta t} M - \tfrac12 L, \qquad B = \tfrac{1}{\Delta t} M + \tfrac12 L
```

**(1) Predictor** (nonlinear term by forward Euler):

```math
A\,\tilde\alpha = B\,\alpha^{(t)} + N(\alpha^{(t)})
```

**(2) Corrector** (nonlinear term by the trapezoidal average):

```math
A\,\alpha^{(t+1)} = B\,\alpha^{(t)} + \tfrac12\big(N(\alpha^{(t)}) + N(\tilde\alpha)\big)
```

The scheme is second order in $`\Delta t`$. The nonlinear term is explicit, so $`\Delta t`$ is limited by the advection speed.

## 1. Burgers equation (`burgers_1d.py`)

The 1D incompressible condition $`u_x = 0`$ makes 1D Navier-Stokes trivial, so Burgers is used as the 1D model.

```math
u_t + \Big(\tfrac{u^2}{2}\Big)_x = \nu u_{xx} \quad \text{on } (-1,1), \qquad u(\pm1,t) = 0, \qquad u(x,0) = -\sin(\pi x)
```

Legendre-Galerkin basis: $`\phi_k = L_k - L_{k+2}`$ and $`u_N = \sum_k \alpha_k \phi_k`$. Then

```math
M_{jk} = \int \phi_j\phi_k, \qquad L = -\nu S, \quad S_{jk} = \int \phi_j'\phi_k' = (4k+6)\,\delta_{jk}, \qquad
N_j(\alpha) = \int \tfrac12 u_N^2\,\phi_j'
```

$`N`$ is computed at Legendre-Gauss-Lobatto nodes, with enough nodes to be exact. The exact solution is the Cole-Hopf formula.

## 2. 2D Navier-Stokes, vorticity form (`ns_2d.py`)

```math
w_t + \mathbf{u}\cdot\nabla w = \tfrac{1}{Re}\Delta w + f \quad \text{on } [0,2\pi]^2 \text{ (periodic)}, \qquad w = \nabla\times\mathbf{u}, \quad \nabla\cdot\mathbf{u} = 0
```

Fourier basis: $`w = \sum_{\mathbf k} \hat w_{\mathbf k}\, e^{i\mathbf k\cdot\mathbf x}`$. Then $`M = I`$, $`L = -|\mathbf k|^2/Re`$ is diagonal, and

```math
N(\hat w) = -i\mathbf k\cdot\mathcal F(\mathbf u w) + \hat f
```

Each evaluation of $`N`$ takes three steps:

1. Stream function: $`\hat\psi = \hat w/|\mathbf k|^2`$ (from $`-\Delta\psi = w`$), with $`\hat\psi_{\mathbf 0} = 0`$.
2. Velocity: $`\hat u = i k_y\hat\psi`$, $`\hat v = -i k_x\hat\psi`$.
3. Multiply $`u w`$ and $`v w`$ on the grid, transform back, and drop the modes above the 2/3 rule.

The initial vorticity is a sample of $`\mathcal N\big(0,\, 9^2(-\Delta + 3^2 I)^{-5/2}\big)`$ and the forcing is the Kolmogorov forcing $`f = -n\cos(ny)`$ with $`n = 1`$. The reference solution uses twice the resolution and a 16 times smaller $`\Delta t`$. Errors and figures evaluate the Fourier series on a grid 8 times finer than $`N_x`$.

The paper prints $`\Delta\psi = w`$ with $`\mathbf u = \nabla\times\psi\hat{\mathbf z}`$, which gives $`\nabla\times\mathbf u = -w`$. This code uses $`-\Delta\psi = w`$, consistent with $`w = \nabla\times\mathbf u`$.

## Reference

J. Choi et al., Computer Methods in Applied Mechanics and Engineering 420 (2024) 116678, Section 8.
