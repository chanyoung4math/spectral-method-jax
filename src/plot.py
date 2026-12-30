import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NODES = dict(marker="o", markersize=4.2, markerfacecolor="white", markeredgewidth=1.4)


def _save(fig, pde_type, name):
    folder = os.path.join(os.path.dirname(__file__), "..", "figure", pde_type)
    os.makedirs(folder, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_1d(x, u, u_true, times, title, pde_type, name):
    """u, u_true: (len(times), nodes). Rows: solution, absolute error. Columns: time."""
    fig, axs = plt.subplots(2, len(times), figsize=(6 * len(times), 11), squeeze=False)
    fig.suptitle(title, fontsize=22)
    for j, t in enumerate(times):
        axs[0, j].plot(x, u[j], "b-", linewidth=3, label="Spectral $u_N$ (nodes)", **NODES)
        axs[0, j].plot(x, u_true[j], "r--", linewidth=2, label="Exact $u$")
        axs[0, j].set_title(f"Solution, t = {t:.2f}", fontsize=20)
        axs[0, j].legend(fontsize=15)
        axs[1, j].plot(x, np.abs(u[j] - u_true[j]), "k--", linewidth=2, **NODES)
        axs[1, j].set_title("Absolute Error $|u_N-u|$", fontsize=20)
        axs[1, j].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        for ax in axs[:, j]:
            ax.set_xlabel("$x$", fontsize=18)
            ax.tick_params(labelsize=15)
            ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, pde_type, name)


def plot_2d(w, w_ref, rel_l2, rel_linf, times, title, pde_type, name):
    """w, w_ref: (len(times), n, n) on a fine grid. Rows: reference, solution, absolute error. Columns: time."""
    fig, axs = plt.subplots(3, len(times), figsize=(6 * len(times), 18), squeeze=False)
    fig.suptitle(title, fontsize=22, y=0.99)
    for j, t in enumerate(times):
        vmin, vmax = w_ref[j].min(), w_ref[j].max()
        rows = [(w_ref[j], f"Reference $w$, t = {t:.2f}", "jet", vmin, vmax),
                (w[j], f"Spectral $w_N$, t = {t:.2f}\nRel $L^2$ {rel_l2[j]:.1e}  |  Rel $L^\\infty$ {rel_linf[j]:.1e}", "jet", vmin, vmax),
                (np.abs(w[j] - w_ref[j]), "Absolute Error", "hot", None, None)]
        for ax, (field, label, cmap, lo, hi) in zip(axs[:, j], rows):
            im = ax.imshow(field.T, origin="lower", extent=(0, 2 * np.pi, 0, 2 * np.pi),
                           cmap=cmap, vmin=lo, vmax=hi)
            fig.colorbar(im, ax=ax, shrink=0.85)
            ax.set_title(label, fontsize=18)
            ax.set_xlabel("$x$", fontsize=16)
            ax.set_ylabel("$y$", fontsize=16)
    _save(fig, pde_type, name)
