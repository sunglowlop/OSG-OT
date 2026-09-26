import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns; sns.set_theme(style="darkgrid", palette="deep", context="talk", font_scale=0.8)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from figures import figsave

figsave.set_outdir(Path(__file__).resolve().parent)
rng = np.random.default_rng(0)

fig, ax = plt.subplots(figsize=(15, 7.5))
ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")

def box(x, y, w, h, text, fc, ec="black", fs=11, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                fc="none", ec=ec, lw=1.5))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=fs, fontweight="normal")

def arrow(x1, y1, x2, y2, color="black", style="-|>", lw=1.8, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=18, color=color, lw=lw, ls=ls))

def cloud(cx, cy, n=40, spread=0.32, color="tab:blue", elong=1.0):
    pts = rng.normal(0, spread, (n, 2)) * [elong, 1.0]
    ax.scatter(cx + pts[:, 0], cy + pts[:, 1], s=7, c=color, alpha=0.6, zorder=3)

ax.text(8, 8.6, "Single-cell trajectory inference with a FlowMap and Wasserstein–Fisher–Rao optimal transport",
        ha="center", fontsize=13)

ax.text(1.5, 7.7, "Input: unpaired snapshots", ha="center", fontsize=11)
snap_colors = ["#3b6fb6", "#5a9e6f", "#d98b3a"]
for i, (cx, col, lab) in enumerate(zip([1.0, 1.7, 2.4], snap_colors, ["$t_0$", "$t_k$", "$t_K$"])):
    cloud(cx, 6.3, n=30, spread=0.28, color=col)
    ax.text(cx, 5.3, lab, ha="center", fontsize=10)
ax.text(1.7, 4.2, "point clouds\n(no cell pairing, mass not conserved)", ha="center", fontsize=8.5, color="black")

arrow(3.1, 6.3, 4.3, 6.3)
box(4.3, 5.4, 3.4, 1.9,
    "FlowMap  $\\Phi(x,\\Delta t)$\n$x_{k+1}=x_k+\\Delta t\\,\\mathcal{N}_\\theta(x_k,\\Delta t)$\n(residual net, no ODE solver,\nno adjoint backprop)",
    fc="#dCe8f5", fs=10.5, bold=False)

box(4.3, 2.7, 3.4, 1.5,
    "Growth  $g_\\phi(x,t)$\nweights $w=\\exp\\!\\int g\\,d\\tau$",
    fc="#e8f5e0", fs=10.5)
arrow(6.0, 4.2, 6.0, 5.4, color="black")

arrow(7.7, 6.3, 8.7, 6.3)
cloud(9.6, 6.3, n=40, spread=0.30, color="tab:red", elong=1.3)
ax.text(9.6, 5.2, "predicted cloud\n+ weights $w$", ha="center", fontsize=9)

cloud(12.8, 6.3, n=40, spread=0.30, color="#5a9e6f", elong=1.2)
ax.text(12.8, 5.2, "observed $X_{t_{k+1}}$", ha="center", fontsize=9)
arrow(10.6, 6.6, 11.8, 6.6, style="<|-|>", color="black")
ax.text(11.2, 7.15, "unbalanced Sinkhorn\n(WFR) loss", ha="center", fontsize=9.5,
        color="black")

ax.add_patch(FancyBboxPatch((0.6, 0.4), 14.8, 1.7, boxstyle="round,pad=0.1",
                            fc="none", ec="black", lw=1.2, ls="--"))
ax.text(1.0, 1.75, "Outputs", fontsize=11)
box(2.6, 0.7, 3.7, 1.0, "$\\Phi$  $\\Rightarrow$  cell trajectory\n(direct position prediction)",
    fc="#dCe8f5", fs=10, bold=True)
box(6.7, 0.7, 3.4, 1.0, "$g$  $\\Rightarrow$  growth rate\n(proliferation / death)",
    fc="#e8f5e0", fs=10, bold=True)
box(10.5, 0.85, 4.3, 0.75,
    "$v=\\partial_{\\Delta t}\\Phi|_{0}$  $\\Rightarrow$  velocity  (by-product)",
    fc="#f0f0f0", ec="black", fs=9)

figsave.save(fig, "fig1_method", bbox_inches="tight")
