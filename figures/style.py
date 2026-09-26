import matplotlib as mpl
import seaborn as sns

AXIS_LW = 0.25


def apply_style():
    sns.set_style("white")
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "axes.unicode_minus": False,
        "axes.linewidth": AXIS_LW,
        "xtick.bottom": True, "ytick.left": True,
        "xtick.major.width": AXIS_LW, "ytick.major.width": AXIS_LW,
        "xtick.minor.width": AXIS_LW, "ytick.minor.width": AXIS_LW,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "axes.edgecolor": "black",
    })


def thin_spines(ax):
    for s in ax.spines.values():
        s.set_linewidth(AXIS_LW)


def thin_cbar(cb):
    cb.outline.set_linewidth(AXIS_LW)
    cb.ax.tick_params(width=AXIS_LW)
