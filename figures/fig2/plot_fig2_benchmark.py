import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pandas as pd
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42; matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import seaborn as sns
from paths import SIM_RESULTS

_HERE = Path(__file__).resolve().parent
METHOD_ORDER = ["TIGON", "Balanced OT", "TrajectoryNet", "MIOFlow", "OSG-OT"]
PALETTE = {m: ("#C44E52" if m == "OSG-OT" else "#4C72B0") for m in METHOD_ORDER}
PANELS = [("velocity", "fig2c"), ("growth", "fig2d"), ("trajectory", "fig2e")]


def save(fig, name, **kw):
    fig.savefig(_HERE / f"{name}.pdf", **kw)
    print(f"saved: {_HERE / name}.pdf")


def plot_box(df, metric, figname):
    dfm = df[df["metric"] == metric]
    sns.set_theme(style="ticks", font="Arial")
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    sns.boxplot(data=dfm, x="method", y="mse", hue="method", order=METHOD_ORDER, hue_order=METHOD_ORDER,
                palette=PALETTE, dodge=False, legend=False, showfliers=False, ax=ax)
    ax.set_xlabel("Method"); ax.set_ylabel("MSE"); ax.set_title(f"{metric} (TIGON protocol)")
    ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=30, bottom=True, length=4, width=1)
    ax.tick_params(axis="y", which="both", left=True, labelleft=True, length=4, width=1, colors="black")
    ax.yaxis.set_ticks_position("left"); ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_color("black"); spine.set_linewidth(1)
    fig.tight_layout(); save(fig, figname, bbox_inches="tight"); plt.close(fig)


def main():
    df = pd.read_csv(SIM_RESULTS / "bench_long.csv")
    for metric, figname in PANELS:
        plot_box(df, metric, figname)
    g = df.groupby(["metric", "method"]).mse.mean().unstack(0)
    print("\n均值（TIGON 口径）："); print(g.loc[METHOD_ORDER].to_string(float_format=lambda v: f"{v:.6g}"))


if __name__ == "__main__":
    main()
