import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
from pathlib import Path

OUTDIR = None


def set_outdir(d):
    global OUTDIR
    OUTDIR = Path(d)
    OUTDIR.mkdir(parents=True, exist_ok=True)


def save(fig, name, **kw):
    out = OUTDIR / f"{name}.pdf"
    try:
        fig.savefig(out, **kw)
    except PermissionError:
        print(f"SKIP (PDF 被打开锁住,先关掉再重出): {out}")
        return out
    print(f"saved: {out}")
    return out
