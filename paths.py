import os, sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("OSGOT_DATA", ROOT / "data"))

SIM_MAT = DATA / "simulation" / "sim.mat"
BASELINES = ROOT / "experiments" / "sim" / "baselines"
EMT_H5AD = DATA / "emt" / "adata.h5ad"
EMT_MAT = DATA / "emt" / "sc_math_data.mat"
HESTA_RAW = DATA / "hesta"
HESTA_SECTIONS = DATA / "hesta" / "sections"
HESTA_SI = DATA / "hesta" / "si_tables"

CKPT = ROOT / "checkpoints"
FIGS = ROOT / "figures"
SIM_RESULTS = ROOT / "experiments" / "sim" / "results"
