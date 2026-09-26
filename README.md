# OSG-OT

Code, trained models and figures for the paper *OSG-OT*. 中文说明：[README_zh.md](README_zh.md).

OSG-OT models the evolution of cell states with a flow-map network Φ_Δ(x) = x + Δ·N_θ(x, Δ) and the change of cell mass with a growth network g_φ(x, t). The two networks are trained jointly from single-cell time-series snapshots, with the unbalanced Sinkhorn divergence between predicted and observed point clouds as the loss. The paper evaluates the method on three datasets: a three-gene simulation (Fig 2), A549 EMT (Fig 3) and the HESTA human embryonic heart and liver atlas (Fig 4, 5).

## Layout

`osgot/` is the model library, `experiments/` the per-dataset preprocessing, training and evaluation, `figures/` the plotting scripts with their intermediate data and panel PDFs, `checkpoints/` the models used in the paper and `data/` the raw inputs (large files are not tracked; see `data/README.md`). All paths are defined in `paths.py`; the environment variable `OSGOT_DATA` points the data directory elsewhere. The flow-map network and the semigroup constraint follow the DUE library of Chen & Wu; the rest is the code of this paper.

## Environment

Python 3.12. Install PyTorch first (torch 2.5.1 + CUDA 12.1 was used during development), then

```bash
pip install -r requirements.txt
```

Run every script from the repository root, e.g. `python figures/fig3/fig3bcd_growth.py`.

## Usage

Reproduction has three levels:

1. Redraw the figures. Every plotting script reads the intermediate data next to it by default; no large data or GPU is needed.
2. Recompute the figure data. With `--recompute`, a script loads the models in `checkpoints/` and the raw data in `data/`; nothing is trained.
3. Retrain. Commands below; the output is written to `checkpoints/`, overwriting the directory of the same name.

| Model | Command | Used for |
|---|---|---|
| `sim/seed0` to `seed4` | `python experiments/sim/tigon_protocol.py` | Fig 2 |
| `emt/ae3` | `python experiments/emt/train_ae.py --field ae --dir_weight 1.0 --wfr 0.01` | Fig 3 A–D, F |
| `emt/hvg3000` | `python experiments/emt/train_hvg3000.py` | Fig 3 G–K |
| `hesta/heart_lowd12`, `liver_lowd12` | `python experiments/hesta/lowdim.py --organ heart liver --ncomp 12` | Fig 4, 5 B–F, H |
| `hesta/heart_highdm_pools` | `python experiments/hesta/highdim.py --organ heart --tag highdm_pools --genes-file experiments/hesta/heart/geneset_highdm_pools.txt` | Fig 4 I–L |
| `hesta/liver_highdm17` | `python experiments/hesta/highdim.py --organ liver --tag highdm17 --stage-from CS17` | Fig 5 I–L |

Before training on EMT, run `python experiments/emt/h5ad_to_mat.py` to convert the data. `tigon_protocol.py --no-train` only re-evaluates the saved models.

## Panels and scripts

| Figure | Panel | Script | Output |
|---|---|---|---|
| Fig 1 | method schematic | `fig1/fig1_method.py` | `fig1_method.pdf` |
| Fig 2 | B, C | `fig2/fig2a_traj3d.py`, `fig2b_growth3d.py` | `fig2a.pdf`, `fig2b.pdf` |
| | D, E, F | `fig2/plot_fig2_benchmark.py` | `fig2e.pdf`, `fig2c.pdf`, `fig2d.pdf` |
| Fig 3 | A | `fig3/fig3a_umap.py` | `fig3a.pdf` |
| | B–D | `fig3/fig3bcd_growth.py` | `fig3b.pdf` to `fig3d.pdf` |
| | E | `fig3/fig3e_bubble.py` | `fig3e.pdf` |
| | F, G | `fig3/fig3fg_scores.py` | `fig3f.pdf`, `fig3g.pdf` |
| | H–K | `fig3/fig3hijk_genes.py` | `fig3h.pdf` to `fig3k.pdf` |
| Fig 4, 5 | A | `fig4/fig4a_start_snapshot.py` | `fig4a_start.png` |
| | B, C | `fig4/fig4aa.py` | `fig4a_data.pdf`, `fig4a_pred.pdf` |
| | D | `fig4/fig4bb.py` | `fig4b.pdf` |
| | E, F | `fig4/fig4cd.py` | `fig4d.pdf`, `fig4c.pdf` |
| | G | `fig4/fig4_bubble_earlylate.py` | `fig4e1.pdf`, `fig4e2.pdf` |
| | H | `fig4/fig4ff.py` | `fig4f.pdf` |
| | I–L | `fig4/fig4hh.py` | `fig4h1.pdf` to `fig4h4.pdf` |
| SI | marker bubble plots | `SI/fig4_bubble.py --organ heart` | `SI_fig4e_full_bubble.pdf` |
| | PCA dimension | `experiments/hesta/pca_dim_separability.py` | `fig4_dim_separability.pdf`, `SI_dim_recall.pdf` |

For Fig 5 replace `fig4` by `fig5` in the file names.
