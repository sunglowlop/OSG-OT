# data

Small files are in the repository. Large files are not tracked; place them as listed below, or keep the whole data directory elsewhere and point the environment variable `OSGOT_DATA` to it. The data of the four baseline methods from the TIGON paper is in `experiments/sim/baselines/`, not here.

| Path | Contents | Size | Source | In repo |
|---|---|---|---|---|
| `simulation/sim.mat` | ground truth of the three-gene simulation: `X` is 201 steps × cells × 3 genes, one step per 0.2 time units; steps 0/50/100/150/200 are the snapshots t = 0/10/20/30/40 | 5 MB | `OT_simulations` of the TIGON authors; the generating scripts are in `simulation/matlab/` (`mainmain.m` calls `simulation.m`, `RHS.m`, `parameters.m`) | yes |
| `emt/adata.h5ad` | A549 EMT: 3133 cells × 3000 HVGs (log1p CP10k); `obsm['ae']` 3-D autoencoder coordinates, `obsm['umap']`, `obs['Time']` (0d/8h/1d/3d/7d), `obs['seurat_clusters']`; `raw` holds counts of 13,239 genes | 160 MB | TIGON data package | no |
| `emt/sc_math_data.mat` | converted from `adata.h5ad` by `experiments/emt/h5ad_to_mat.py` (fields `ae`, `X`, `time`); read by the EMT training scripts | 21 MB | generated | no |
| `hesta/Heart.gene.h5ad` | HESTA heart, organ-level file: 26,305 bins × 55,669 genes, `layers['counts']`, `obs.substructure/stage/sample/cellid` | 0.6 GB | HESTA (Pan et al. 2026, Nature) | no |
| `hesta/Liver.gene.h5ad` | HESTA liver, organ-level file: 88,357 bins × 55,034 genes | 1.9 GB | HESTA | no |
| `hesta/sections/<CS>_<ExSy>_HESTA.h5ad` | whole sections (bins of all organs, `obs.celltype` = organ label, `obsm['spatial']`). Used only as the grey background of Fig 4/5 panels A–C, never for training or read-outs. 14 sections are needed: heart CS12-13_E2S3, CS14-15_E1S1, CS17_E1S10, CS18_E1S4, CS19_E2S2, CS20_E2S3, CS23_E1S1; liver CS12-13_E1S2, CS14-15_E1S3, CS17_E1S3, CS18_E1S2, CS19_E1S2, CS20_E1S7, CS23_E2S10 | 57 GB | HESTA | no |
| `hesta/si_tables/` | marker tables extracted from Supplementary Table 2 of the HESTA paper (2a organ markers, 2b substructure markers) | small | HESTA supplementary material | yes |

Which scripts need which data:

- Redrawing figures (any `figures/*/*.py` without `--recompute`): no large files; the scripts read the intermediate CSV / npz next to them.
- Fig 2 `--recompute`: `simulation/sim.mat` and `checkpoints/sim/`.
- Fig 3 `--recompute` and EMT training: `emt/adata.h5ad`; training also needs `sc_math_data.mat`, produced by `experiments/emt/h5ad_to_mat.py`.
- Fig 4/5 `--recompute`, HESTA preprocessing and training: `hesta/Heart.gene.h5ad` and `Liver.gene.h5ad`; the background of panel A also needs the 14 sections in `hesta/sections/` (a missing section is skipped with a message).
