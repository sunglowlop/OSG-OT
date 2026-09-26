# checkpoints

Models used in the paper. Each directory holds `osg_net` (the flow map Φ, a pickled `osgot.networks.osgnet`) and `g_net` (the growth network, `osgot.networks.growth_net`), plus `norm_stats.npz` with the coordinate normalisation where one is needed. The simulation models have no `norm_stats.npz`: their scaling is recomputed from `sim.mat` by `experiments/sim/common.load_scaled`.

Loading: `torch.load(path / "osg_net", map_location="cpu", weights_only=False)`; `osgot` must be importable.

| Directory | Data and representation | Input dim | Training | Panels |
|---|---|---|---|---|
| `sim/seed0` to `seed4` | three-gene simulation, raw coordinates scaled to [−2, 2] | 3 | multi-start, direction term λ=2 δ=0.1, WFR 0.01, m=2, 500 epochs, all cells of every snapshot, seeds 0–4 | Fig 2 B–F |
| `emt/ae3` | A549 EMT, 3-D autoencoder coordinates, range-scaled and mean-centred per axis | 3 | multi-start, direction term λ=1, WFR 0.01, m=2, 1500 epochs, all cells | Fig 3 A–D, F |
| `emt/hvg3000` | A549 EMT, log expression of 3000 HVGs, range-scaled and mean-centred per gene | 3000 | as above, 800 epochs | Fig 3 G–K |
| `hesta/heart_lowd12` | HESTA heart, PCA-12 fitted on all 26,305 bins, each dimension in [−1, 1] | 12 | multi-start, direction term λ=1, WFR 0.01, m=2, 300 epochs, at most 2000 bins per stage | Fig 4 B–F, H |
| `hesta/liver_lowd12` | HESTA liver, PCA-12 fitted on all 88,357 bins | 12 | as above | Fig 5 B–F, H |
| `hesta/heart_highdm_pools` | HESTA heart, log expression of 3037 genes (HVG3000 ∪ markers, list in `experiments/hesta/heart/geneset_highdm_pools.txt`), mean-centred | 3037 | as above, 1500 epochs, 7 stages | Fig 4 I–L |
| `hesta/liver_highdm17` | HESTA liver, 3021 genes (list in `norm_stats.npz['genes']`), mean-centred | 3021 | as above, 1500 epochs, stages CS17–CS23 only | Fig 5 I–L |
