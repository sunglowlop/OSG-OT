# OSG-OT

论文 *OSG-OT* 的代码、训练好的模型和图。English: [README.md](README.md)。

OSG-OT 用一个流映射网络 Φ_Δ(x) = x + Δ·N_θ(x, Δ) 描述细胞状态随时间的演化，用一个生长网络 g_φ(x, t) 描述细胞质量的变化，二者从单细胞时间序列快照联合训练，损失为预测点云与观测点云之间的非平衡 Sinkhorn 散度。论文在三个数据集上验证：三基因仿真（Fig 2）、A549 EMT（Fig 3）、HESTA 人胚胎心与肝（Fig 4、5）。

## 目录

`osgot/` 是模型库，`experiments/` 是各数据集的预处理、训练与评测，`figures/` 是出图脚本及其中间数据和面板 PDF，`checkpoints/` 是论文使用的模型，`data/` 是原始数据（大文件不入库，见 `data/README.md`）。所有路径在 `paths.py` 中定义，环境变量 `OSGOT_DATA` 可将数据目录指向别处。流映射网络和半群约束的实现方式来自 Chen & Wu 的 DUE 库，其余是本文的代码。

## 环境

Python 3.12。先安装 PyTorch（开发时使用 torch 2.5.1 + CUDA 12.1），再

```bash
pip install -r requirements.txt
```

所有脚本在仓库根目录下运行，例如 `python figures/fig3/fig3bcd_growth.py`。

## 使用

复现分三个层次：

1. 重画图。每个出图脚本默认读取同目录下的中间数据，不需要大数据和 GPU。
2. 重算图的数据。加 `--recompute`，脚本加载 `checkpoints/` 中的模型和 `data/` 中的原始数据，不训练。
3. 重新训练。命令如下，输出写入 `checkpoints/` 并覆盖同名目录。

| 模型 | 命令 | 用于 |
|---|---|---|
| `sim/seed0` 至 `seed4` | `python experiments/sim/tigon_protocol.py` | Fig 2 |
| `emt/ae3` | `python experiments/emt/train_ae.py --field ae --dir_weight 1.0 --wfr 0.01` | Fig 3 A–D、F |
| `emt/hvg3000` | `python experiments/emt/train_hvg3000.py` | Fig 3 G–K |
| `hesta/heart_lowd12`、`liver_lowd12` | `python experiments/hesta/lowdim.py --organ heart liver --ncomp 12` | Fig 4、5 B–F、H |
| `hesta/heart_highdm_pools` | `python experiments/hesta/highdim.py --organ heart --tag highdm_pools --genes-file experiments/hesta/heart/geneset_highdm_pools.txt` | Fig 4 I–L |
| `hesta/liver_highdm17` | `python experiments/hesta/highdim.py --organ liver --tag highdm17 --stage-from CS17` | Fig 5 I–L |

EMT 训练前先运行 `python experiments/emt/h5ad_to_mat.py` 转换数据格式。`tigon_protocol.py --no-train` 只对已有模型重新评测。

## 面板与脚本的对应

| 论文 | 面板 | 脚本 | 输出 |
|---|---|---|---|
| Fig 1 | 方法示意 | `fig1/fig1_method.py` | `fig1_method.pdf` |
| Fig 2 | B、C | `fig2/fig2a_traj3d.py`、`fig2b_growth3d.py` | `fig2a.pdf`、`fig2b.pdf` |
| | D、E、F | `fig2/plot_fig2_benchmark.py` | `fig2e.pdf`、`fig2c.pdf`、`fig2d.pdf` |
| Fig 3 | A | `fig3/fig3a_umap.py` | `fig3a.pdf` |
| | B–D | `fig3/fig3bcd_growth.py` | `fig3b.pdf` 至 `fig3d.pdf` |
| | E | `fig3/fig3e_bubble.py` | `fig3e.pdf` |
| | F、G | `fig3/fig3fg_scores.py` | `fig3f.pdf`、`fig3g.pdf` |
| | H–K | `fig3/fig3hijk_genes.py` | `fig3h.pdf` 至 `fig3k.pdf` |
| Fig 4、5 | A | `fig4/fig4a_start_snapshot.py` | `fig4a_start.png` |
| | B、C | `fig4/fig4aa.py` | `fig4a_data.pdf`、`fig4a_pred.pdf` |
| | D | `fig4/fig4bb.py` | `fig4b.pdf` |
| | E、F | `fig4/fig4cd.py` | `fig4d.pdf`、`fig4c.pdf` |
| | G | `fig4/fig4_bubble_earlylate.py` | `fig4e1.pdf`、`fig4e2.pdf` |
| | H | `fig4/fig4ff.py` | `fig4f.pdf` |
| | I–L | `fig4/fig4hh.py` | `fig4h1.pdf` 至 `fig4h4.pdf` |
| SI | marker 气泡图 | `SI/fig4_bubble.py --organ heart` | `SI_fig4e_full_bubble.pdf` |
| | PCA 维数 | `experiments/hesta/pca_dim_separability.py` | `fig4_dim_separability.pdf`、`SI_dim_recall.pdf` |

Fig 5 的文件名把 `fig4` 换成 `fig5`。
