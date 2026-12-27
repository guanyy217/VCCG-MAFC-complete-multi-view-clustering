# VCCG-MAFC · Complete Multi-View Fuzzy Clustering

**[学生交接说明 · 全文重写、逐图重画和实验复核](HANDOFF.md)**

## Reproduce the figures

[绘图代码、数据和中文说明](figures/README.md) · [Plotting inputs and Python scripts](figures/)

Use a separate Python environment for the plotting dependencies. From the repository root, run

~~~bash
python -m pip install -r figures/requirements.txt
python figures/reproduce.py --out plots
~~~

## Current manuscript · five evaluation starts

[中文操作说明、参数和逐项结果](current/README.md) · [Current solver and controls](current/)

Use the commands below for the Image Segmentation (IS) column of Tables 2 and 3. The bundled example covers the full model, the tied variant, crossed settings and the component and link controls. It uses the same [single public dataset](DATA.md) as the earlier release. Use a fresh Python 3.13 environment in the repository root.

~~~shell
python -m pip install -r current/requirements.txt
python current/experiment.py fit --out demo
python current/experiment.py score --out demo
~~~

The CPU fit uses start 0 to choose settings without class labels. The scorer evaluates starts 1 through 5 and checks 315 metric values. Under separate calibration, V and T reach **63.51 ± 2.37** and **63.31 ± 5.91** accuracy in percent. The uniform-weight and one-pass controls attain 66.94 and 67.85. See [all settings and results](current/README.md) for the limits of this comparison.

## Does the connection effect survive fixed weights?

A later matched control in Section 4.4 fixes both sets of weights. J and L start from the same graphs and keep a copy and a multiplier per view. J can update the shared-branch connections separately. L requires identical connections across views. Both use the settings previously selected for V.

~~~shell
python current/check_fixed.py fit --out fixed-demo
python current/check_fixed.py score --out fixed-demo
python current/check_fixed.py summary
~~~

The first two commands use the bundled Image Segmentation features. Run the fit with a new output directory. The scorer checks 20 readouts against the stored scores and verifies that the J predictions match the original fixed-weight control. The last command analyzes [per-start scores](current/reference/fixed_weights.csv) from all eight datasets without retraining them. See [the interpretation and the ORL exception](current/README.md).

## Earlier experiment · ten starts

The original root-level scripts below reproduce an earlier development study. Its ten starts were selected with reference scores. Keep its settings, results and software environment separate from those used in the current tables.

**Multi-view Anchor Graph Fuzzy Clustering with View-Conditioned Common and View-Specific Graphs**

The earlier example reproduces the historical full-model Image Segmentation entry. It includes 2,310 samples, seven known clusters and two frozen views of 9 and 10 features. Every sample is observed in both views. The ten original starts use one fixed configuration. The script performs both optimization passes, saves predictions and verifies four scores per start against the manuscript records.

### Run the earlier example

The verified environment is Windows x64, Python 3.9.25, PyTorch 2.0.1 with CUDA 11.8, and an NVIDIA RTX 4090 Laptop GPU. Use the CPU thread setting below to match the tested preprocessing and clustering environment.

```powershell
python -m pip install torch==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS="1"
python reproduce.py
```

The example is self-contained once the dependencies are installed. Optional `--runs 1` runs the first start only. To repeat a run, use `--out` with a fresh directory. Each completed run writes a prediction and a receipt. A discrepancy in any metric raises an error. A complete batch writes the ten measured rows to `folds.csv` and the means and sample standard deviations to `summary.json`. The check uses an absolute tolerance of 1e-10 on the unit scale.

### Historical Image Segmentation configuration

| Setting | Value |
|---|---:|
| Clusters / requested anchors / effective anchors | 7 / 14 / 9 |
| α / β₁ / β₂ | 1 / 0 / 10 |
| λ / δ | 0.1 / 0.000001 |
| γₐ / γᵣ | 1000 / 1000 |
| Stage I / Stage II limits | 20 / 50 |
| Outer passes / membership exponent | 2 / 1 |

Features are standardized per column in each view, normalized per sample and scaled to unit mean column norm. Use these values for the exact bundled case. They are recorded development settings for this dataset.

### Historical results

| Metric | Mean ± sample SD (%) |
|---|---:|
| ACC | 67.75 ± 4.01 |
| NMI | 65.29 ± 3.48 |
| ARI | 55.13 ± 4.69 |
| Purity | 68.31 ± 3.50 |

The earlier tables reported ACC, NMI and ARI. Purity is also checked against the archived experimental record. During development the authors selected the ten starts using reference scores. The released training code takes only the features, known cluster count and the fixed settings, and reads labels after writing predictions.

### Earlier implementation and data

This Python implementation reproduces the July manuscript protocol. It restores the July objective's regularizers, including δ, and stopping criteria using the available numerical routines. It was checked against all ten Image Segmentation runs. The original July source snapshot and the later August no-L2 version are distinct implementations. This release covers the full model on the included example.

[Dataset details and attribution](DATA.md) · [Frozen settings and reference scores](data/manifest.json)
