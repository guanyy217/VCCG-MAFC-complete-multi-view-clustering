# VCCG-MAFC · Complete Multi-View Fuzzy Clustering

## Reproduce the figures

[绘图代码、数据和中文说明](figures/README.md) · [Plotting inputs and Python scripts](figures/)

Use a separate Python environment for the plotting dependencies. From the repository root, run

~~~bash
python -m pip install -r figures/requirements.txt
python figures/reproduce.py --out plots
~~~


**Multi-view Anchor Graph Fuzzy Clustering with View-Conditioned Common and View-Specific Graphs**

The example reproduces the full-model Image Segmentation entry of the ICME 2027 manuscript. It includes 2,310 samples, seven known clusters and two frozen views of 9 and 10 features. Every sample is observed in both views. The ten original starts use one fixed configuration. The script performs both optimization passes, saves predictions and verifies four scores per start against the manuscript records.

## Run the example

The verified environment is Windows x64, Python 3.9.25, PyTorch 2.0.1 with CUDA 11.8, and an NVIDIA RTX 4090 Laptop GPU. Use the CPU thread setting below to match the tested preprocessing and clustering environment.

```powershell
python -m pip install torch==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS="1"
python reproduce.py
```

The example is self-contained once the dependencies are installed. Optional `--runs 1` runs the first start only. To repeat a run, use `--out` with a fresh directory. Each completed run writes a prediction and a receipt. A discrepancy in any metric raises an error. A complete batch writes the ten measured rows to `folds.csv` and the means and sample standard deviations to `summary.json`. The check uses an absolute tolerance of 1e-10 on the unit scale.

## Fixed Image Segmentation configuration

| Setting | Value |
|---|---:|
| Clusters / requested anchors / effective anchors | 7 / 14 / 9 |
| α / β₁ / β₂ | 1 / 0 / 10 |
| λ / δ | 0.1 / 0.000001 |
| γₐ / γᵣ | 1000 / 1000 |
| Stage I / Stage II limits | 20 / 50 |
| Outer passes / membership exponent | 2 / 1 |

Features are standardized per column in each view, normalized per sample and scaled to unit mean column norm. Use these values for the exact bundled case. They are recorded development settings for this dataset.

## Verified results

| Metric | Mean ± sample SD (%) |
|---|---:|
| ACC | 67.75 ± 4.01 |
| NMI | 65.29 ± 3.48 |
| ARI | 55.13 ± 4.69 |
| Purity | 68.31 ± 3.50 |

The manuscript tables report ACC, NMI and ARI. Purity is also checked against the archived experimental record. During development the authors selected the ten starts using reference scores. The released training code takes only the features, known cluster count and the fixed settings, and reads labels after writing predictions.

## Implementation and data

This Python implementation reproduces the July manuscript protocol. It restores the July objective's regularizers, including δ, and stopping criteria using the available numerical routines. It was checked against all ten Image Segmentation runs. The original July source snapshot and the later August no-L2 version are distinct implementations. This release covers the full model on the included example.

[Dataset details and attribution](DATA.md) · [Frozen settings and reference scores](data/manifest.json)
