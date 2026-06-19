# Geometric Attractor Monitoring

Code accompanying the paper **"Geometric Attractor Monitoring: A Robust and
Frugal Framework for Multi-modal Industrial Robotic Cycles"** (ECML PKDD 2026,
Applied Data Science Track).

The framework reframes health-indicator construction as a geometric
boundary-estimation problem in a reconstructed phase space, and compares
**Discrete Support Estimation (DSE)** against classical and deep-learning
baselines on the exact same low-dimensional embedding.

## What this repository contains

- `langevin_experiment.py` — the synthetic **multi-stable Langevin** data
  generator and the full benchmark of all baselines on it. This reproduces the
  synthetic-system results of the paper and is **fully self-contained** (no
  external data required).
- `src/` — method implementations:
  - `models.py` — DSE (`SparseVoxelMethod`), GMM, deep AE/VAE, CNN-AE, LSTM-AE,
    predictive LSTM, Transformer, MLP.
  - `metrics.py` — Health-Indicator quality metrics (Monotonicity, Temporal
    Correlation, Robustness, Prognosticability, Discriminability).
  - `phase_space.py` — time-delay (Takens) embedding utilities.
  - `dataset.py` — windowing / dataset helpers.
- `supplementary/` — the published supplementary PDF and the analysis scripts
  used to produce it (`bootstrap_ci.py`, `attractor_figure.py`).

## What this repository does NOT contain

The **industrial robot dataset is proprietary** and cannot be shared. The
supplementary scripts that operate on it (`bootstrap_ci.py`,
`attractor_figure.py`) are provided **for transparency only**: their data paths
and asset identifiers are placeholders and must be set locally to run.

## Installation

```bash
pip install -r requirements.txt
```

## Reproducing the synthetic Langevin results

```bash
python langevin_experiment.py
```

This simulates the multi-stable Langevin system, embeds it in a 3-D phase space
(`m=3`, `tau=58`), runs every baseline, and reports the Health-Indicator quality
metrics. Training the deep models is compute-intensive; a GPU is recommended, and
individual baselines can be commented out in the script for a quick run.

## Citation

```bibtex
@inproceedings{bonsergentbrachet2026geometric,
  title     = {Geometric Attractor Monitoring: A Robust and Frugal Framework
               for Multi-modal Industrial Robotic Cycles},
  author    = {Bonsergent-Brachet, Martin and Read, Jesse and Abboud, Dany},
  booktitle = {ECML PKDD},
  year      = {2026}
}
```

## License

Released under the Apache License 2.0. See `LICENSE`.
