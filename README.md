# M2 Deep Learning: Normalising Flows 
**Iuliia Vitiugova** \
**MPhil in Data Intensive Science** \
**University of Cambridge** \
**Lecturer: Dr. Miles Cranmer**

---

## Overview

Implementation of a RealNVP-style normalising flow trained on the two moons dataset. The notebook covers: architecture implementation and correctness verification, training pipeline with hyperparameter tuning, flow surgery, FLOP counting, and ablation studies.

---

## Repository Structure

```
.
├── coursework.ipynb          # Main submission notebook 
├── coursework_plots.py       # All plotting functions
├── pyproject.toml            # Dependencies
├── results.json              # Correctness checks + NLL metrics + writeup
│
├──data/
│   ├── moons_train.csv       # 800 training examples
│   ├── moons_val.csv         # 100 validation examples
│   └── moons_test.csv        # 100 test examples (evaluated once, at the end)
│
├── figs/
│   ├── Figure1c.pdf          # Invertibility + log-det checks
│   ├── Figure2a.pdf          # Tiny subset training curve
│   ├── Figure2c.pdf          # Full training curves + generated samples
│   └── Figure3b.pdf          # Flow surgery 
│
├── checkpoints/
│   └── flow_full.pt          # Trained model (keys: state_dict, config, seed)
│
└── logs/
    └── training_curves.json  # Loss curves (keys: tiny_loss, full_loss, full_val_loss)
```

---

## Setup

```bash
cd m2_dl_for_dis
python -m venv venv
source venv/bin/activate
pip install .
```

**Requirements:** Python $≥$ 3.10, PyTorch $≥$ 2.0, NumPy $<$ 2.

---

## Running the Notebook

```bash
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=600 coursework.ipynb
```

Or open in Jupyter and run all cells top-to-bottom. All cells are self-contained and reproducible via `SEED = 42`.

---

## Notebook Structure

| Section | Description |
|---|---|
| **Setup** | Imports, seed, data loading |
| **1. Architecture** | `AffineCouplingLayer` + `NormalizingFlow`, correctness checks (invertibility, log-det) |
| **2. Training** | Tiny subset overfit $\to$ hyperparameter grid search $\to$ full training run |
| **3. Visualisation** | Training curves, latent space, layer-by-layer trajectory, density comparison |
| **4. Flow Surgery** | `ShearMap`, one-parameter family `f_α` |
| **5. FLOP Count** | Analytic formula derivation + `count_flops()` verification |
| **6. Ablations** | Depth (K) ablation, batch size ablation |
| **Results** | Assembles `results.json` |

---

## Model & Training

**Architecture:** RealNVP-style affine coupling layers (§3.4 lecture notes)
- K = 8 coupling layers, hidden width H = 128
- Alternating binary masks; MLP: `Linear(2→128) → ReLU → Linear(128→4)`
- Scale bounded by `tanh` for numerical stability

**Training:**
- Optimiser: Adam, lr = $3*10^{-4}$, cosine annealing decay
- Batch size: 256, steps: $8,000$, gradient clipping max_norm = $5$
- Weight decay: $1*10^{-5}$, seed: $42$

---

## Final Results

| Metric | Value |
|---|---|
| Invertibility max abs error | $5.96 * 10^{-7}$ |
| Log-det finite-diff abs error | $9.43 × 10^{-4}$|
| Tiny-subset final NLL | 0.2773 |
| Full train NLL | 0.1915 |
| Full val NLL | 0.3971 |
| Full test NLL | 0.4857 |

### Use of LLMs

LLMs were used as a supporting tool during preparation of this project. Their use was limited to:
- improving language and phrasing in the written explanations
- helping make figure presentation and formatting more consistent
- assisting with the presentation of tables
- helping draft the README file

All core implementation, experiments, mathematical derivations, and final technical decisions were checked and validated by the author.