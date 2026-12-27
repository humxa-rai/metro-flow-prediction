# Metro Passenger Flow Prediction

A reproducible data science pilot for forecasting the next **15 minutes of passenger inflow** at one station in the Hangzhou Metro (HZMetro) benchmark. It compares a trained Random Forest model against a simple last-observed-count baseline, both with complete input data and with simulated missing measurements.

This project uses real historical ridership for its benchmark evaluation. It is a research-training prototype, **not** a live metro service, a published paper, or a novel model.

## Run locally (free)

Requires Python 3.10+ and an internet connection for the initial benchmark download. No account, API key, GPU, or paid service is needed.

```bash
git clone https://github.com/humxa-rai/metro-flow-prediction.git
cd metro-flow-prediction
python -m venv .venv
```

Activate the environment in Windows PowerShell with `.venv\Scripts\Activate.ps1`, or on macOS/Linux with `source .venv/bin/activate`. Then:

```bash
python -m pip install -r requirements.txt
python metro.py
python -m unittest -v test_metro.py
```

The program automatically downloads the data archive into `.cache/` and checks its SHA-256 checksum. It does **not** silently substitute synthetic observations if the download fails. It saves a metrics CSV and a prediction chart in `results/`.

### Try a forecast

Train the model and additionally predict the count for the interval ending at 08:00, from four consecutive counts (oldest first):

```bash
python metro.py --predict 40 50 60 70 --at 2019-01-21T08:00
```

You may enter `nan` for a missing input. For example, with a missing second observation:

```bash
python metro.py --predict 40 nan 60 70 --at 2019-01-21T08:00
```

These particular input counts are illustrative examples, not actual observations at that timestamp. The trained model is fitted to the historical benchmark, not live sensor feeds.

### Offline test mode

```bash
python metro.py --demo --no-plot
```

This runs the same pipeline on deterministic artificial counts and is explicitly labelled **synthetic**. It is designed for checking code behavior without downloading the dataset. Its metrics are not evidence of real-world performance.

## How the model works

| Component | Implementation |
|---|---|
| Target | Passenger inflow in the next 15-minute interval |
| Predictors | Four past inflow counts, quarter-hour slot, weekday |
| Default station | Index 0 (station name not established) |
| Train / validation / test | Chronological original benchmark splits: 1,188 / 132 / 330 forecast windows |
| Baseline | Latest available past count, or a median by time slot computed from training data only |
| Machine learning | Random Forest with 100 trees and median imputation, both fitted only on training data |
| Missing-data stress test | Mask 0%, 10%, 20%, 40% of distinct test-input timestamps. Every overlapping copy of a masked observation is hidden consistently. Actual target values are never changed. |
| Metric | Mean Absolute Error (MAE), measured in passengers, lower is better |

The validation set is reserved for future tuning rather than being used in this initial pilot. Nonzero missingness rates are averaged across ten fixed random seeds; the plotted 40% scenario is one of those seeds.

## Verified run on original HZMetro

The source archive's checksum matched the pinned digest, the model trained successfully, all five offline regression tests passed, and the real-data results reproduced the earlier pilot in this environment:

| Simulated loss of test-input timestamps | Actual fraction of input cells masked (mean %) | Persistence MAE | Random Forest MAE |
|---:|---:|---:|---:|
| 0% | 0.00 | 33.44 | 21.71 |
| 10% | 9.73 | 34.23 | 25.15 |
| 20% | 20.03 | 35.96 | 29.17 |
| 40% | 40.09 | 38.33 | 37.10 |

**Interpretation:** With full observations, the model's prediction deviated from the actual count by about 21.71 passengers on average. Error rose as observations were removed. At 40% loss the model and baseline are close. MAE is **not a percentage accuracy**.

The observations are real, but the missingness is artificial; these numbers do not establish robustness to actual sensor failures or generalization to other stations or cities. Future work could evaluate contiguous and peak-time outages, train missingness-aware models and calibrate prediction intervals on held-out validation data. Library versions may affect exact numerical reproducibility.

## Data source and attribution

- [PVCGN benchmark repository](https://github.com/HCPLab-SYSU/PVCGN) and [dataset schema](https://github.com/HCPLab-SYSU/PVCGN/tree/master/data).
- Liu, L., Chen, J., Wu, H., Zhen, J., Li, G., and Lin, L. (2020). *Physical-Virtual Collaboration Modeling for Intra-and Inter-Station Metro Ridership Prediction*. IEEE Transactions on Intelligent Transportation Systems. [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/9269513).
- Archive SHA-256: `c8ef0116ef08c76a5d327f6284ce65960f2bc5deb3c2a927f79675e0c70f131d`.

This repository contains the new baseline implementation and test code, not the third-party datasets, pickle files or researchers' original model. The benchmark is fetched from its published source and used only for the experiment; users should review its applicable terms. The archive uses pickle format, which is unsafe for arbitrary untrusted content; the program verifies the exact known archive and employs a restricted unpickler for the required NumPy objects.

Portfolio: [humxa-rai](https://github.com/humxa-rai)
