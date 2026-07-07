# Flipkart Grid 6.0 — Traffic Demand Prediction

> **Competition**: Flipkart Grid 6.0 · Track: Traffic Demand Forecasting  
> **Validation R² Score**: `0.7303` (≈ 73.03 / 100 on the platform)

---

## 📌 Problem Statement

Predict per-location, per-time-slot traffic demand values (continuous, clamped to `[0, 1]`) for a grid of geohash cells across multiple days. The evaluation metric is **R² × 100**.

---

## 🗂️ Repository Structure

```
Flipkart_Gridlock/
├── traffic_demand_cli.py          # CLI runner — train + predict in one command
├── traffic_demand_baseline_support.py  # Shared utilities (timestamp parser)
├── features.py                    # Feature engineering module
├── model_config.py                # Hyperparameter config dataclass
├── evaluate.py                    # Evaluation & metrics utilities
├── artifacts/
│   ├── best_params.json           # Best hyperparameters from tuning
│   └── metrics.json               # Validation metrics
├── upload_package/
│   ├── traffic_demand_cli.py      # Submission-ready CLI copy
│   ├── traffic_demand_baseline.ipynb
│   ├── requirements.txt
│   └── approach.txt               # Full approach description
├── tests/
│   └── test_features.py           # Unit tests
└── dataset/                       # (gitignored — place raw CSVs here)
    ├── train.csv
    ├── test.csv
    └── sample_submission.csv
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r upload_package/requirements.txt
```

Or with a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r upload_package/requirements.txt
```

### 2. Place data files

Download the competition CSVs and place them under `dataset/`:

```
dataset/train.csv
dataset/test.csv
dataset/sample_submission.csv
```

### 3. Run predictions

```bash
python traffic_demand_cli.py --out submission.csv
```

Optional flags:
```
--train PATH        Path to train.csv       (default: dataset/train.csv)
--test  PATH        Path to test.csv        (default: dataset/test.csv)
--sample PATH       Path to sample_submission.csv
--out   PATH        Output CSV path         (default: submission.csv)
--holdout-day INT   Day used for validation (default: 49)
--seed  INT         Random seed             (default: 42)
--learning-rate F   Learning rate           (default: 0.08)
--max-depth INT     Max tree depth          (default: 10)
--max-iter  INT     Number of boosting rounds (default: 600)
--max-leaf-nodes INT                        (default: 128)
--min-samples-leaf INT                      (default: 20)
--l2-reg   FLOAT    L2 regularization       (default: 0.0)
```

---

## 🧠 Approach

### Feature Engineering

| Feature | Description |
|---|---|
| `hour`, `minute` | Parsed from `timestamp` column (`H:M` format) |
| `time_of_day` | `hour * 60 + minute` (linear) |
| `sin_time_of_day`, `cos_time_of_day` | Cyclic encoding of time (captures daily periodicity) |
| `geohash_2/3/4` | Prefix-level geohash clusters (coarse → fine spatial hierarchy) |
| `geo_lat`, `geo_lon` | Decoded geohash center coordinates via `pygeohash` |
| `day_of_week` | Modular day-of-week proxy (`day % 7`) |
| `is_peak_hour` | Binary flag: 1 if hour in {7,8,9,17,18,19} |

### Preprocessing Pipeline

```
ColumnTransformer
  ├── numeric  → SimpleImputer(median)
  └── categorical → SimpleImputer("__MISSING__") → OrdinalEncoder(unknown=-1)
       │
       └── HistGradientBoostingRegressor
```

### Model

**`HistGradientBoostingRegressor`** (scikit-learn) — chosen for:
- Native support for missing values
- Fast training on large datasets
- Strong out-of-the-box performance with minimal tuning

Best hyperparameters (from notebook tuning loop):

| Param | Value |
|---|---|
| `learning_rate` | 0.08 |
| `max_iter` | 600 |
| `max_leaf_nodes` | 128 |
| `min_samples_leaf` | 20 |

### Validation

- **Holdout scheme**: Train on `day != 49`, validate on `day == 49`
- **Metric**: R² → Platform score ≈ `max(0, 100 × R²)`
- **Local R²**: `0.7303` → ~73.03 / 100

---

## 📊 Results

| Split | R² | Platform Score |
|---|---|---|
| Holdout (day=49) | 0.7303 | ~73.03 |

---

## 🧪 Tests

```bash
pytest tests/ -v
```

---

## 📋 Requirements

See [`upload_package/requirements.txt`](upload_package/requirements.txt).

Key dependencies:
- `scikit-learn >= 1.4`
- `pandas`
- `numpy`
- `pygeohash`
- `pytest` (dev)
