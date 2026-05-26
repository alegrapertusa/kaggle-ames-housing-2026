# Ames Housing Price Prediction — Kaggle Competition

**2nd place out of 70 participants** | Machine Learning Course, Lund University | March 2026

A full end-to-end machine learning pipeline for predicting house prices on the [Ames Housing dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques), built as part of a class Kaggle competition. The objective was to minimize **Root Mean Squared Logarithmic Error (RMSLE)** on held-out test predictions.

**Authors:** Alegra Pertusa & Sergio Manrique

---

## Results

| Submission | Public RMSLE | Private RMSLE |
|---|---|---|
| Best overall (AutoGluon — first run) | 0.10958 | **0.11478** |
| Manual ensemble (best public score) | 0.10766 | ~0.116 |
| Final selected submission | ~0.111 | ~0.116 |

The competition's winning private score was achieved by the very first AutoGluon training run — attributed partly to a favourable random seed, highlighting the importance of **seed averaging** for reproducibility.

---

## Approach

### 1. Exploratory Data Analysis & Preprocessing

- **Categorical columns** (12 total): One-hot encoding with rare-level grouping into `"Other"` categories to reduce dimensionality. `Central_Air` was binarized as a 0/1 flag.
- **Numerical columns**: No missing values; `Sale_Price` log-transformed. Extreme outlier removed (one house with 88 rooms above grade).
- **Feature selection**: [Boruta algorithm](https://CRAN.R-project.org/package=Boruta) (wrapper around Random Forest) used to eliminate features behaving like random noise — 16 low-importance columns dropped.

### 2. Feature Engineering

Manually engineered features that consistently improved model performance:

- `Total_SF` — sum of above-ground living area, basement SF, and garage area
- `Total_Baths` — weighted bath count (full bath = 1, half bath = 0.5) across all levels
- `Bath_to_Bed` — bath-to-bedroom ratio
- `Avg_Room_Size` — above-ground living area divided by total rooms
- `date_sold_numeric` — sale date encoded as a continuous decimal year

### 3. Models Trained

| Model | Library | Best RMSLE |
|---|---|---|
| XGBoost (baseline, numerical only) | `xgboost` (R) | 0.121 public |
| XGBoost (preprocessed + tuned) | `xgboost` (R) | 0.116 public |
| XGBoost grid search | H2O (R) | 0.123 public |
| Neural architecture search | AutoKeras (Python) | 0.188 public |
| Stacked Ensemble (293 sub-models) | H2O AutoML (R) | 0.11646 public |
| AutoGluon best quality | AutoGluon (Python) | **0.10958 public** |
| TabNet (failed — insufficient data) | PyTorch TabNet (Python) | 0.337 public |

### 4. Manual Ensembling

Simple mean ensembling of predictions from independently trained models repeatedly outperformed any single model. Key milestones:

- XGBoost (0.116) + H2O Stacked Ensemble (0.11646) → **0.1128**
- Progressive ensembles brought the public score down to **0.10766**

---

## Repository Structure

```
.
├── Assignment4.qmd         # Full reproducible report (Quarto/R + Python)
├── README.md
└── data/                   # Place Kaggle train.csv and test.csv here
    ├── train.csv
    └── test.csv
```

> **Note:** The Ames Housing dataset is not included. Download it from [Kaggle](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data) and place the files in `data/`.

---

## How to Run

### R (main pipeline)

1. Install dependencies:
```r
install.packages(c("tidyverse", "tidymodels", "xgboost", "h2o", "Boruta", "gt"))
```
2. Open `Assignment4.qmd` in RStudio and click **Render**, or run:
```bash
quarto render Assignment4.qmd
```

### Python (AutoGluon / AutoKeras sections)

```bash
pip install autogluon autokeras pytorch-tabnet optuna
```

Python code blocks within the `.qmd` use `reticulate` or can be extracted and run independently as `.py` scripts.

---

## Key Findings

- **Area-based features dominate**: Three of the top four SHAP-important features relate to house size (living area, basement SF, total SF).
- **Ensemble methods win**: Every ensemble attempt outperformed its individual components — consistent with the bias-variance trade-off.
- **Deep learning underperformed**: TabNet and AutoKeras could not match gradient-boosted ensembles, likely due to the small dataset size (~3,400 observations after cleaning).
- **Seed sensitivity**: The best private score came from an unreproducible first AutoGluon run. Future work should use seed averaging across multiple training runs.

---

## Tech Stack

| Component | Tools |
|---|---|
| Data wrangling | R (`tidyverse`, `tidymodels`) |
| Feature selection | `Boruta` (R) |
| Gradient boosting | `xgboost` (R & Python) |
| AutoML | H2O (R), AutoGluon (Python), AutoKeras (Python) |
| Deep learning | PyTorch TabNet, AutoKeras |
| Hyperparameter search | H2O grid search, Optuna |
| Reporting | Quarto (`.qmd`) |

---

## References

- Arik, S. O., & Pfister, T. (2021). TabNet: Attentive Interpretable Tabular Learning. *AAAI Conference on Artificial Intelligence*.
- Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*.
