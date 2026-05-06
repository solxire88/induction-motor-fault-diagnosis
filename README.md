# Induction Motor Fault Classification

Classical-ML pipeline that classifies the health state of a three-phase induction motor from
synchronized multi-sensor recordings (3 accelerometers, 1 microphone, 1 thermocouple) sampled at
**42 kHz**. Two tasks: **binary** (Healthy vs Faulty) and **multiclass** (8 fault codes).

Dataset reference: *Comprehensive Fault Diagnosis of Three-Phase Induction Motors Using
Synchronized Multi-Sensor Data Collection* — Nature *Scientific Data*, 2025.

## Headline Results

| Task | Best model | F1-macro | Accuracy | ROC-AUC | Notes |
|---|---|---|---|---|---|
| **Binary** (Healthy vs Faulty) | LogReg / LinearSVM / HistGB / RandomForest / ExtraTrees / RBF-SVM / AdaBoost / XGBoost | **1.000** | 1.000 | 1.000 | Eight baselines tie at perfect on the held-out fold |
| **Multiclass** (8 fault codes) | **RandomForest** (baseline) | **0.7716** | 0.7844 | 0.9731 (macro-OvR) | Selected as the persisted `final_pipeline.joblib` |

### Multiclass leaderboard (top 5)

| Rank | Model | Status | F1-macro | Accuracy | Balanced acc. |
|---|---|---|---|---|---|
| 1 | **RandomForest** | baseline | 0.7716 | 0.7844 | 0.7986 |
| 2 | XGBoost | tuned | 0.7651 | 0.7700 | 0.7914 |
| 3 | XGBoost | baseline | 0.7602 | 0.7661 | 0.7877 |
| 4 | ExtraTrees | baseline | 0.7511 | 0.7696 | 0.7736 |
| 5 | HistGB | tuned | 0.7506 | 0.7622 | 0.7850 |

- **Final model**: `models/final/final_pipeline.joblib` = `Pipeline([VarianceThreshold, StandardScaler, RandomForestClassifier(n_estimators=200)])`.
- **Test fold size**: 2,574 windows from 26 disjoint recording groups.
- **Train fold size**: 10,098 windows from 102 recording groups.
- **Group leakage**: blocked via `GroupShuffleSplit` on `(source_file, experiment)` for the outer split and `GroupKFold` for tuning CV.
- **Class imbalance**: SMOTE infrastructure is wired in but only fires when class ratio > 1.5 (binary task only — multiclass is perfectly balanced).
- **Model zoo**: 12 estimators (LogReg, kNN, GaussianNB, LinearSVM, RBF-SVM, DecisionTree, RandomForest, ExtraTrees, GradientBoosting, HistGB, AdaBoost, **XGBoost**).
- See `reports/tables/09_master_results.csv` for the full baseline + tuned grid.

## Repo Layout

```
electronic-model/
├── data/{raw,interim,processed,features}/   # data lake (gitignored)
├── notebooks/01..10_*.ipynb                  # numbered, run in order
├── src/                                      # reusable pipeline modules
├── models/{baseline,tuned,final}/            # serialized estimators
├── reports/{figures,metrics,tables}/         # results artifacts (74 figures)
└── tests/                                    # pytest sanity checks (12 tests)
```

## Pipeline Overview

| # | Notebook | Outputs |
|---|---|---|
| 01 | `01_data_understanding.ipynb` | schema dump, class summary, raw-signal small-multiples |
| 02 | `02_data_cleaning.ipynb` | `motor_clean.parquet`, MAD outlier flags, dtype QA |
| 03 | `03_exploratory_data_analysis.ipynb` | 23 EDA figures: FFT/Welch/Hilbert/correlation/spectrograms |
| 04 | `04_signal_segmentation_and_windowing.ipynb` | `motor_windows.parquet` (12,672 windows × 8,400 samples, 50% overlap) |
| 05 | `05_feature_engineering.ipynb` | `motor_features.parquet` (119 features), feature dictionary |
| 06 | `06_preprocessing_and_resampling.ipynb` | `data/features/splits/`, `scaler.joblib`, `label_encoder.joblib`, SMOTE diagnostic |
| 07 | `07_baseline_models.ipynb` | 24 untuned models (12 × 2 tasks, including XGBoost), F1 bars, confusion grids, ROC/PR overlays, train-time Pareto |
| 08 | `08_hyperparameter_tuning.ipynb` | 10 tuned models, before/after F1, validation + learning curves |
| 09 | `09_model_comparison_and_evaluation.ipynb` | master results, McNemar tests, calibration, permutation importance, **`final_pipeline.joblib`** |
| 10 | `10_final_report_and_conclusions.ipynb` | narrative read-out (no retraining) |

## Setup

```bash
pip install -r requirements.txt
```

Place `motor_dataset.parquet` (553 MB) under `data/raw/`.

## How to Run

```bash
# 1. Execute notebooks 01 → 10 in order
for nb in notebooks/0*.ipynb notebooks/10*.ipynb; do
    jupyter nbconvert --to notebook --execute "$nb" --inplace
done

# 2. Run sanity tests
pytest tests/

# 3. Verify the final pipeline loads
python -c "import joblib; m = joblib.load('models/final/final_pipeline.joblib'); print(m)"
```

## Reproducibility

- All randomness routed through `src.config.RANDOM_STATE = 42`.
- Sampling rate (42 kHz) and line frequency (50 Hz) verified from the data and stored in `src/config.py`.
- Feature definitions canonicalized in `reports/tables/05_feature_dictionary.csv`.

## Tests

12 pytest sanity tests cover:
- Time-domain feature analytics (RMS, dominant frequency, spectral centroid) on a synthesized 1 kHz sine.
- Closed-form window-count formula and group-leakage invariants for `make_window_index`.

```bash
$ pytest tests/ -q
............                                                             [100%]
12 passed in 1.06s
```

## License & Acknowledgments

Built on the public motor-fault dataset cited above. Classical-ML methodology only;
no deep-learning components.
