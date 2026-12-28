# Model training

```bash
# Train the deployed model and build the database (about 2 minutes on 4 cores)
python -m fraudshield.cli build

# Run the same protocol on the public datasets
python -m fraudshield.cli benchmark ulb
python -m fraudshield.cli benchmark paysim

# Refresh the evaluation report from the new metrics
python -m fraudshield.cli report
```

To run two at once, give each its own share of cores, or they will slow each other down badly:

```bash
# Limit this process to two threads
FRAUDSHIELD_JOBS=2 OMP_NUM_THREADS=2 python -m fraudshield.cli build
```

## Protocol

1. **Split by time:** train, validation A, validation B, test. The first 14 days of simulated data only warm up customer history.
2. **Imbalance:** none, class weights, undersampling and SMOTE are compared on validation A. Only training rows are ever resampled.
3. **Candidates:** Logistic Regression, Random Forest, XGBoost, LightGBM, Isolation Forest (unsupervised) and an autoencoder trained on legitimate rows.
4. **Selection:** the supervised model with the best PR-AUC on validation A.
5. **Calibration:** Platt scaling on validation B.
6. **Threshold:** best F2 on validation B with a false-positive rate of at most 0.5%.
7. **Test:** scored once and reported. It drives no decision.

## Risk bands

| Band | Probability | Action |
|---|---|---|
| Low | Below the alert threshold | None |
| Medium | Threshold to 50% | Analyst queue |
| High | 50% to 90% | Step-up authentication and same-day review |
| Critical | 90% or more | Hold and investigate |

## Settings

Every setting in `src/fraudshield/config.py` can be overridden with a `FRAUDSHIELD_` variable, for example `FRAUDSHIELD_SEED`,
`FRAUDSHIELD_N_CUSTOMERS`, `FRAUDSHIELD_N_DAYS` or `FRAUDSHIELD_MAX_ALERT_FPR`. Runs with the same seed, library versions and thread
settings reproduce the same metrics.
