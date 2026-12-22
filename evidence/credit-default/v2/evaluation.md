# credit-default v2: evaluation report

**Decision: PASSED — ready for a risk reviewer**

This model (xgboost, base features) was scored on the same frozen test set as the model in use (v1, logreg, base features).


## Checks

| Check | Result | Detail |
|---|---|---|
| Minimum quality | PASS | AUC 0.7746 vs floor 0.70 |
| Beats the current model | PASS | AUC 0.7746 vs champion v1 0.7117 (needs at least 0.7167) |
| No group got worse | PASS | Every segment within 0.01 AUC of the champion or better |
| Fair across groups | PASS | Defaulters caught by SEX: female 61.3%, male 63.1%; gap 1.7% (max 5%) |
| Stable scores | PASS | Score PSI validation vs holdout 0.003 (max 0.10) |

## Overall

| | Candidate (v2) | Champion (v1) |
|---|---|---|
| ROC AUC on the test set | 0.7746 | 0.7117 |
| Decision threshold | 0.23 | 0.27 |
| Score stability (PSI) | 0.003 | 0.004 |

## AUC by age_band

| Group | Customers | Candidate | Champion | Change | 95% interval of the change |
|---|---|---|---|---|---|
| 21-30 | 2142 | 0.7723 | 0.7190 | +0.0533 | +0.032 to +0.075 |
| 31-40 | 2225 | 0.7727 | 0.7099 | +0.0628 | +0.041 to +0.088 |
| 41-50 | 1263 | 0.7785 | 0.7138 | +0.0647 | +0.035 to +0.094 |
| 51+ | 461 | 0.7811 | 0.6913 | +0.0898 | +0.043 to +0.143 |

## AUC by sex

| Group | Customers | Candidate | Champion | Change | 95% interval of the change |
|---|---|---|---|---|---|
| female | 3636 | 0.7744 | 0.7048 | +0.0695 | +0.050 to +0.087 |
| male | 2455 | 0.7738 | 0.7186 | +0.0551 | +0.036 to +0.074 |

## AUC by education

| Group | Customers | Candidate | Champion | Change | 95% interval of the change |
|---|---|---|---|---|---|
| graduate school | 2120 | 0.7763 | 0.6964 | +0.0799 | +0.053 to +0.109 |
| high school | 1008 | 0.7897 | 0.7113 | +0.0784 | +0.048 to +0.110 |
| other or unknown | 103 | 0.7079 | 0.5704 | +0.1375 | -0.047 to +0.327 |
| university | 2860 | 0.7595 | 0.7169 | +0.0425 | +0.026 to +0.060 |

## Fairness: share of real defaulters caught, by SEX

| Group | Candidate | Champion |
|---|---|---|
| female | 61.3% | 50.9% |
| male | 63.1% | 52.2% |

## Data

- Test set: 6091 rows, SHA-256 `53adf7b98413d92c…` (frozen; every model is scored on exactly these rows)
- Training data SHA-256: `76353b29ff412654…`
- Training filter: `none` (17986 rows)
- Protected attributes (SEX, MARRIAGE, AGE) are not model inputs.
- Evaluated 2026-11-12T10:54:38Z from MLflow run `7784d87f9d4b4bfbbb645232e7e4c9e6`.
