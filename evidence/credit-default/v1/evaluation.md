# credit-default v1: evaluation report

**Decision: PASSED — ready for a risk reviewer**

This model (logreg, base features) was scored on the same frozen test set as the model in use. There is no model in use yet.


## Checks

| Check | Result | Detail |
|---|---|---|
| Minimum quality | PASS | AUC 0.7117 vs floor 0.70 |
| Beats the current model | SKIPPED | No champion yet: this would be the first model |
| No group got worse | SKIPPED | No champion to compare with |
| Fair across groups | PASS | Defaulters caught by SEX: female 50.9%, male 52.2%; gap 1.3% (max 5%) |
| Stable scores | PASS | Score PSI validation vs holdout 0.004 (max 0.10) |

## Overall

| | Candidate (v1) |
|---|---|
| ROC AUC on the test set | 0.7117 |
| Decision threshold | 0.27 |
| Score stability (PSI) | 0.004 |

## AUC by age_band

| Group | Customers | Candidate |
|---|---|---|
| 21-30 | 2142 | 0.7190 |
| 31-40 | 2225 | 0.7099 |
| 41-50 | 1263 | 0.7138 |
| 51+ | 461 | 0.6913 |

## AUC by sex

| Group | Customers | Candidate |
|---|---|---|
| female | 3636 | 0.7048 |
| male | 2455 | 0.7186 |

## AUC by education

| Group | Customers | Candidate |
|---|---|---|
| graduate school | 2120 | 0.6964 |
| high school | 1008 | 0.7113 |
| other or unknown | 103 | 0.5704 |
| university | 2860 | 0.7169 |

## Fairness: share of real defaulters caught, by SEX

| Group | Candidate |
|---|---|
| female | 50.9% |
| male | 52.2% |

## Data

- Test set: 6091 rows, SHA-256 `53adf7b98413d92c…` (frozen; every model is scored on exactly these rows)
- Training data SHA-256: `76353b29ff412654…`
- Training filter: `none` (17986 rows)
- Protected attributes (SEX, MARRIAGE, AGE) are not model inputs.
- Evaluated 2026-11-12T10:52:39Z from MLflow run `6c3158f4fde44b8db2ed9b9cc1d7426b`.
