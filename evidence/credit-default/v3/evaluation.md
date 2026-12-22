# credit-default v3: evaluation report

**Decision: NEEDS REVIEW — can be released only if the approval acknowledges the flagged groups**

This model (xgboost, extended features) was scored on the same frozen test set as the model in use (v2, xgboost, base features).
Flagged for review: education=other or unknown. The data can't confirm whether this group is really worse; a reviewer has to decide, and the approval must list it under `acknowledged`.

## Checks

| Check | Result | Detail |
|---|---|---|
| Minimum quality | PASS | AUC 0.7803 vs floor 0.70 |
| Beats the current model | PASS | AUC 0.7803 vs champion v2 0.7746 (needs at least 0.7796) |
| No group got worse | REVIEW | Worse, but the data can't confirm it: education=other or unknown (103 customers): 0.6564 vs 0.7079 (-0.0515, 95% interval -0.128 to +0.022) |
| Fair across groups | PASS | Defaulters caught by SEX: female 58.0%, male 60.8%; gap 2.8% (max 5%) |
| Stable scores | PASS | Score PSI validation vs holdout 0.003 (max 0.10) |

## Overall

| | Candidate (v3) | Champion (v2) |
|---|---|---|
| ROC AUC on the test set | 0.7803 | 0.7746 |
| Decision threshold | 0.26 | 0.23 |
| Score stability (PSI) | 0.003 | 0.003 |

## AUC by age_band

| Group | Customers | Candidate | Champion | Change | 95% interval of the change |
|---|---|---|---|---|---|
| 21-30 | 2142 | 0.7792 | 0.7723 | +0.0069 | -0.000 to +0.014 |
| 31-40 | 2225 | 0.7799 | 0.7727 | +0.0072 | +0.000 to +0.015 |
| 41-50 | 1263 | 0.7830 | 0.7785 | +0.0045 | -0.004 to +0.013 |
| 51+ | 461 | 0.7775 | 0.7811 | -0.0037 | -0.017 to +0.009 |

## AUC by sex

| Group | Customers | Candidate | Champion | Change | 95% interval of the change |
|---|---|---|---|---|---|
| female | 3636 | 0.7833 | 0.7744 | +0.0089 | +0.004 to +0.014 |
| male | 2455 | 0.7752 | 0.7738 | +0.0014 | -0.005 to +0.007 |

## AUC by education

| Group | Customers | Candidate | Champion | Change | 95% interval of the change |
|---|---|---|---|---|---|
| graduate school | 2120 | 0.7803 | 0.7763 | +0.0040 | -0.003 to +0.011 |
| high school | 1008 | 0.7982 | 0.7897 | +0.0085 | -0.000 to +0.019 |
| other or unknown | 103 | 0.6564 | 0.7079 | -0.0515 | -0.128 to +0.022 |
| university | 2860 | 0.7669 | 0.7595 | +0.0074 | +0.001 to +0.014 |

## Fairness: share of real defaulters caught, by SEX

| Group | Candidate | Champion |
|---|---|---|
| female | 58.0% | 61.3% |
| male | 60.8% | 63.1% |

## Data

- Test set: 6091 rows, SHA-256 `53adf7b98413d92c…` (frozen; every model is scored on exactly these rows)
- Training data SHA-256: `76353b29ff412654…`
- Training filter: `none` (17986 rows)
- Protected attributes (SEX, MARRIAGE, AGE) are not model inputs.
- Evaluated 2026-11-12T10:57:36Z from MLflow run `23eca442e4aa49bc8ba1f27522fee9a6`.
