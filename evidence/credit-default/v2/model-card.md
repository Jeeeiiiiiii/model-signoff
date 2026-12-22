# Model card: credit-default v2

**In use since 2026-11-12T10:55:11Z**, approved by risk reviewer (demo). Reason: Higher AUC in every segment

## What it does

Probability that a card holder defaults on next month's payment.

## Owner and risk

- Owner: credit-risk-team
- Risk tier: high (every release needs a named risk reviewer)

## Inputs

- 20 features (base set): credit limit, education, repayment status, bill and payment amounts for six months.
- Not used as inputs: SEX, MARRIAGE, AGE. They are used only to check fairness and per-group quality.

## Performance on the frozen test set

- ROC AUC 0.775 with algorithm `xgboost`, decision threshold 0.23
- AUC by age_band: 21-30 0.772, 31-40 0.773, 41-50 0.778, 51+ 0.781
- AUC by sex: female 0.774, male 0.774
- AUC by education: graduate school 0.776, high school 0.790, other or unknown 0.708, university 0.759
- Share of real defaulters caught: female 61.3%, male 63.1%
- Full report: `evidence/credit-default/v2/evaluation.md`

## Limits

- Trained on the UCI credit card default data: Taiwan, April–September 2005. It says nothing about other markets or later years.
- One snapshot, so drift over time can't be tested with this data.
- A portfolio demonstration, not a model for real credit decisions.
