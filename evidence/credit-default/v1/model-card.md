# Model card: credit-default v1

**In use since 2026-11-12T10:52:56Z**, approved by risk reviewer (demo). Reason: First credit default model

## What it does

Probability that a card holder defaults on next month's payment.

## Owner and risk

- Owner: credit-risk-team
- Risk tier: high (every release needs a named risk reviewer)

## Inputs

- 20 features (base set): credit limit, education, repayment status, bill and payment amounts for six months.
- Not used as inputs: SEX, MARRIAGE, AGE. They are used only to check fairness and per-group quality.

## Performance on the frozen test set

- ROC AUC 0.712 with algorithm `logreg`, decision threshold 0.27
- AUC by age_band: 21-30 0.719, 31-40 0.710, 41-50 0.714, 51+ 0.691
- AUC by sex: female 0.705, male 0.719
- AUC by education: graduate school 0.696, high school 0.711, other or unknown 0.570, university 0.717
- Share of real defaulters caught: female 50.9%, male 52.2%
- Full report: `evidence/credit-default/v1/evaluation.md`

## Limits

- Trained on the UCI credit card default data: Taiwan, April–September 2005. It says nothing about other markets or later years.
- One snapshot, so drift over time can't be tested with this data.
- A portfolio demonstration, not a model for real credit decisions.
