# 0001: Per-group gate with paired bootstrap intervals

**Status:** accepted
**Date decided:** see the README / git history
**Area:** evaluation

## Context
A model can improve overall and get worse for a small group (v3).

## Decision
signoff/gate.py: candidate vs. champion on a frozen holdout, per group, 95 % paired bootstrap intervals → pass/review/fail.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| MLflow validate_evaluation_results | Standard, overall thresholds vs. a baseline | No per-group logic | Overall checks only |
| Fairlearn MetricFrame | Standard per-group metrics | No decision rule | Computing the metrics (WRAP) |
| SageMaker Clarify / Vertex AI evaluation slices | Managed | Cloud account, cost | Teams on those clouds |

## Build vs. reuse
- What a real team would normally use for this job: MLflow validation plus Fairlearn, or a cloud evaluation service.
- Why this project built it instead: None of them decides pass/review/fail with intervals per group.

## Consequences
- Pros we get: Catches hidden group regressions without over-reacting to small groups.
- Cons we accept: Custom decision code.
- What changes at real scale: Thresholds agreed with risk and compliance.

## Interview line
"MLflow can compare overall metrics, and Fairlearn computes per-group metrics; my gate adds the decision rule with confidence intervals, which is what caught v3."

## Last revalidated
- 2026-11-18: WRAP (compute group metrics with Fairlearn; keep the rule). See [revalidation-2026-11-18.md](revalidation-2026-11-18.md).
