# Decision revalidation: model-signoff (2026-11-18)

**Depth:** standard (practitioner research limited; see Gaps)
**Scope:** whole project
**Constraints assumed:** laptop, shared kind cluster `mlops`, SQLite MLflow locally, no cloud account.

## Summary
| Verdict | Count |
|---|---|
| KEEP | 7 |
| WATCH | 1 |
| CHANGE | 0 |
| Build vs. reuse | 1 WRAP, 2 JUSTIFIED BUILD |

**Proposed actions (need approval):**
1. **WRAP the per-group metrics with Fairlearn** (`MetricFrame`, v0.15.0). Keep your own decision rule (paired bootstrap interval → pass / review / fail); let the standard library compute the metrics per group. That's what a reviewer expects to see, and it shrinks custom code.
2. **Say in the README what a real team would use** for each custom piece:
   - MLflow's `validate_evaluation_results` for overall thresholds (it compares a candidate with a baseline but has no per-group logic)
   - the SageMaker or Vertex AI model registries' approval status for managed promotion
   - Hugging Face model card templates for model cards
3. Bump **Argo Workflows** v4.0.15 → v4.1.x at the next cluster rebuild.

## Build vs. reuse
| Custom component | Job | Existing tools | Coverage | Verdict | Reason |
|---|---|---|---|---|---|
| Gate (`signoff/gate.py`, `metrics.py`): candidate vs. champion on a frozen holdout, per group, with paired bootstrap 95 % intervals → pass/review/fail | Decide whether a new model may be promoted | **MLflow `validate_evaluation_results`** (thresholds on overall metrics, candidate vs. baseline; moved there in MLflow 2.18); **Fairlearn `MetricFrame`** (metrics per group); Evidently / Deepchecks test suites; managed: SageMaker Clarify, Vertex AI model evaluation with slices | partial: metrics yes, the uncertainty-aware decision rule no | **WRAP** | Use Fairlearn for per-group metrics and keep the interval-based rule, which is the project's point (v3's overall gain hid a group that got worse). |
| Promotion as a Git file + CODEOWNERS + Argo CD Sync hook → MLflow alias | Human approval with an audit trail | MLflow aliases (used); **MLflow Model Registry webhooks** (open source since MLflow 3.3.0, Aug 2025: notify other systems on registry events); SageMaker Model Registry approval status; Vertex AI Model Registry aliases | partial | **JUSTIFIED BUILD** (thin) | Pull requests already give approval and history; the custom part is a small promote Job. Webhooks are push notifications *after* a registry change, not an approval step, so they'd complement this (e.g. trigger the deploy) rather than replace it. |
| Evidence pack per version (evaluation report, data hash, approver, model card) | Audit evidence | Google Model Card Toolkit (**archived**); Hugging Face model card templates; MLflow run artifacts (also logged) | partial | **JUSTIFIED BUILD** | No maintained tool generates this bundle. Consider the Hugging Face card layout for the model-card part. |

**Whole project:** managed registries (SageMaker, Vertex AI, Azure ML) offer registration, approval status and evaluation. This project shows the decision policy and evidence that sit on top of any registry, and runs self-hosted.

## Decisions

### MLflow 3.18 with aliases, not stages — **KEEP**
- **Latest:** 3.18.0 (2026-11-04). Stages deprecated since 2.9; aliases are the documented path.

### Argo Workflows for training pipelines — **WATCH**
- **In use:** v4.0.15 · **Latest:** v4.1.6 (2026-10-22).
- **Alternatives:** Kubeflow Pipelines, Flyte, Airflow, Metaflow, ZenML. A 2026 r/mlops thread notes Airflow feels clunky for ML and teams moving to Flyte or Prefect, with Argo CD common for deployment.
- **Why WATCH:** only the minor version bump (action 3).

### Argo CD applies promotions (Sync hook Job) — **KEEP**
- Argo CD v3.5.7 pinned; v3.6.1 current.

### Frozen, hashed holdout — **KEEP**
- Standard practice for fair comparisons; you also fixed the CSV line-ending issue that broke hashes across Windows and Linux.

### Per-group checks with paired bootstrap intervals — **KEEP**
- Same metrics as Fairlearn would give (see WRAP); the interval-based review tier is a sound way to avoid over-reacting to small groups.

### Protected attributes not used as inputs — **KEEP**
- Used only for checking: a common, defensible stance. Note in interviews that this doesn't guarantee fairness (proxies can remain).

### skops format with named trusted types — **KEEP**
- MLflow 3's safer default over pickle.

### Dataset: UCI "Default of credit card clients" (CC BY 4.0) — **KEEP**
- Openly licensed and downloadable in CI. Reviewers may see it as a well-known teaching dataset (2005 data). Fine for a release-process project, because the process is the subject.

**Sources:** [MLflow validation API source](https://mlflow.org/docs/latest/api_reference/_modules/mlflow/models/evaluation/validation.html), [MLflow evaluation docs](https://mlflow.org/docs/latest/ml/evaluation/), [r/mlops: production ML infrastructure in 2026](https://www.reddit.com/r/mlops/comments/1r1hcgr/whats_your_production_ml_infrastructure_in_2026/), GitHub: fairlearn v0.15.0, argo-workflows v4.1.6, mlflow v3.18.0, tensorflow/model-card-toolkit (archived); checked 2026-11-17/18.

## Gaps
- ~~MLflow registry webhooks~~: confirmed 2026-11-18 in the [MLflow 3.3.0 release notes](https://github.com/mlflow/mlflow/releases/tag/v3.3.0) ([docs](https://mlflow.org/docs/latest/ml/webhooks/)).
- No Reddit/HN research specifically on fairness gates or bootstrap intervals for model promotion.
