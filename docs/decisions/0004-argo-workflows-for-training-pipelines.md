# 0004: Argo Workflows for training pipelines

**Status:** accepted
**Date decided:** see the README / git history
**Area:** orchestration

## Context
Training and gate runs on the cluster, reproducibly.

## Decision
Argo Workflows v4.0.15 WorkflowTemplate train-and-gate.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| Kubeflow Pipelines | ML-specific UI | Heavier | Kubeflow shops |
| Flyte / Prefect / Airflow | Python-first | Another scheduler | Data-team-owned pipelines |

## Consequences
- Pros we get: Kubernetes-native, light.
- Cons we accept: Less ML-specific UI.
- What changes at real scale: Argo Events or CronWorkflow triggers.

## Interview line
"I used Argo Workflows because the platform is already Argo CD-based; Flyte is a strong option for Python-heavy teams."

## Last revalidated
- 2026-11-18: WATCH (minor bump). See [revalidation-2026-11-18.md](revalidation-2026-11-18.md).
