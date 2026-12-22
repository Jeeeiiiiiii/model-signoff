# 0002: Promotion as a reviewed file in Git

**Status:** accepted
**Date decided:** see the README / git history
**Area:** delivery

## Context
A risk reviewer must approve, and approvals must be auditable.

## Decision
promotions/<model>.yaml + CODEOWNERS; Argo CD Sync-hook Job moves the MLflow alias.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| SageMaker / Vertex AI registry approval status | Managed, built-in UI | Cloud account | Teams on those clouds |
| A custom approval UI | Friendly | Another app | Non-technical approvers |

## Build vs. reuse
- What a real team would normally use for this job: A managed registry's approval status.
- Why this project built it instead: Self-hosted, and Git already provides approval and audit.

## Consequences
- Pros we get: Approval and audit from pull requests.
- Cons we accept: Approvers need Git.
- What changes at real scale: Approver identity from the PR's review, not a typed field.

## Interview line
"Promotion is a pull request, so approval and history come from Git; on AWS I'd use the registry's approval status instead."

## Last revalidated
- 2026-11-18: JUSTIFIED BUILD (thin). See [revalidation-2026-11-18.md](revalidation-2026-11-18.md).
