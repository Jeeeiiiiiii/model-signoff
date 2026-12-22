# 0003: Evidence pack per model version

**Status:** accepted
**Date decided:** see the README / git history
**Area:** governance

## Context
Auditors must see what was approved, by whom, on what data.

## Decision
evidence/<model>/vN: evaluation report, data hash, approver, model card (also logged to MLflow).

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| Google Model Card Toolkit | Was the standard | Archived | Never now |
| Hugging Face model card template | Known format | Card only, not the bundle | The model-card part |

## Build vs. reuse
- What a real team would normally use for this job: Hugging Face model cards plus registry metadata.
- Why this project built it instead: Nothing maintained produces the whole evidence bundle.

## Consequences
- Pros we get: Evidence generated automatically.
- Cons we accept: Custom generator.
- What changes at real scale: Stored immutably (object lock).

## Interview line
"No maintained tool produces this bundle, so it's generated in the pipeline; the model card follows a known template."

## Last revalidated
- 2026-11-18: JUSTIFIED BUILD. See [revalidation-2026-11-18.md](revalidation-2026-11-18.md).
