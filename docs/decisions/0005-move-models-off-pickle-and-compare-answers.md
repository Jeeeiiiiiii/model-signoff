# 0005: Move models off pickle, and compare answers after a runtime upgrade

**Status:** accepted
**Date decided:** 2026-12-23
**Area:** model format

## Context
A pickled Python wrapper holds bytecode, so a Python upgrade can make it unreadable. We reproduced that from 3.10 to 3.12.

## Decision
Take the model out in the old environment and save it as an XGBoost model file (UBJSON) or skops. The new environment must give the same scores (within 1e-6) and the same decisions on the same rows.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| Retrain in the new environment | No old environment needed | A different model: it needs the full gate and approval again | The data is available and training is cheap |
| Keep the old runtime for old models | No migration | Old Python stays in production | A short bridge |
| MLflow "Models from Code" | Custom Python logic stored as source | MLflow recommends its built-in formats for trained weights | The wrapper has real logic of its own |
| ONNX | One format for many runtimes | Conversion can change scores | Serving outside Python |

## Build vs. reuse
- Reused: XGBoost's model file and skops. XGBoost promises later versions can read its model files; it makes no such promise for pickles.
- Built: the bundle and the comparison, because loading without an error doesn't show the answers are the same.

## Consequences
- Pros we get: the upgrade is proven on 6,091 rows, and a pickle is opened only if its hash matches.
- Cons we accept: the old environment must still be buildable, and wrapper logic beyond calling the model is refused, not converted.
- Not shown: we did not see the skops copy of the XGBoost model break. It also loaded in 3.12 with identical scores, but XGBoost warned about it.
- What changes at real scale: a job over every registered model, with rows chosen to cover rare cases.
