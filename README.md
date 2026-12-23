# Model Sign-off

A release process for machine learning models at a regulated company. A new model goes live only
when it beats the current one on the same frozen test set, isn't worse for any group of customers,
and a named risk reviewer approves it. Every release leaves an evidence pack an auditor can read.

## Result so far

On a real public credit dataset (30,000 card holders), [`scenarios/release_story.py`](scenarios/release_story.py)
runs the whole flow on a laptop. [10 of 10 checks pass](docs/results/release-story.md):

| Version | Model | Test-set AUC | Gate | Outcome |
|---|---|---|---|---|
| v1 | Logistic regression | 0.712 | Pass (first model) | Approved, became the model in use |
| v2 | XGBoost, same 20 inputs | 0.775 | Pass: better in every group | Refused without a named approver; approved with one |
| v3 | XGBoost + 5 engineered inputs | 0.780 | **Review** | Better overall; worse for customers with "other or unknown" education (0.708 → 0.656), but the 95 % interval of that change (−0.128 to +0.022) includes zero. A promotion must name that group as acknowledged; the reviewer declined |

The same story runs on Kubernetes, [10 of 10 checks](docs/results/cluster-story.md): Argo Workflows
trains and gates each model (70–90 s per run), the approval is a Git commit, and Argo CD applies it
(about a minute from commit to `@champion`). An approval without a named approver, and an approval for
v3, both fail the Argo CD sync and leave the model in use unchanged.

### Surviving a runtime upgrade

A model saved as a pickled Python wrapper can stop opening when Python is upgraded.
[`scenarios/runtime_upgrade.py`](scenarios/runtime_upgrade.py) does it for real: train and pickle two
models in Python 3.10, then try to use them in 3.12. [8 of 8 checks pass](docs/results/runtime-upgrade.md):

| | XGBoost | Logistic regression |
|---|---|---|
| Pickled wrapper in 3.12 | `TypeError: code() argument 13 must be str, not int` | same error |
| Moved off pickle to | XGBoost's own model file | skops |
| Largest score change over 6,091 customers | 0 | 3.3e-16 |
| Decisions that changed | 0 | 0 |

`python -m signoff.portable rescue` runs in the old environment and refuses to open a pickle whose hash
doesn't match. `verify` runs in the new one and refuses a model that loads but answers differently: a copy
that had lost 50 of its 300 trees loaded fine, changed 49 decisions, and was refused. The problem is the one
[Zalando described](https://engineering.zalando.com/posts/2026/10/upgrading-mlflow-pipelines.html) in October 2026.

### Two findings the gate surfaced

**The first "blocked" verdict was based on noise.** v3's drop for the "other or unknown" education group
(103 customers in the test set) looked large, but a paired bootstrap of the difference showed the data
can't tell whether it's real. Blocking on that would stop good models; ignoring it would let real harm
through. So the gate now has three outcomes: **fail** when the whole 95 % interval is below zero,
**review** when a group looks worse but the data can't confirm it (the approval must name the group under
`acknowledged`), and **pass**.

**The same code trains a different model on Linux.** Same data, same seed, same pinned libraries:

| | Laptop (Windows) | Pipeline (Linux pod) |
|---|---|---|
| v2 test AUC | 0.7746 | 0.7755 |
| v3 test AUC | 0.7803 | 0.7787 |
| v3 vs v2 for the small group | −0.051, interval includes zero → review | −0.083, interval −0.172 to −0.020 → **fail** |

XGBoost isn't bit-for-bit reproducible across platforms, and a borderline decision flips. Inside the
pipeline it is reproducible (the cluster story trains v3 twice and gets identical results). So only
models trained in the pipeline count; laptop runs are for development.

## How a release works

```text
train ─▶ MLflow registry (new version, no alias)
            │
            ▼
         gate: score it and the @champion on the same frozen test set
            ├─ minimum quality          AUC ≥ 0.70
            ├─ beats the current model  by ≥ 0.005 AUC
            ├─ no group got worse       no age, sex or education group down > 0.01 AUC
            │                           (95 % bootstrap interval decides: fail, or review if unconfirmed)
            ├─ fair across groups       share of real defaulters caught, by sex, within 5 points
            └─ stable scores            score PSI validation vs test ≤ 0.10
            │
 pass/review ─┴─▶ @challenger + a report a risk reviewer can read
            │
            ▼
         pull request: promotions/credit-default.yaml → champion: <version>
            │   CODEOWNERS: a risk reviewer must approve
            ▼
         merge ─▶ promote: @champion moves, evidence pack written
```

1. **Training registers a version and nothing else.** It never touches the model in use.
2. **The gate scores the new version and the current one on the same rows.** The test set is chosen
   by a hash of each customer's ID and frozen; its SHA-256 is in `data/frozen/`, and any change to
   it stops every evaluation, because comparisons with earlier models would be meaningless.
3. **A passed version becomes `@challenger`** and gets a plain-language report:
   [`evidence/credit-default/v3/evaluation.md`](evidence/credit-default/v3/evaluation.md) is the flagged one,
   with the confidence interval for every group.
4. **Going live is a one-line pull request** to `promotions/credit-default.yaml`. CODEOWNERS requires a
   risk reviewer. CI runs `promote --check` on the pull request.
5. **On merge, `promote` moves `@champion`** and writes the evidence pack: what was approved, by whom,
   why, which data (hashes), which checks, and the report's hash, so a later edit to the report shows.

Promotion is refused when the version failed the gate, when it was flagged for review and the request
doesn't name every flagged group under `acknowledged`, when it was compared with a champion that has
since been replaced, or when a high-risk model has no named approver.

## On Kubernetes

```text
kind cluster "mlops"
├── mlflow (tracking server + registry, one pod, SQLite on a volume)
├── Argo Workflows: WorkflowTemplate train-and-gate
│      train ─▶ gate      outputs: version, result (pass | fail)
└── Argo CD: application "promotions" ◀── lab Git repo (stands in for GitHub)
       promotions/*.yaml ─▶ ConfigMap ─▶ Sync-hook Job: signoff promote --model all
                                         refused → Job fails → sync fails → champion unchanged
                                         applied → @champion moves, evidence pack stored in MLflow
```

```powershell
./scripts/cluster.ps1 up        # kind cluster "mlops"
./scripts/deploy.ps1            # image, Argo Workflows v4.0.15, MLflow v3.18.0, pipeline
./scripts/gitops.ps1            # lab Git server, Argo CD v3.5.7, promotions app
.venv/Scripts/python scenarios/cluster_story.py    # about 8 minutes
./scripts/gitops.ps1 -Publish -Message "Approve credit-default v4"   # what merging a PR does
./scripts/cluster.ps1 stop
```

MLflow UI: http://127.0.0.1:15000. Argo Workflows UI: http://127.0.0.1:12746.

## What broke along the way

- **MLflow's server was OOM-killed at 768 MB, then at 1 GB.** MLflow 3.18 starts about eight background
  job workers of ~240 MB each (1.9 GB measured in `docker stats`). This registry doesn't use them, so
  `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` and `--workers=1` bring it under 768 MB.
- **The frozen test set "changed" inside the pipeline pod.** Same file, different SHA-256: pandas ends CSV
  lines with `os.linesep`, so Windows (`\r\n`) and Linux (`\n`) hashed the same rows differently. The
  guard refused to run, which is what it's for. The line ending is now pinned, with a test.
- **Every workflow pod was refused at admission.** The namespace enforces the `restricted` Pod Security
  level, and Argo's own init/wait containers don't meet it by default. The executor's security context
  is now set in the controller config instead of loosening the namespace.
- **Argo couldn't start the image.** The emissary executor looks up a container's command in the registry,
  and a locally loaded image has none, so the templates name the command explicitly.

## Run it locally

Windows, PowerShell, Python 3.12.

```powershell
./scripts/get-data.ps1                                   # 5.5 MB, checked against a known SHA-256
py -3.12 -m venv .venv; .venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python -m pytest -q                        # 38 tests
.venv/Scripts/python scenarios/release_story.py          # the full story, about 1 minute
.venv/Scripts/python scenarios/runtime_upgrade.py        # Python 3.10 to 3.12; needs uv

.venv/Scripts/python -m signoff train  --model credit-default --algo xgboost [--feature-set extended]
.venv/Scripts/python -m signoff gate   --model credit-default --version 4
.venv/Scripts/python -m signoff promote --model credit-default [--check]
.venv/Scripts/python -m signoff status --model credit-default
```

The registry is a local SQLite MLflow store in `.local/`. Set `MLFLOW_TRACKING_URI` to use a server.

## Adding a model

A model is one folder: `models/<name>/pipeline.yaml` names the data loader, feature sets, the groups to
check and the gate thresholds. The code is shared. The fraud model from `fraud-detection-mlops` is the
second one planned.

## Decisions

| Decision | Why | Not chosen |
|---|---|---|
| MLflow aliases (`@champion`, `@challenger`) | Stages are deprecated since MLflow 2.9 | Staging/Production stages |
| Promotion is a file in Git | Approval and audit trail come from pull requests and history | A custom approval UI |
| Protected attributes aren't inputs | Sex, marriage and age are used only to check the model | Letting the model use them |
| Per-group checks, not just overall AUC | v3 shows an overall gain can hide a group that got worse | Overall metric only |
| Frozen, hashed test set | Every comparison is on exactly the same rows | Re-splitting per run |
| Decision rules are a pure function | Tested without MLflow or data | Rules mixed into I/O |
| skops model format with named trusted types | MLflow 3's safer default; no pickle fallback | Pickle |

## Lab → production

| Here | In a real bank |
|---|---|
| SQLite MLflow on a laptop | MLflow server with a database and object storage, behind SSO |
| `approved_by` typed into the request | Taken from the pull request's approving review by CI |
| kind, one node, SQLite MLflow | EKS, MLflow on RDS + S3, Argo Workflows with an artifact store |
| Lab Git server, commits by a script | GitHub with branch protection and required code-owner review |
| Pipelines started by hand | Started on a schedule or by new data (Argo Events or a CronWorkflow) |
| Promotion Job as an Argo CD Sync hook | The same, plus a notification when a sync fails |
| Group checks with fixed thresholds | Thresholds agreed with risk and compliance, with confidence intervals |

## Honest limits

- **One snapshot of data** (Taiwan, 2005). The stability check compares validation and test scores;
  drift over time can't be tested with this dataset.
- **Small groups are still small.** Bootstrap intervals make the uncertainty visible, but 103 customers
  can't confirm or rule out a moderate drop; the review outcome hands that judgment to a person.
- **In CI, only the tests are proven.** The promotion jobs need a shared registry, which this repo doesn't
  have. In the cluster,
  `promotion_commit` isn't recorded; Argo CD's sync history has the commit.
- **Lab shortcuts on the cluster:** the Argo Workflows UI has no login, Argo CD's SSO and notifications
  are off, and a failed sync is only visible in Argo CD (no alert yet).
- **Moving a model off pickle is a separate command**, not a step in the release flow. It handles XGBoost
  classifiers and scikit-learn models. The skops files still depend on the scikit-learn version, which is
  why `verify` compares predictions instead of trusting the format.
- **Not built yet:** the copier project template, the fraud model as a second model, and the self-hosted
  vs SageMaker comparison.

Data: I-Cheng Yeh, *Default of Credit Card Clients*, UCI Machine Learning Repository, 2009,
[doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H), CC BY 4.0.
