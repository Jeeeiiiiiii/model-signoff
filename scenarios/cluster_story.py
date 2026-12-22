"""The release story on Kubernetes: Argo Workflows trains and gates, Git approves, Argo CD promotes.

Needs: scripts/cluster.ps1 up, scripts/deploy.ps1, scripts/gitops.ps1.
Resets the in-cluster registry, then:
1. logreg pipeline -> pass; approval committed -> Argo CD promotes it (@champion v1)
2. xgboost pipeline -> pass; approval without a named approver -> sync fails, champion unchanged;
   with an approver -> @champion v2
3. xgboost + extended features pipeline -> not released (on Linux it fails the gate; on a Windows laptop
   the same code is only flagged for review); trained twice to show the pipeline is reproducible;
   an approval for it -> sync fails, champion unchanged
Writes docs/results/cluster-story.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KUBECONFIG = REPO / ".local" / "kubeconfig.yaml"
WORK = REPO / ".local" / "gitops" / "work"
MLFLOW = "http://127.0.0.1:15000"
MODEL = "credit-default"
REQUEST = REPO / "promotions" / f"{MODEL}.yaml"
checks: list[tuple[str, bool, str]] = []
timings: list[tuple[str, float]] = []

os.environ["MLFLOW_TRACKING_URI"] = MLFLOW
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
sys.path.insert(0, str(REPO))
from signoff import registry  # noqa: E402


def sh(*args: str, check: bool = True) -> str:
    p = subprocess.run(list(args), cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and p.returncode != 0:
        raise SystemExit(f"{' '.join(args)} failed:\n{p.stdout}\n{p.stderr}")
    return p.stdout.strip()


def kubectl(*args: str, check: bool = True) -> str:
    return sh("kubectl", "--kubeconfig", str(KUBECONFIG), *args, check=check)


def ps(script: str, *args: str) -> str:
    return sh("powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO / "scripts" / script), *args)


def check(name: str, ok: bool, detail: str) -> None:
    checks.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + ": " + detail, flush=True)


def reset_registry() -> None:
    kubectl("-n", "mlops", "delete", "workflows", "--all")
    kubectl("-n", "mlops", "delete", "deployment", "mlflow", "--wait=true")
    kubectl("-n", "mlops", "delete", "pvc", "mlflow-data", "--wait=true")
    kubectl("apply", "-f", "deploy/platform/mlflow.yaml")
    kubectl("-n", "mlops", "rollout", "status", "deployment/mlflow", "--timeout=300s")
    for _ in range(60):
        try:
            registry.connect().search_registered_models()
            return
        except Exception:
            time.sleep(2)
    raise SystemExit("MLflow didn't come back")


def pipeline(algo: str, feature_set: str) -> tuple[int, str, float]:
    manifest = {
        "apiVersion": "argoproj.io/v1alpha1", "kind": "Workflow",
        "metadata": {"generateName": f"{MODEL}-", "namespace": "mlops"},
        "spec": {"workflowTemplateRef": {"name": "train-and-gate"},
                 "arguments": {"parameters": [{"name": "algo", "value": algo},
                                              {"name": "feature-set", "value": feature_set}]}},
    }
    tmp = REPO / ".local" / "run.json"
    tmp.write_text(json.dumps(manifest))
    name = kubectl("create", "-f", str(tmp), "-o", "name")
    kubectl("-n", "mlops", "wait", "--for=condition=Completed", name, "--timeout=900s")
    wf = json.loads(kubectl("-n", "mlops", "get", name, "-o", "json"))
    st = wf["status"]
    out = {p["name"]: p.get("value") for p in (st.get("outputs") or {}).get("parameters", [])}
    started = time.mktime(time.strptime(st["startedAt"], "%Y-%m-%dT%H:%M:%SZ"))
    finished = time.mktime(time.strptime(st["finishedAt"], "%Y-%m-%dT%H:%M:%SZ"))
    if st["phase"] != "Succeeded":
        raise SystemExit(f"{name}: {st['phase']} {st.get('message')}")
    timings.append((f"pipeline {algo}/{feature_set} ({name.split('/')[-1]})", finished - started))
    return int(out["version"]), out["result"], finished - started


def request(version: int, approved_by: str, reason: str) -> None:
    REQUEST.write_text(f"model: {MODEL}\nchampion: {version}\napproved_by: \"{approved_by}\"\nreason: \"{reason}\"\n",
                       encoding="utf-8")


def publish(message: str) -> tuple[str, float]:
    """Commit the approval to the lab repo (what merging the approved PR does). Returns sha and time."""
    ps("gitops.ps1", "-Publish", "-Message", message)
    return sh("git", "-C", str(WORK), "rev-parse", "HEAD"), time.time()


def sync_result(sha: str, timeout: int = 240) -> tuple[str, str, float]:
    """Wait until Argo CD has finished an operation on this commit."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        app = json.loads(kubectl("-n", "argocd", "get", "application", "promotions", "-o", "json"))
        op = app.get("status", {}).get("operationState") or {}
        rev = (op.get("syncResult") or {}).get("revision") or op.get("operation", {}).get("sync", {}).get("revision")
        if rev == sha and op.get("phase") in ("Succeeded", "Failed", "Error"):
            return op["phase"], op.get("message", ""), time.time() - t0
        time.sleep(3)
    raise SystemExit(f"Argo CD didn't finish syncing {sha[:7]} within {timeout}s")


def _download(run_id: str) -> Path:
    dest = REPO / ".local" / "cluster-evidence" / run_id
    registry.download_files(run_id, dest)
    return dest


def champion() -> int | None:
    v = registry.by_alias(MODEL, registry.CHAMPION)
    return v.version if v else None


def job_log() -> str:
    return kubectl("-n", "mlops", "logs", "job/apply-promotions", "--tail=3", check=False)


def main() -> None:
    print("rebuilding the image and resetting the in-cluster registry", flush=True)
    ps("deploy.ps1")
    reset_registry()

    # 1 -------------------------------------------------------------------------------------
    v1, r1, s1 = pipeline("logreg", "base")
    check("Pipeline 1 (logreg) trains and passes the gate", (v1, r1) == (1, "pass"), f"v{v1} {r1} in {s1:.0f} s")
    request(1, "risk reviewer (demo)", "First credit default model")
    sha, t = publish("Approve credit-default v1")
    phase, msg, waited = sync_result(sha)
    timings.append(("approval commit -> @champion v1", time.time() - t))
    check("Argo CD promotes v1 after the approval commit", phase == "Succeeded" and champion() == 1,
          f"sync {phase} {waited:.0f} s after the commit")

    # 2 -------------------------------------------------------------------------------------
    v2, r2, s2 = pipeline("xgboost", "base")
    check("Pipeline 2 (xgboost) passes the gate", (v2, r2) == (2, "pass"), f"v{v2} {r2} in {s2:.0f} s")
    request(2, "", "Higher AUC in every segment")
    sha, _ = publish("Approve credit-default v2 (approver missing)")
    phase, msg, _ = sync_result(sha)
    log = job_log()
    check("Approval without a named approver fails the sync", phase == "Failed" and champion() == 1,
          f"sync {phase}; job: {log.splitlines()[-1] if log else msg}")
    request(2, "risk reviewer (demo)", "Higher AUC in every segment")
    sha, t = publish("Approve credit-default v2")
    phase, msg, waited = sync_result(sha)
    timings.append(("approval commit -> @champion v2", time.time() - t))
    check("With an approver, Argo CD promotes v2", phase == "Succeeded" and champion() == 2,
          f"sync {phase} {waited:.0f} s after the commit")

    # 3 -------------------------------------------------------------------------------------
    v3, r3, s3 = pipeline("xgboost", "extended")
    t3 = registry.get(MODEL, v3).tags
    ev3 = json.loads(open(_download(t3["gate.run_id"]) / "evaluation.json").read())
    group = next(c for c in ev3["checks"] if c["name"] == "No group got worse")
    check("Pipeline 3 (extended features) is not released by the gate", r3 in ("review", "fail"),
          f"v{v3} {r3} in {s3:.0f} s (the workflow itself succeeds); {group['status']}: {group['detail']}")
    v4, r4, s4 = pipeline("xgboost", "extended")
    t4 = registry.get(MODEL, v4).tags
    check("Training in the pipeline is reproducible", (t4["validation_auc"], r4) == (t3["validation_auc"], r3),
          f"same parameters again: v{v4} validation AUC {t4['validation_auc']} vs v{v3} {t3['validation_auc']}, "
          f"gate {r4} vs {r3}")
    request(3, "risk reviewer (demo)", "Higher overall AUC")
    sha, _ = publish("Approve credit-default v3")
    phase, msg, _ = sync_result(sha)
    log = job_log()
    check("An approval for v3 fails the sync, champion unchanged", phase == "Failed" and champion() == 2,
          f"sync {phase}; job: {log.splitlines()[-1] if log else msg}")

    # put Git back in line with the registry
    request(2, "risk reviewer (demo)", "Higher AUC in every segment")
    sha, _ = publish("Revert: credit-default stays on v2")
    phase, _, _ = sync_result(sha)
    check("Reverting the approval syncs cleanly", phase == "Succeeded" and champion() == 2, f"sync {phase}")

    # evidence stored in MLflow by the in-cluster promotion Job
    ev_run = registry.get(MODEL, 2).tags.get("promotion.run_id")
    dest = REPO / ".local" / "cluster-evidence"
    registry.download_files(ev_run, dest)
    ev = json.loads((dest / "evidence.json").read_text())
    check("The evidence pack is stored in MLflow", ev["approval"]["approved_by"] == "risk reviewer (demo)"
          and ev["gate"]["report_unchanged"], f"run {ev_run[:8]}, report hash verified")

    passed = sum(ok for _, ok, _ in checks)
    out = REPO / "docs" / "results" / "cluster-story.md"
    out.write_text("\n".join([
        "# Release story on Kubernetes: results", "",
        f"Generated by `scenarios/cluster_story.py` on kind. {passed} of {len(checks)} checks passed.", "",
        "| Check | Result | Detail |", "|---|---|---|",
        *[f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in checks], "",
        "## Timings", "", "| Step | Seconds |", "|---|---|",
        *[f"| {n} | {s:.0f} |" for n, s in timings], "",
        "Argo CD checks the lab Git repo every 20 s, which is most of the commit-to-promotion time.", "",
    ]), encoding="utf-8")
    print(f"\n{passed}/{len(checks)} checks passed -> {out.relative_to(REPO)}")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
