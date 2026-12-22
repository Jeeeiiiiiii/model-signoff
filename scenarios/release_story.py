"""The release story, end to end, with real models and the real CLI.

1. First model (logistic regression): passes the absolute checks, approved, becomes @champion.
2. XGBoost on the same features: beats it everywhere. A promotion without a named
   approver is refused; with one, it becomes @champion.
3. XGBoost with five extra engineered features: better overall, worse for one small
   group of customers, by an amount the data can't confirm. The gate flags it for
   review; a promotion must name the flagged group, and the reviewer declines.

Writes docs/results/release-story.md. Starts from an empty registry.
Run: .venv/Scripts/python.exe scenarios/release_story.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
MODEL = "credit-default"
REQUEST = REPO / "promotions" / f"{MODEL}.yaml"
log: list[str] = []
checks: list[tuple[str, bool, str]] = []


def run(*args: str, expect: int = 0) -> str:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    t0 = time.time()
    p = subprocess.run([PY, "-m", "signoff", *args, "--model", MODEL], cwd=REPO, env=env,
                       capture_output=True, text=True, encoding="utf-8")
    out = "\n".join(l for l in (p.stdout + p.stderr).splitlines()
                    if l.strip() and "Warning" not in l and "warnings.warn" not in l and "INFO mlflow" not in l)
    log.append(f"$ signoff {' '.join(args)}   # exit {p.returncode}, {time.time() - t0:.1f}s\n{out}")
    if p.returncode != expect:
        raise SystemExit(f"'{' '.join(args)}' exited {p.returncode}, expected {expect}\n{out}")
    return out


def request(version: int, approved_by: str = "", reason: str = "", acknowledged: list[str] | None = None) -> None:
    REQUEST.parent.mkdir(exist_ok=True)
    REQUEST.write_text(
        f"model: {MODEL}\n"
        f"champion: {version}\n"
        f"approved_by: \"{approved_by}\"\n"
        f"reason: \"{reason}\"\n"
        + (f"acknowledged: {json.dumps(acknowledged)}\n" if acknowledged else ""), encoding="utf-8")
    log.append(f"# promotions/{MODEL}.yaml -> champion: {version}, approved_by: '{approved_by}'")


def check(name: str, ok: bool, detail: str) -> None:
    checks.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + ": " + detail)


def evaluation(version: int) -> dict:
    return json.loads((REPO / "evidence" / MODEL / f"v{version}" / "evaluation.json").read_text())


def main() -> None:
    # The local registry only; .local also holds the cluster's kubeconfig.
    (REPO / ".local" / "mlflow.db").unlink(missing_ok=True)
    for d in (REPO / ".local" / "mlartifacts", REPO / "evidence" / MODEL):
        shutil.rmtree(d, ignore_errors=True)

    # 1. first model
    run("train", "--algo", "logreg")
    run("gate", "--version", "1")
    ev1 = evaluation(1)
    check("First model passes the absolute checks", ev1["result"] == "pass",
          f"AUC {ev1['candidate']['auc']:.4f}; no champion to compare with")
    request(1, approved_by="risk reviewer (demo)", reason="First credit default model")
    run("promote", "--check")
    run("promote")
    check("First model becomes @champion", "@champion" in run("status").splitlines()[1], "v1")

    # 2. a better model
    run("train", "--algo", "xgboost")
    run("gate", "--version", "2")
    ev2 = evaluation(2)
    check("XGBoost passes the gate", ev2["result"] == "pass",
          f"AUC {ev2['candidate']['auc']:.4f} vs champion {ev2['champion']['auc']:.4f}")
    request(2, approved_by="", reason="Higher AUC in every segment")
    out = run("promote", "--check", expect=3)
    check("Promotion without a named approver is refused", "approved_by" in out, out.splitlines()[-1])
    request(2, approved_by="risk reviewer (demo)", reason="Higher AUC in every segment")
    run("promote")
    check("XGBoost becomes @champion with approval", "@champion" in run("status").splitlines()[2], "v2")

    # 3. better overall, worse for a group the data is too small to judge
    run("train", "--algo", "xgboost", "--feature-set", "extended")
    run("gate", "--version", "3", expect=4)
    ev3 = evaluation(3)
    by = {c["name"]: c for c in ev3["checks"]}
    edu_c = ev3["candidate"]["segments"]["education"]["other or unknown"]
    edu_p = ev3["champion"]["segments"]["education"]["other or unknown"]
    lo, hi = ev3["candidate"]["diff_ci"]["education"]["other or unknown"]
    check("Extended model beats the champion overall", by["Beats the current model"]["status"] == "pass",
          by["Beats the current model"]["detail"])
    check("...but one group looks worse, and the gate flags it for review", by["No group got worse"]["status"] == "review",
          f"education 'other or unknown': {edu_c:.4f} vs {edu_p:.4f}; 95% interval of the change {lo:+.3f} to {hi:+.3f} "
          "includes zero, so the data can't confirm it")
    request(3, approved_by="risk reviewer (demo)", reason="Higher overall AUC")
    out = run("promote", "--check", expect=3)
    check("Promoting it without acknowledging the flagged group is refused", "acknowledged" in out,
          out.splitlines()[-1])
    request(3, approved_by="risk reviewer (demo)", reason="Higher overall AUC",
            acknowledged=["education=other or unknown"])
    out = run("promote", "--check")
    check("With the group acknowledged by name, the request would be accepted", out.startswith("OK"), out.splitlines()[-1])
    status = run("status")
    check("The reviewer decided not to release it: champion unchanged", "@champion" in status.splitlines()[2], "still v2")

    # leave the request pointing at the real champion
    request(2, approved_by="risk reviewer (demo)", reason="Higher AUC in every segment")

    out_md = REPO / "docs" / "results" / "release-story.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    passed = sum(ok for _, ok, _ in checks)
    out_md.write_text("\n".join([
        "# Release story: results",
        "",
        f"Generated by `scenarios/release_story.py`. {passed} of {len(checks)} checks passed.",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
        *[f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in checks],
        "",
        "Reports: `evidence/credit-default/v1..v3/evaluation.md`. Evidence packs: `v1`, `v2`.",
        "",
        "## Transcript",
        "",
        "```text",
        *log,
        "```",
        "",
    ]), encoding="utf-8")
    print(f"\n{passed}/{len(checks)} checks passed -> {out_md.relative_to(REPO)}")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
