"""Promotion: make the version named in promotions/<model>.yaml the @champion.

The file is the approval. Changing it is a pull request, and CODEOWNERS makes a
risk reviewer's approval mandatory for it. CI runs `promote --check` on the
pull request; after merge, `promote` applies it and writes the evidence pack.

It refuses when:
- the version didn't pass the gate,
- the gate compared it with a champion that has since been replaced (stale),
- a high-risk model has no named approver.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import yaml

from . import registry
from .config import REPO, ModelConfig
from .gate import EVIDENCE

PROMOTIONS = Path(os.environ.get("PROMOTIONS_DIR") or REPO / "promotions")


class PromotionRefused(Exception):
    pass


def read_request(cfg: ModelConfig, promotions_dir: Path = PROMOTIONS) -> dict:
    path = promotions_dir / f"{cfg.name}.yaml"
    if not path.exists():
        raise PromotionRefused(f"{path.relative_to(REPO)} doesn't exist")
    req = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if req.get("model") != cfg.name:
        raise PromotionRefused(f"{path.name}: model must be '{cfg.name}'")
    if not isinstance(req.get("champion"), int):
        raise PromotionRefused(f"{path.name}: champion must be a version number")
    return req


def validate(cfg: ModelConfig, req: dict) -> registry.Version:
    """Every rule a promotion must meet. Raises PromotionRefused with the reason."""
    version = req["champion"]
    try:
        v = registry.get(cfg.name, version)
    except Exception:
        raise PromotionRefused(f"v{version} doesn't exist in the registry")

    current = registry.by_alias(cfg.name, registry.CHAMPION)
    if current and current.version == version:
        return v   # already applied; nothing to check

    result = v.tags.get("gate.result")
    if result not in ("pass", "review"):
        raise PromotionRefused(f"v{version} has gate result '{result or 'not evaluated'}'; only a passed version can be promoted")
    if result == "review":
        flagged = [f for f in v.tags.get("gate.flags", "").split(";") if f]
        acknowledged = set(req.get("acknowledged") or [])
        missing = [f for f in flagged if f not in acknowledged]
        if missing:
            raise PromotionRefused(f"v{version} was flagged for review ({', '.join(flagged)}); the request must list "
                                   f"them under `acknowledged`: missing {', '.join(missing)}")

    compared = v.tags.get("gate.champion_version", "none")
    now = str(current.version) if current else "none"
    if compared != now:
        raise PromotionRefused(
            f"v{version} was compared with champion {compared}, but the champion is now {now}; re-run the gate")

    if cfg.risk_tier == "high" and not str(req.get("approved_by", "")).strip():
        raise PromotionRefused("high-risk model: approved_by must name the risk reviewer")
    if not str(req.get("reason", "")).strip():
        raise PromotionRefused("reason is required")
    return v


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def apply(cfg: ModelConfig, req: dict) -> Path:
    v = validate(cfg, req)
    previous = registry.by_alias(cfg.name, registry.CHAMPION)
    out = EVIDENCE / cfg.name / f"v{v.version}"
    if previous and previous.version == v.version and (out / "evidence.json").exists():
        print(f"{cfg.name} v{v.version} is already the champion; evidence exists")
        return out / "evidence.json"

    registry.set_alias(cfg.name, registry.CHAMPION, v.version)
    challenger = registry.by_alias(cfg.name, registry.CHALLENGER)
    if challenger and challenger.version == v.version:
        registry.clear_alias(cfg.name, registry.CHALLENGER)
    when = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    registry.tag(cfg.name, v.version, {"promoted_at": when, "approved_by": req.get("approved_by", ""),
                                       "review.acknowledged": ";".join(req.get("acknowledged") or [])})

    out.mkdir(parents=True, exist_ok=True)
    report = out / "evaluation.md"
    if not report.exists() and v.tags.get("gate.run_id"):
        registry.download_files(v.tags["gate.run_id"], out)   # running somewhere without the local files
    evaluation = json.loads((out / "evaluation.json").read_text()) if (out / "evaluation.json").exists() else None
    commit = os.environ.get("PROMOTION_COMMIT") or _git("log", "-1", "--format=%H|%an|%cI", "--", f"promotions/{cfg.name}.yaml")
    evidence = {
        "model": cfg.name,
        "version": v.version,
        "owner": cfg.owner,
        "risk_tier": cfg.risk_tier,
        "promoted_at": when,
        "previous_champion": previous.version if previous else None,
        "approval": {
            "approved_by": req.get("approved_by"),
            "reason": req.get("reason"),
            "acknowledged": req.get("acknowledged") or [],
            "ticket": req.get("ticket"),
            # In CI this is the merge commit of the approved pull request.
            "promotion_commit": commit or "not recorded (no Git history where this ran)",
        },
        "model_version": {
            "run_id": v.run_id,
            "algo": v.tags.get("algo"),
            "feature_set": v.tags.get("feature_set"),
            "features": v.tags.get("features", "").split(","),
            "decision_threshold": v.tags.get("decision_threshold"),
            "train_filter": v.tags.get("train_filter"),
            "train_data_sha256": v.tags.get("data.train_sha256"),
            "holdout_sha256": v.tags.get("data.holdout_sha256"),
        },
        "gate": {
            "result": v.tags.get("gate.result"),
            "evaluated_at": v.tags.get("gate.evaluated_at"),
            "compared_with": v.tags.get("gate.champion_version"),
            "report": str(report.relative_to(REPO)).replace("\\", "/"),
            "report_sha256": v.tags.get("gate.report_sha256"),
            "report_unchanged": report.exists()
            and hashlib.sha256(report.read_bytes()).hexdigest() == v.tags.get("gate.report_sha256"),
            "checks": evaluation["checks"] if evaluation else None,
        },
        "environment": {
            "code_commit": _git("rev-parse", "HEAD") or "uncommitted",
            "python": platform.python_version(),
            **{p: metadata.version(p) for p in ("mlflow", "scikit-learn", "xgboost", "pandas")},
            "tracking_uri": registry.tracking_uri().split("///")[0] + "///…",
        },
    }
    (out / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    (out / "model-card.md").write_text(model_card(cfg, v, evidence, evaluation), encoding="utf-8")
    run_id = registry.log_files(f"{cfg.name}/promotions", f"v{v.version}",
                                [out / "evidence.json", out / "model-card.md", report],
                                {"model": cfg.name, "version": str(v.version), "approved_by": str(req.get("approved_by"))})
    registry.tag(cfg.name, v.version, {"promotion.run_id": run_id})
    print(f"{cfg.name}: @champion -> v{v.version} (was {previous.version if previous else 'none'}); "
          f"evidence: {out.relative_to(REPO)}")
    return out / "evidence.json"


def model_card(cfg: ModelConfig, v: registry.Version, ev: dict, evaluation: dict | None) -> str:
    cand = (evaluation or {}).get("candidate") or {}
    seg_lines = []
    for seg, groups in (cand.get("segments") or {}).items():
        seg_lines.append(f"- AUC by {seg}: " + ", ".join(f"{g} {a:.3f}" for g, a in groups.items()))
    fair = cand.get("recall_by_group") or {}
    return "\n".join([
        f"# Model card: {cfg.name} v{v.version}",
        "",
        f"**In use since {ev['promoted_at']}**, approved by {ev['approval']['approved_by']}. "
        f"Reason: {ev['approval']['reason']}",
        "",
        "## What it does",
        "",
        cfg.description,
        "",
        "## Owner and risk",
        "",
        f"- Owner: {cfg.owner}",
        f"- Risk tier: {cfg.risk_tier} (every release needs a named risk reviewer)",
        "",
        "## Inputs",
        "",
        f"- {len(ev['model_version']['features'])} features ({v.tags.get('feature_set')} set): credit limit, education, "
        "repayment status, bill and payment amounts for six months"
        + (", plus utilisation and lateness summaries." if v.tags.get("feature_set") != "base" else "."),
        "- Not used as inputs: SEX, MARRIAGE, AGE. They are used only to check fairness and per-group quality.",
        "",
        "## Performance on the frozen test set",
        "",
        f"- ROC AUC {cand.get('auc', float('nan')):.3f} with algorithm `{v.tags.get('algo')}`, "
        f"decision threshold {v.tags.get('decision_threshold')}",
        *seg_lines,
        "- Share of real defaulters caught: " + ", ".join(f"{g} {r:.1%}" for g, r in fair.items()),
        f"- Full report: `{ev['gate']['report']}`",
        "",
        "## Limits",
        "",
        "- Trained on the UCI credit card default data: Taiwan, April–September 2005. It says nothing about other "
        "markets or later years.",
        "- One snapshot, so drift over time can't be tested with this data.",
        "- A portfolio demonstration, not a model for real credit decisions.",
        "",
    ])
