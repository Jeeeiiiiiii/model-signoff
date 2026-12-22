"""The evaluation gate: is a new model allowed to become @challenger?

The decision (`decide`) is a pure function over two metric summaries, so the
rules are tested without MLflow or data. `evaluate` gathers the summaries,
calls `decide`, writes a report a risk reviewer can read, and records the
result on the model version.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import registry
from .config import REPO, GateRules, ModelConfig
from .datasets import load_splits
import numpy as np

from .metrics import auc, gap, paired_auc_diff_ci, psi, recall_by_group, segment_aucs, segment_values

EVIDENCE = REPO / "evidence"


@dataclass
class Summary:
    """Everything the gate needs to know about one model on the frozen holdout."""
    version: int
    algo: str
    auc: float
    threshold: float
    segments: dict[str, dict[str, float]] = field(default_factory=dict)   # segment -> group -> AUC
    recall_by_group: dict[str, float] = field(default_factory=dict)        # fairness column group -> recall
    score_psi: float = 0.0                                                 # validation vs holdout scores
    sizes: dict[str, dict[str, int]] = field(default_factory=dict)         # segment -> group -> customers
    # vs the champion, per group: bootstrap interval of AUC(candidate) - AUC(champion)
    diff_ci: dict[str, dict[str, list[float]]] = field(default_factory=dict)


@dataclass
class Check:
    name: str
    status: str        # pass | review | fail | skipped
    detail: str
    flags: list[str] = field(default_factory=list)   # what a reviewer must acknowledge (review only)


def decide(cand: Summary, champ: Summary | None, rules: GateRules) -> list[Check]:
    checks: list[Check] = []

    ok = cand.auc >= rules.min_metric
    checks.append(Check("Minimum quality", "pass" if ok else "fail",
                        f"AUC {cand.auc:.4f} vs floor {rules.min_metric:.2f}"))

    if champ is None:
        checks.append(Check("Beats the current model", "skipped", "No champion yet: this would be the first model"))
    else:
        need = champ.auc + rules.min_gain
        ok = cand.auc >= need
        checks.append(Check("Beats the current model", "pass" if ok else "fail",
                            f"AUC {cand.auc:.4f} vs champion v{champ.version} {champ.auc:.4f} "
                            f"(needs at least {need:.4f})"))

    if champ is None:
        checks.append(Check("No group got worse", "skipped", "No champion to compare with"))
    else:
        confirmed, unconfirmed, flagged = [], [], []
        for seg, groups in cand.segments.items():
            for g, a in groups.items():
                base = champ.segments.get(seg, {}).get(g)
                if base is None or a >= base - rules.max_segment_drop:
                    continue
                n = cand.sizes.get(seg, {}).get(g)
                ci = cand.diff_ci.get(seg, {}).get(g)
                text = (f"{seg}={g}{f' ({n} customers)' if n else ''}: {a:.4f} vs {base:.4f} ({a - base:+.4f}"
                        + (f", {rules.confidence:.0%} interval {ci[0]:+.3f} to {ci[1]:+.3f}" if ci else "") + ")")
                if ci is None or ci[1] < 0:
                    confirmed.append(text)      # the whole interval is below zero: really worse
                else:
                    unconfirmed.append(text)    # could be noise; a person has to decide
                    flagged.append(f"{seg}={g}")
        if confirmed:
            checks.append(Check("No group got worse", "fail", "; ".join(confirmed + unconfirmed), flagged))
        elif unconfirmed:
            checks.append(Check("No group got worse", "review",
                                "Worse, but the data can't confirm it: " + "; ".join(unconfirmed), flagged))
        else:
            checks.append(Check("No group got worse", "pass",
                                f"Every segment within {rules.max_segment_drop:.2f} AUC of the champion or better"))

    g = gap(cand.recall_by_group)
    rates = ", ".join(f"{k} {v:.1%}" for k, v in cand.recall_by_group.items())
    checks.append(Check("Fair across groups", "pass" if g <= rules.fairness.max_recall_gap else "fail",
                        f"Defaulters caught by {rules.fairness.column}: {rates}; gap {g:.1%} "
                        f"(max {rules.fairness.max_recall_gap:.0%})"))

    ok = cand.score_psi <= rules.max_score_psi
    checks.append(Check("Stable scores", "pass" if ok else "fail",
                        f"Score PSI validation vs holdout {cand.score_psi:.3f} (max {rules.max_score_psi:.2f})"))
    return checks


def passed(checks: list[Check]) -> bool:
    return all(c.status != "fail" for c in checks)


def result(checks: list[Check]) -> str:
    """fail if any check failed; review if any needs a person's acknowledgement; else pass."""
    if any(c.status == "fail" for c in checks):
        return "fail"
    return "review" if any(c.status == "review" for c in checks) else "pass"


def flags(checks: list[Check]) -> list[str]:
    return [f for c in checks if c.status == "review" for f in c.flags]


# --------------------------------------------------------------------------- #

def summarise(cfg: ModelConfig, v: registry.Version, parts) -> tuple[Summary, np.ndarray]:
    model = registry.load_model(v)
    h, val = parts["holdout"], parts["validation"]
    y = h[cfg.target].to_numpy()
    features = v.tags["features"].split(",")
    score = model.predict_proba(h[features])[:, 1]
    val_score = model.predict_proba(val[features])[:, 1]
    threshold = float(v.tags.get("decision_threshold", 0.5))
    fair_seg = next((s for s in cfg.segments if s.column == cfg.gate.fairness.column), None)
    if fair_seg is None:
        raise ValueError(f"fairness column {cfg.gate.fairness.column} has no segment definition")
    return Summary(
        version=v.version,
        algo=f'{v.tags.get("algo", "?")}, {v.tags.get("feature_set", "?")} features',
        auc=auc(y, score),
        threshold=threshold,
        segments={s.name: segment_aucs(h, y, score, s) for s in cfg.segments},
        recall_by_group=recall_by_group(segment_values(h, fair_seg), y, score >= threshold),
        score_psi=psi(val_score, score),
        sizes={s.name: {str(g): int(n) for g, n in segment_values(h, s).value_counts().items()} for s in cfg.segments},
    ), score


def add_intervals(cfg: ModelConfig, cand: Summary, cand_score, champ_score, parts) -> None:
    """Bootstrap interval of the AUC difference for every group the candidate is scored on."""
    h = parts["holdout"]
    y = h[cfg.target].to_numpy()
    for s in cfg.segments:
        groups = segment_values(h, s)
        for g in cand.segments.get(s.name, {}):
            idx = np.where((groups == g).to_numpy())[0]
            lo, hi = paired_auc_diff_ci(y, cand_score, champ_score, idx,
                                        cfg.gate.bootstrap_samples, cfg.gate.confidence)
            cand.diff_ci.setdefault(s.name, {})[g] = [round(lo, 4), round(hi, 4)]


def evaluate(cfg: ModelConfig, version: int) -> tuple[str, Path]:
    parts = load_splits(cfg)   # raises if the frozen holdout changed
    cand_v = registry.get(cfg.name, version)
    champ_v = registry.by_alias(cfg.name, registry.CHAMPION)
    if champ_v and champ_v.version == version:
        raise SystemExit(f"v{version} is already the champion")

    cand, cand_score = summarise(cfg, cand_v, parts)
    champ = None
    if champ_v:
        champ, champ_score = summarise(cfg, champ_v, parts)
        add_intervals(cfg, cand, cand_score, champ_score, parts)
    checks = decide(cand, champ, cfg.gate)
    outcome = result(checks)
    ok = outcome != "fail"

    out = EVIDENCE / cfg.name / f"v{version}"
    out.mkdir(parents=True, exist_ok=True)
    when = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    holdout_sha = cand_v.tags.get("data.holdout_sha256", "")
    record = {
        "model": cfg.name, "version": version, "evaluated_at": when, "result": outcome, "flags": flags(checks),
        "champion_version": champ.version if champ else None,
        "holdout_sha256": holdout_sha, "holdout_rows": len(parts["holdout"]),
        "candidate": asdict(cand), "champion": asdict(champ) if champ else None,
        "checks": [asdict(c) for c in checks],
    }
    (out / "evaluation.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    report = out / "evaluation.md"
    report.write_text(render(cfg, cand_v, cand, champ, checks, outcome, when, holdout_sha, len(parts["holdout"])),
                      encoding="utf-8")

    # The report also goes to MLflow, so it survives when this runs in a
    # short-lived pod, and promotion can fetch it from anywhere.
    run_id = registry.log_files(f"{cfg.name}/evaluations", f"v{version}-{outcome}",
                                [out / "evaluation.json", report],
                                {"model": cfg.name, "version": str(version), "result": outcome})
    registry.tag(cfg.name, version, {
        "gate.result": outcome,
        "gate.flags": ";".join(flags(checks)),
        "gate.champion_version": champ.version if champ else "none",
        "gate.evaluated_at": when,
        "gate.report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "gate.run_id": run_id,
    })
    if ok:
        registry.set_alias(cfg.name, registry.CHALLENGER, version)
    label = {"pass": "PASS -> @challenger", "review": "REVIEW -> @challenger, needs acknowledgement",
             "fail": "BLOCKED"}[outcome]
    print(f"{cfg.name} v{version}: {label}  report: {report.relative_to(REPO)}")
    for c in checks:
        print(f"  [{c.status:7}] {c.name}: {c.detail}")
    return outcome, report


def render(cfg, cand_v, cand: Summary, champ: Summary | None, checks, outcome, when, holdout_sha, rows) -> str:
    verdict = {"pass": "PASSED — ready for a risk reviewer",
               "review": "NEEDS REVIEW — can be released only if the approval acknowledges the flagged groups",
               "fail": "BLOCKED — cannot be proposed for release"}[outcome]
    failed = [c.name for c in checks if c.status == "fail"]
    flagged = flags(checks)
    lines = [
        f"# {cfg.name} v{cand.version}: evaluation report",
        "",
        f"**Decision: {verdict}**",
        "",
        (f"This model ({cand.algo}) was scored on the same frozen test set as the model in use"
         + (f" (v{champ.version}, {champ.algo})." if champ else ". There is no model in use yet.")),
        (f"It failed: {', '.join(failed)}. Details below." if failed else
         f"Flagged for review: {', '.join(flagged)}. The data can't confirm whether this group is really worse; "
         "a reviewer has to decide, and the approval must list it under `acknowledged`." if flagged else ""),
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
        *[f"| {c.name} | {c.status.upper()} | {c.detail} |" for c in checks],
        "",
        "## Overall",
        "",
        "| | Candidate" + (f" (v{cand.version})" if True else "") + (f" | Champion (v{champ.version})" if champ else "") + " |",
        "|---|---" + ("|---" if champ else "") + "|",
        f"| ROC AUC on the test set | {cand.auc:.4f}" + (f" | {champ.auc:.4f}" if champ else "") + " |",
        f"| Decision threshold | {cand.threshold:.2f}" + (f" | {champ.threshold:.2f}" if champ else "") + " |",
        f"| Score stability (PSI) | {cand.score_psi:.3f}" + (f" | {champ.score_psi:.3f}" if champ else "") + " |",
        "",
    ]
    for seg, groups in cand.segments.items():
        interval = f" | Champion | Change | {cfg.gate.confidence:.0%} interval of the change" if champ else ""
        lines += [f"## AUC by {seg}", "", "| Group | Customers | Candidate" + interval + " |",
                  "|---|---|---" + ("|---|---|---" if champ else "") + "|"]
        for g, a in groups.items():
            n = cand.sizes.get(seg, {}).get(g, "?")
            if champ and g in champ.segments.get(seg, {}):
                b = champ.segments[seg][g]
                ci = cand.diff_ci.get(seg, {}).get(g)
                ci_text = f"{ci[0]:+.3f} to {ci[1]:+.3f}" if ci else "–"
                lines.append(f"| {g} | {n} | {a:.4f} | {b:.4f} | {a - b:+.4f} | {ci_text} |")
            else:
                lines.append(f"| {g} | {n} | {a:.4f} |" + (" – | – | – |" if champ else ""))
        lines.append("")
    lines += [
        f"## Fairness: share of real defaulters caught, by {cfg.gate.fairness.column}", "",
        "| Group | Candidate" + (" | Champion" if champ else "") + " |", "|---|---" + ("|---" if champ else "") + "|",
        *[f"| {g} | {r:.1%}" + (f" | {champ.recall_by_group.get(g, float('nan')):.1%}" if champ else "") + " |"
          for g, r in cand.recall_by_group.items()],
        "",
        "## Data",
        "",
        f"- Test set: {rows} rows, SHA-256 `{holdout_sha[:16]}…` (frozen; every model is scored on exactly these rows)",
        f"- Training data SHA-256: `{cand_v.tags.get('data.train_sha256', '')[:16]}…`",
        f"- Training filter: `{cand_v.tags.get('train_filter', 'none')}` ({cand_v.tags.get('train_rows', '?')} rows)",
        f"- Protected attributes (SEX, MARRIAGE, AGE) are not model inputs.",
        f"- Evaluated {when} from MLflow run `{cand_v.run_id}`.",
        "",
    ]
    return "\n".join(lines)
