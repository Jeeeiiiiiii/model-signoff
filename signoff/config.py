"""Load and validate a model's pipeline.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO / "models"


@dataclass(frozen=True)
class FairnessRule:
    column: str
    max_recall_gap: float


@dataclass(frozen=True)
class GateRules:
    metric: str
    min_metric: float
    min_gain: float
    max_segment_drop: float
    fairness: FairnessRule
    max_score_psi: float
    confidence: float = 0.95        # for the per-group bootstrap intervals
    bootstrap_samples: int = 1000


@dataclass(frozen=True)
class Segment:
    name: str
    column: str
    bins: list[float] | None = None
    labels: Any = None
    default: str | None = None     # label for values not in `labels`


@dataclass(frozen=True)
class ModelConfig:
    name: str
    owner: str
    risk_tier: str
    loader: str
    target: str
    split: dict[str, int]
    feature_sets: dict[str, list[str]]
    segments: list[Segment]
    gate: GateRules
    description: str = ""
    path: Path = field(default=Path("."))

    @property
    def dir(self) -> Path:
        return self.path.parent


def _require(d: dict, key: str, where: str) -> Any:
    if key not in d:
        raise ValueError(f"{where}: missing '{key}'")
    return d[key]


def _feature_sets(raw: dict, where: str) -> dict[str, list[str]]:
    """Expand `<name>` references so a set can build on another."""
    out: dict[str, list[str]] = {}
    for name, items in raw.items():
        expanded: list[str] = []
        for item in items:
            if item.startswith("<") and item.endswith(">"):
                ref = item[1:-1]
                if ref not in out:
                    raise ValueError(f"{where}: feature set '{name}' references '{ref}' before it is defined")
                expanded += out[ref]
            else:
                expanded.append(item)
        out[name] = expanded
    if "base" not in out:
        raise ValueError(f"{where}: feature_sets needs a 'base' set")
    return out


def load(name: str, models_dir: Path = MODELS_DIR) -> ModelConfig:
    path = models_dir / name / "pipeline.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no pipeline.yaml for model '{name}' at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    where = str(path)

    data = _require(raw, "data", where)
    split = _require(data, "split", where)
    if sorted(split) != ["holdout", "train", "validation"] or sum(split.values()) != 10:
        raise ValueError(f"{where}: data.split must have train/validation/holdout summing to 10")

    g = _require(raw, "gate", where)
    f = _require(g, "fairness", where)
    gate = GateRules(
        metric=_require(g, "metric", where),
        min_metric=float(_require(g, "min_metric", where)),
        min_gain=float(_require(g, "min_gain", where)),
        max_segment_drop=float(_require(g, "max_segment_drop", where)),
        fairness=FairnessRule(column=_require(f, "column", where), max_recall_gap=float(_require(f, "max_recall_gap", where))),
        max_score_psi=float(_require(g, "max_score_psi", where)),
        confidence=float(g.get("confidence", 0.95)),
        bootstrap_samples=int(g.get("bootstrap_samples", 1000)),
    )
    if gate.metric != "roc_auc":
        raise ValueError(f"{where}: only gate.metric 'roc_auc' is supported")

    segments = [
        Segment(name=k, column=v["column"], bins=v.get("bins"), labels=v.get("labels"), default=v.get("default"))
        for k, v in (raw.get("segments") or {}).items()
    ]
    cfg = ModelConfig(
        name=_require(raw, "name", where),
        owner=_require(raw, "owner", where),
        risk_tier=_require(raw, "risk_tier", where),
        loader=_require(data, "loader", where),
        target=_require(data, "target", where),
        split={k: int(v) for k, v in split.items()},
        feature_sets=_feature_sets(_require(raw, "feature_sets", where), where),
        segments=segments,
        gate=gate,
        description=raw.get("description", ""),
        path=path,
    )
    if cfg.name != name:
        raise ValueError(f"{where}: name '{cfg.name}' doesn't match its folder '{name}'")
    return cfg
