"""Pure metric functions. No MLflow, no files: easy to test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from .config import Segment


def auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score))


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Decision threshold that maximises F1 on the validation set."""
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, score >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def segment_values(df: pd.DataFrame, seg: Segment) -> pd.Series:
    col = df[seg.column]
    if seg.bins:
        return pd.cut(col, bins=seg.bins, labels=seg.labels, include_lowest=True).astype(str)
    if isinstance(seg.labels, dict):
        return col.map(lambda v: seg.labels.get(v, seg.default or str(v))).astype(str)
    return col.astype(str)


def segment_aucs(df: pd.DataFrame, y: np.ndarray, score: np.ndarray, seg: Segment) -> dict[str, float]:
    groups = segment_values(df, seg)
    out: dict[str, float] = {}
    for g in sorted(groups.unique()):
        mask = (groups == g).to_numpy()
        if mask.sum() >= 50 and len(np.unique(y[mask])) == 2:
            out[g] = auc(y[mask], score[mask])
    return out


def recall_by_group(groups: pd.Series, y: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    """Share of real positives the model flags, per group (equal opportunity)."""
    out: dict[str, float] = {}
    for g in sorted(groups.unique()):
        pos = (groups == g).to_numpy() & (y == 1)
        if pos.sum() > 0:
            out[g] = float(flagged[pos].mean())
    return out


def gap(values: dict[str, float]) -> float:
    return float(max(values.values()) - min(values.values())) if values else 0.0


def paired_auc_diff_ci(y: np.ndarray, cand: np.ndarray, champ: np.ndarray, idx: np.ndarray,
                       samples: int = 1000, confidence: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Bootstrap interval for AUC(cand) - AUC(champ) on the rows in idx.

    Paired: each resample scores both models on the same customers, so the
    interval reflects the difference, not two independent noisy AUCs.
    """
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(samples):
        b = rng.choice(idx, len(idx))
        if len(np.unique(y[b])) == 2:
            diffs.append(roc_auc_score(y[b], cand[b]) - roc_auc_score(y[b], champ[b]))
    tail = (1 - confidence) / 2 * 100
    lo, hi = np.percentile(diffs, [tail, 100 - tail])
    return float(lo), float(hi)


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with quantile bins from the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    eps = 1e-6
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))
