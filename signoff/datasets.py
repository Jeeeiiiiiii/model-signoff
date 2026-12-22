"""Dataset loaders and the deterministic, frozen train/validation/holdout split.

A model is only comparable with another model if both are scored on exactly
the same rows. So the holdout is chosen by a hash of each row's ID (it never
changes when the file is re-downloaded or reordered), written to disk once,
and its SHA-256 recorded. Every later evaluation checks that hash first.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Callable

import pandas as pd

from .config import REPO, ModelConfig

RAW_DIR = REPO / "data" / "raw"
FROZEN_DIR = REPO / "data" / "frozen"


def uci_credit_default() -> pd.DataFrame:
    """UCI "Default of credit card clients" (Yeh & Lien 2009), CC BY 4.0. Run scripts/get-data.ps1 first."""
    path = RAW_DIR / "default of credit card clients.xls"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/get-data.ps1")
    df = pd.read_excel(path, header=1)
    return df.rename(columns={"default payment next month": "default"})


def derive_credit(df: pd.DataFrame) -> pd.DataFrame:
    """Features derived from the raw columns. Row-wise only, so nothing leaks between rows."""
    d = df.copy()
    pay = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    bill = [f"BILL_AMT{i}" for i in range(1, 7)]
    paid = [f"PAY_AMT{i}" for i in range(1, 7)]
    d["UTILISATION"] = d["BILL_AMT1"] / d["LIMIT_BAL"]
    d["AVG_UTIL"] = d[bill].mean(axis=1) / d["LIMIT_BAL"]
    d["MAX_DELAY"] = d[pay].max(axis=1)
    d["MONTHS_LATE"] = (d[pay] > 0).sum(axis=1)
    d["PAID_SHARE"] = d[paid].sum(axis=1) / d[bill].sum(axis=1).clip(lower=1)
    return d


# Raw loaders, and the derived features added after splitting. The frozen
# holdout hash covers raw data only, so adding a derived feature never
# invalidates comparisons with earlier models.
LOADERS: dict[str, Callable[[], pd.DataFrame]] = {"uci_credit_default": uci_credit_default}
DERIVE: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {"uci_credit_default": derive_credit}


def _bucket(ids: pd.Series) -> pd.Series:
    """Stable 0-9 bucket per row from a hash of its ID."""
    return ids.astype(str).map(lambda s: int(hashlib.sha256(s.encode()).hexdigest(), 16) % 10)


def split(df: pd.DataFrame, cfg: ModelConfig, id_column: str = "ID") -> dict[str, pd.DataFrame]:
    b = _bucket(df[id_column])
    t, v = cfg.split["train"], cfg.split["validation"]
    return {
        "train": df[b < t].reset_index(drop=True),
        "validation": df[(b >= t) & (b < t + v)].reset_index(drop=True),
        "holdout": df[b >= t + v].reset_index(drop=True),
    }


def frame_hash(df: pd.DataFrame) -> str:
    """SHA-256 of a canonical CSV rendering (sorted columns and rows)."""
    canon = df.sort_index(axis=1)
    canon = canon.sort_values(list(canon.columns)).reset_index(drop=True)
    buf = io.StringIO()
    # lineterminator: pandas defaults to os.linesep, so the same data hashed differently
    # on Windows and in the Linux pipeline pods until this was pinned.
    canon.to_csv(buf, index=False, float_format="%.10g", lineterminator="\n")
    return hashlib.sha256(buf.getvalue().encode()).hexdigest()


def load_splits(cfg: ModelConfig) -> dict[str, pd.DataFrame]:
    """Load the dataset, split it, and enforce the frozen holdout."""
    parts = split(LOADERS[cfg.loader](), cfg)
    frozen = FROZEN_DIR / cfg.name
    lock = frozen / "holdout.lock.json"
    actual = frame_hash(parts["holdout"])
    if lock.exists():
        expected = json.loads(lock.read_text())["sha256"]
        if actual != expected:
            raise RuntimeError(
                f"holdout for '{cfg.name}' changed: expected {expected[:12]}, got {actual[:12]}. "
                "Comparisons against earlier models would be invalid."
            )
    else:
        frozen.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps({"sha256": actual, "rows": len(parts["holdout"])}, indent=2) + "\n")
    derive = DERIVE.get(cfg.loader)
    return {k: derive(v) for k, v in parts.items()} if derive else parts


def dataset_hashes(cfg: ModelConfig) -> dict[str, str]:
    """Hashes of the raw (pre-derivation) splits: what the evidence pack records."""
    return {k: frame_hash(v) for k, v in split(LOADERS[cfg.loader](), cfg).items()}
