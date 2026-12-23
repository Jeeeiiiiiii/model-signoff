"""Move a model off pickle, and prove it still gives the same answers after a runtime upgrade.

A pickled wrapper contains Python bytecode, so a new Python version may not be able to open it.
`rescue` runs in the OLD environment: it opens the pickle, takes the real model out of the wrapper and
writes a bundle with no pickle in it. `verify` runs in the NEW environment: it loads the bundle and
compares its predictions with what the original wrapper answered for the same rows.

    python -m signoff.portable rescue model.pkl bundle/ --sha256 ... --rows rows.csv --threshold 0.26
    python -m signoff.portable verify bundle/

Bundle: model.ubj (XGBoost) or model.skops (scikit-learn), reference.npz (rows and expected scores) and
bundle.json (features, threshold, versions, file hashes).

This file must keep working in old environments: Python 3.10, and no MLflow import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

TOLERANCE = 1e-6      # largest accepted change in a score
PACKAGES = ("numpy", "scikit-learn", "xgboost", "skops")


class BundleRefused(Exception):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions() -> dict[str, str]:
    return {"python": platform.python_version(), **{p: metadata.version(p) for p in PACKAGES}}


def export(model, features: list[str], rows: pd.DataFrame, expected, threshold: float, out: Path) -> Path:
    """Write the bundle. `expected` must come from the original model, not from the file written here."""
    from sklearn.base import BaseEstimator
    from xgboost import XGBClassifier

    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise BundleRefused(f"{out} isn't empty; a bundle is never overwritten")
    if len(rows) == 0:
        raise BundleRefused("no reference rows: there would be nothing to verify against")
    out.mkdir(parents=True, exist_ok=True)
    if isinstance(model, XGBClassifier):
        file = "model.ubj"          # XGBoost's own model file, which it promises later versions can read
        model.save_model(out / file)
    elif isinstance(model, BaseEstimator):
        import skops.io as sio
        file = "model.skops"        # no code runs on load, but scikit-learn promises nothing across versions
        sio.dump(model, out / file)
    else:
        raise BundleRefused(f"don't know a pickle-free format for {type(model).__name__}")
    np.savez(out / "reference.npz", rows=rows[features].to_numpy(dtype=np.float64),
             expected=np.asarray(expected, dtype=np.float64))
    (out / "bundle.json").write_text(json.dumps({
        "model_file": file, "features": list(features), "threshold": threshold, "saved_with": versions(),
        "sha256": {f: sha256(out / f) for f in (file, "reference.npz")},
    }, indent=2) + "\n", encoding="utf-8")
    return out


def load(bundle: Path):
    bundle = Path(bundle)
    spec = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    if spec["model_file"] not in ("model.ubj", "model.skops"):
        raise BundleRefused(f"unknown model file '{spec['model_file']}'")
    for f in (spec["model_file"], "reference.npz"):
        if spec["sha256"].get(f) != sha256(bundle / f):
            raise BundleRefused(f"{f} changed after the bundle was written")
    path = bundle / spec["model_file"]
    if path.suffix == ".ubj":
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(path)
    else:
        import skops.io as sio
        unknown = sio.get_untrusted_types(file=path)
        if unknown:
            raise BundleRefused(f"{path.name} contains types nobody approved: {', '.join(unknown)}")
        model = sio.load(path)
    return model, spec


def verify(bundle: Path) -> dict:
    """Load in this environment and compare with the original's answers. Raises BundleRefused if they moved."""
    model, spec = load(bundle)
    with np.load(Path(bundle) / "reference.npz", allow_pickle=False) as ref:
        rows, expected = ref["rows"], ref["expected"]
    got = model.predict_proba(pd.DataFrame(rows, columns=spec["features"]))[:, 1].astype(np.float64)
    if got.shape != expected.shape or not len(got) or not (np.isfinite(got).all() and np.isfinite(expected).all()):
        raise BundleRefused("the scores are missing, not finite, or a different number than expected")
    change = np.abs(got - expected)
    flips = int(((got >= spec["threshold"]) != (expected >= spec["threshold"])).sum())
    result = {"rows": len(got), "max_change": float(change.max()), "changed_decisions": flips,
              "saved_with": spec["saved_with"], "verified_with": versions()}
    if change.max() > TOLERANCE or flips:
        raise BundleRefused(f"predictions changed: largest change {change.max():.3g} (allowed {TOLERANCE:g}), "
                            f"{flips} of {len(got)} decisions differ")
    return result


def rescue(pickle_path: Path, expected_sha: str, rows: pd.DataFrame, threshold: float, out: Path,
           model_attr: str = "model", features_attr: str = "features") -> dict:
    """Old environment only. Opening a pickle runs whatever code is in it, so the hash must match first."""
    actual = sha256(pickle_path)
    if actual != expected_sha.lower():
        raise BundleRefused(f"{Path(pickle_path).name} has SHA-256 {actual[:12]}…, not the one given; not opening it")
    wrapper = pickle.loads(Path(pickle_path).read_bytes())
    expected = wrapper.predict(rows)          # the whole old path, wrapper included
    export(getattr(wrapper, model_attr), list(getattr(wrapper, features_attr)), rows, expected, threshold, out)
    return verify(out)                        # catches a wrapper that does more than call its model


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="signoff.portable")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rescue", help="old environment: pickle -> bundle")
    r.add_argument("pickle", type=Path)
    r.add_argument("bundle", type=Path)
    r.add_argument("--sha256", required=True, help="of the pickle, from a source you trust")
    r.add_argument("--rows", type=Path, required=True, help="CSV of rows to compare predictions on")
    r.add_argument("--threshold", type=float, required=True)
    v = sub.add_parser("verify", help="new environment: same answers?")
    v.add_argument("bundle", type=Path)
    a = p.parse_args(argv)
    try:
        res = (rescue(a.pickle, a.sha256, pd.read_csv(a.rows, float_precision="round_trip"), a.threshold, a.bundle)
               if a.cmd == "rescue" else verify(a.bundle))
    except BundleRefused as e:
        print(f"REFUSED: {e}")
        return 1
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
