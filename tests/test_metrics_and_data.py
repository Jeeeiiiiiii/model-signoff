import json

import numpy as np
import pandas as pd
import pytest

from signoff import config, datasets
from signoff.config import Segment
from signoff.metrics import gap, psi, recall_by_group, segment_values


def test_psi_is_zero_for_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.02
    assert psi(a, rng.normal(1, 1, 5000)) > 0.2


def test_recall_by_group_counts_only_real_positives():
    groups = pd.Series(["m", "m", "f", "f", "f"])
    y = np.array([1, 0, 1, 1, 0])
    flagged = np.array([True, True, True, False, True])
    r = recall_by_group(groups, y, flagged)
    assert r == {"f": 0.5, "m": 1.0}
    assert gap(r) == 0.5


def test_unmapped_values_get_the_default_label():
    seg = Segment(name="edu", column="E", labels={1: "grad"}, default="other")
    assert segment_values(pd.DataFrame({"E": [1, 5, 0]}), seg).tolist() == ["grad", "other", "other"]


def test_feature_set_references_expand():
    cfg = config.load("credit-default")
    base, ext = cfg.feature_sets["base"], cfg.feature_sets["extended"]
    assert ext[: len(base)] == base and len(ext) == len(base) + 5
    assert not {"SEX", "MARRIAGE", "AGE"} & set(ext), "protected attributes must not be inputs"


def _frame(n=500):
    rng = np.random.default_rng(1)
    return pd.DataFrame({"ID": range(1, n + 1), "x": rng.normal(size=n), "default": rng.integers(0, 2, n)})


def test_split_ignores_row_order_and_hash_ignores_ordering():
    cfg = config.load("credit-default")
    df = _frame()
    a = datasets.split(df, cfg)
    b = datasets.split(df.sample(frac=1, random_state=3), cfg)
    assert set(a["holdout"].ID) == set(b["holdout"].ID)
    assert datasets.frame_hash(a["holdout"]) == datasets.frame_hash(b["holdout"])
    sizes = {k: len(v) for k, v in a.items()}
    assert sum(sizes.values()) == len(df) and 0.1 < sizes["holdout"] / len(df) < 0.3


def test_changed_holdout_is_refused(tmp_path, monkeypatch):
    cfg = config.load("credit-default")
    df = _frame()
    monkeypatch.setattr(datasets, "FROZEN_DIR", tmp_path)
    monkeypatch.setitem(datasets.LOADERS, cfg.loader, lambda: df)
    monkeypatch.setitem(datasets.DERIVE, cfg.loader, lambda d: d)
    datasets.load_splits(cfg)                      # first run writes the lock
    lock = json.loads((tmp_path / cfg.name / "holdout.lock.json").read_text())
    assert lock["rows"] > 0

    parts = datasets.split(df, cfg)
    train_only = df.copy()
    train_only.loc[train_only.ID == parts["train"].ID.iloc[0], "x"] += 1
    monkeypatch.setitem(datasets.LOADERS, cfg.loader, lambda: train_only)
    datasets.load_splits(cfg)                      # changing training rows is allowed

    in_holdout = df.copy()
    in_holdout.loc[in_holdout.ID == parts["holdout"].ID.iloc[0], "x"] += 1
    monkeypatch.setitem(datasets.LOADERS, cfg.loader, lambda: in_holdout)
    with pytest.raises(RuntimeError, match="holdout .* changed"):
        datasets.load_splits(cfg)


def test_hash_is_the_same_on_windows_and_linux():
    # pandas ends CSV lines with os.linesep by default; the pipeline pods (Linux)
    # once computed a different holdout hash than a Windows laptop for the same data.
    import hashlib
    df = pd.DataFrame({"a": [2, 1], "b": [0.5, 0.25]})
    assert datasets.frame_hash(df) == hashlib.sha256(b"a,b\n1,0.25\n2,0.5\n").hexdigest()


def test_paired_interval_contains_zero_for_identical_models_and_not_for_a_better_one():
    from signoff.metrics import paired_auc_diff_ci
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    noise = rng.normal(0, 1, 400)
    weak = y + noise * 2
    strong = y + noise * 0.5
    idx = np.arange(400)
    lo, hi = paired_auc_diff_ci(y, weak, weak, idx, samples=200)
    assert lo <= 0 <= hi
    lo, hi = paired_auc_diff_ci(y, strong, weak, idx, samples=200)
    assert lo > 0
