"""A model moved off pickle must give the same answers, or be refused."""
import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from signoff import portable
from signoff.portable import BundleRefused

rng = np.random.default_rng(0)
X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
Y = (X["a"] + 0.5 * X["b"] > 0).astype(int)


class Wrapper:
    def __init__(self, model, features, scale=1.0):
        self.model, self.features, self.scale = model, features, scale

    def predict(self, df):
        return self.model.predict_proba(df[self.features])[:, 1] * self.scale


def fit(kind="xgb"):
    model = XGBClassifier(n_estimators=10, max_depth=2) if kind == "xgb" else LogisticRegression()
    return model.fit(X, Y)


def bundle(tmp_path, model=None, expected=None, threshold=0.5):
    model = model or fit()
    expected = model.predict_proba(X)[:, 1] if expected is None else expected
    return portable.export(model, list(X), X, expected, threshold, tmp_path / "b")


def rescue(tmp_path, wrapper, sha=None):
    p = tmp_path / "m.pkl"
    p.write_bytes(pickle.dumps(wrapper))
    return portable.rescue(p, sha or portable.sha256(p), X, 0.5, tmp_path / "b")


@pytest.mark.parametrize("kind,file", [("xgb", "model.ubj"), ("logreg", "model.skops")])
def test_rescued_model_gives_the_same_answers(tmp_path, kind, file):
    r = rescue(tmp_path, Wrapper(fit(kind), list(X)))
    assert r["rows"] == 200 and r["changed_decisions"] == 0
    assert sorted(p.name for p in (tmp_path / "b").iterdir()) == sorted(["bundle.json", file, "reference.npz"])


def test_a_pickle_with_the_wrong_hash_is_never_opened(tmp_path, monkeypatch):
    monkeypatch.setattr(portable.pickle, "loads", lambda b: pytest.fail("opened"))
    with pytest.raises(BundleRefused, match="not opening it"):
        rescue(tmp_path, {}, sha="0" * 64)


def test_a_wrapper_that_does_more_than_its_model_is_caught(tmp_path):
    with pytest.raises(BundleRefused, match="predictions changed"):
        rescue(tmp_path, Wrapper(fit(), list(X), scale=0.9))


def test_one_changed_score_is_enough(tmp_path):
    expected = fit().predict_proba(X)[:, 1].astype(float)
    expected[7] += 1e-4
    with pytest.raises(BundleRefused, match="predictions changed"):
        portable.verify(bundle(tmp_path, expected=expected))


def test_a_tiny_change_that_flips_a_decision_is_refused(tmp_path):
    model = fit()
    expected = model.predict_proba(X)[:, 1].astype(float)
    threshold = float(expected[0])
    expected[0] -= 1e-9
    with pytest.raises(BundleRefused, match="decisions differ"):
        portable.verify(bundle(tmp_path, model, expected, threshold))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_scores_that_are_not_numbers_are_refused(tmp_path, bad):
    with pytest.raises(BundleRefused, match="not finite"):
        portable.verify(bundle(tmp_path, expected=np.full(len(X), bad)))


def test_edited_files_are_refused(tmp_path):
    b = bundle(tmp_path)
    (b / "model.ubj").write_bytes((b / "model.ubj").read_bytes() + b" ")
    with pytest.raises(BundleRefused, match="model.ubj changed"):
        portable.verify(b)


def test_a_bundle_cannot_point_back_to_a_pickle(tmp_path):
    b = bundle(tmp_path)
    spec = json.loads((b / "bundle.json").read_text())
    (b / "bundle.json").write_text(json.dumps(spec | {"model_file": "model.pkl"}))
    with pytest.raises(BundleRefused, match="unknown model file"):
        portable.verify(b)


def test_custom_code_inside_a_sklearn_model_is_refused(tmp_path):
    model = make_pipeline(FunctionTransformer(np.tanh), FunctionTransformer(portable.sha256), LogisticRegression())
    b = portable.export(model, list(X), X, np.zeros(len(X)), 0.5, tmp_path / "b")
    with pytest.raises(BundleRefused, match="nobody approved"):
        portable.load(b)


def test_nothing_to_compare_overwriting_and_unknown_models_are_refused(tmp_path):
    with pytest.raises(BundleRefused, match="nothing to verify"):
        portable.export(fit(), list(X), X.head(0), [], 0.5, tmp_path / "e")
    b = bundle(tmp_path)
    with pytest.raises(BundleRefused, match="never overwritten"):
        portable.export(fit(), list(X), X, np.zeros(200), 0.5, b)
    with pytest.raises(BundleRefused, match="pickle-free format"):
        portable.export(object(), list(X), X, np.zeros(200), 0.5, tmp_path / "o")
