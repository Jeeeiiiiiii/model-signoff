"""Promotion rules, with a fake registry."""

import pytest

from signoff import config, promote, registry
from signoff.registry import Version

CFG = config.load("credit-default")


@pytest.fixture
def fake(monkeypatch):
    state = {"versions": {}, "champion": None}

    def get(name, version):
        if version not in state["versions"]:
            raise KeyError(version)
        return state["versions"][version]

    def by_alias(name, alias):
        return state["versions"].get(state["champion"]) if alias == registry.CHAMPION else None

    monkeypatch.setattr(registry, "get", get)
    monkeypatch.setattr(registry, "by_alias", by_alias)
    return state


def add(state, version, result="pass", compared="1"):
    state["versions"][version] = Version("credit-default", version, f"run{version}",
                                         {"gate.result": result, "gate.champion_version": compared})


REQ = {"model": "credit-default", "champion": 2, "approved_by": "Risk Reviewer", "reason": "better"}


def test_valid_request_passes(fake):
    add(fake, 1), add(fake, 2)
    fake["champion"] = 1
    assert promote.validate(CFG, REQ).version == 2


def test_failed_gate_is_refused(fake):
    add(fake, 1), add(fake, 2, result="fail")
    fake["champion"] = 1
    with pytest.raises(promote.PromotionRefused, match="gate result 'fail'"):
        promote.validate(CFG, REQ)


def test_never_evaluated_is_refused(fake):
    add(fake, 1)
    fake["versions"][2] = Version("credit-default", 2, "run2", {})
    fake["champion"] = 1
    with pytest.raises(promote.PromotionRefused, match="not evaluated"):
        promote.validate(CFG, REQ)


def test_stale_comparison_is_refused(fake):
    # v3 was compared with v1, but v2 has since become champion
    add(fake, 1), add(fake, 2), add(fake, 3, compared="1")
    fake["champion"] = 2
    with pytest.raises(promote.PromotionRefused, match="re-run the gate"):
        promote.validate(CFG, {**REQ, "champion": 3})


def test_high_risk_needs_a_named_approver(fake):
    add(fake, 1), add(fake, 2)
    fake["champion"] = 1
    with pytest.raises(promote.PromotionRefused, match="approved_by"):
        promote.validate(CFG, {**REQ, "approved_by": "  "})


def test_reason_is_required(fake):
    add(fake, 1), add(fake, 2)
    fake["champion"] = 1
    with pytest.raises(promote.PromotionRefused, match="reason"):
        promote.validate(CFG, {**REQ, "reason": ""})


def test_unknown_version_is_refused(fake):
    with pytest.raises(promote.PromotionRefused, match="doesn't exist"):
        promote.validate(CFG, {**REQ, "champion": 9})


def test_request_file_must_name_the_model(tmp_path):
    (tmp_path / "credit-default.yaml").write_text("model: other\nchampion: 2\n")
    with pytest.raises(promote.PromotionRefused, match="model must be"):
        promote.read_request(CFG, tmp_path)


def test_review_result_needs_the_flags_acknowledged(fake):
    add(fake, 1)
    fake["versions"][2] = Version("credit-default", 2, "run2", {"gate.result": "review", "gate.champion_version": "1",
                                                                "gate.flags": "education=other or unknown"})
    fake["champion"] = 1
    with pytest.raises(promote.PromotionRefused, match="acknowledged"):
        promote.validate(CFG, REQ)
    ok = {**REQ, "acknowledged": ["education=other or unknown"]}
    assert promote.validate(CFG, ok).version == 2
