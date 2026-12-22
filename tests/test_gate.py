"""The gate's decision rules, without MLflow or data."""

from signoff.config import FairnessRule, GateRules
from signoff.gate import Summary, decide, passed

RULES = GateRules(metric="roc_auc", min_metric=0.70, min_gain=0.005, max_segment_drop=0.01,
                  fairness=FairnessRule(column="SEX", max_recall_gap=0.05), max_score_psi=0.10)


def summary(version=2, auc=0.78, segs=None, recall=None, psi=0.01):
    return Summary(version=version, algo="x", auc=auc, threshold=0.3,
                   segments=segs or {"edu": {"a": 0.78, "b": 0.75}},
                   recall_by_group=recall or {"female": 0.60, "male": 0.62}, score_psi=psi)


def status(checks, name):
    return next(c.status for c in checks if c.name == name)


def test_first_model_skips_comparisons_but_still_checked():
    checks = decide(summary(), None, RULES)
    assert status(checks, "Beats the current model") == "skipped"
    assert status(checks, "No group got worse") == "skipped"
    assert passed(checks)


def test_first_model_below_floor_is_blocked():
    assert not passed(decide(summary(auc=0.65), None, RULES))


def test_must_beat_champion_by_min_gain():
    champ = summary(version=1, auc=0.778)
    checks = decide(summary(auc=0.781), champ, RULES)     # +0.003 < 0.005
    assert status(checks, "Beats the current model") == "fail"
    assert not passed(checks)


def test_better_overall_but_worse_for_a_group_is_blocked():
    champ = summary(version=1, auc=0.77, segs={"edu": {"a": 0.77, "b": 0.71}})
    cand = summary(auc=0.78, segs={"edu": {"a": 0.79, "b": 0.66}})
    checks = decide(cand, champ, RULES)
    assert status(checks, "Beats the current model") == "pass"
    assert status(checks, "No group got worse") == "fail"
    assert "edu=b" in next(c.detail for c in checks if c.name == "No group got worse")
    assert not passed(checks)


def test_small_segment_drop_within_tolerance_passes():
    champ = summary(version=1, auc=0.77, segs={"edu": {"a": 0.77, "b": 0.71}})
    cand = summary(auc=0.78, segs={"edu": {"a": 0.79, "b": 0.705}})
    assert passed(decide(cand, champ, RULES))


def test_unfair_recall_gap_is_blocked():
    checks = decide(summary(recall={"female": 0.50, "male": 0.62}), None, RULES)
    assert status(checks, "Fair across groups") == "fail"


def test_unstable_scores_are_blocked():
    checks = decide(summary(psi=0.25), None, RULES)
    assert status(checks, "Stable scores") == "fail"


def test_unconfirmed_drop_in_a_small_group_needs_review():
    from signoff.gate import flags, result
    champ = summary(version=1, auc=0.77, segs={"edu": {"a": 0.77, "b": 0.71}})
    cand = summary(auc=0.78, segs={"edu": {"a": 0.79, "b": 0.66}})
    cand.diff_ci = {"edu": {"a": [0.01, 0.03], "b": [-0.12, 0.02]}}      # interval includes zero
    checks = decide(cand, champ, RULES)
    assert status(checks, "No group got worse") == "review"
    assert result(checks) == "review" and flags(checks) == ["edu=b"]
    assert passed(checks)          # review is not a failure; promotion needs an acknowledgement


def test_confirmed_drop_still_fails():
    from signoff.gate import result
    champ = summary(version=1, auc=0.77, segs={"edu": {"a": 0.77, "b": 0.71}})
    cand = summary(auc=0.78, segs={"edu": {"a": 0.79, "b": 0.66}})
    cand.diff_ci = {"edu": {"b": [-0.09, -0.01]}}                        # whole interval below zero
    assert result(decide(cand, champ, RULES)) == "fail"
