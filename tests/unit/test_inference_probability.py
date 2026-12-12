import math
import random

import pytest

from decision_ai.evaluation.inference_metrics import categorical_scores, selection_scores
from decision_ai.inference.probability import (
    NEG_INF,
    NormStatus,
    bayes_update,
    conditional,
    credible_interval,
    entropy,
    ess,
    expectation,
    logsumexp,
    marginal,
    normalize,
    normalize_log,
    variance,
    weighted_quantile,
    weighted_sample,
)
from decision_ai.inference.selection.estimator import SelectionBelief


def test_logsumexp_stable_and_edge_cases():
    assert logsumexp([1000.0, 1000.0]) == pytest.approx(1000.0 + math.log(2))
    assert logsumexp([-1000.0, -1000.0]) == pytest.approx(-1000.0 + math.log(2))
    assert logsumexp([]) == NEG_INF
    assert logsumexp([NEG_INF, NEG_INF]) == NEG_INF
    assert math.isnan(logsumexp([0.0, math.nan]))


def test_normalize_log_ok_and_underflow():
    n = normalize_log([-1e4, -1e4 - math.log(3)])
    assert n.ok
    assert n.probs == pytest.approx((0.75, 0.25))
    assert sum(n.probs) == pytest.approx(1.0)


def test_normalize_reports_degenerate_inputs_without_uniform_fallback():
    empty = normalize_log([])
    assert empty.status is NormStatus.EMPTY
    zero = normalize_log([NEG_INF, NEG_INF])
    assert zero.status is NormStatus.ALL_ZERO
    assert zero.probs == (0.0, 0.0)  # not silently uniform
    bad = normalize_log([0.0, math.nan])
    assert bad.status is NormStatus.INVALID
    assert normalize([1.0, -1.0]).status is NormStatus.INVALID


def test_bayes_update_keeps_zero_and_rejects_nan():
    post = bayes_update([0.0, NEG_INF, math.log(0.5)], [math.log(0.5), 0.0, NEG_INF])
    assert post[0] == pytest.approx(math.log(0.5))
    assert post[1] == NEG_INF
    assert post[2] == NEG_INF
    with pytest.raises(ValueError):
        bayes_update([0.0], [math.nan])


def test_entropy_ess_moments():
    assert entropy([0.5, 0.5]) == pytest.approx(1.0)
    assert entropy([1.0, 0.0]) == 0.0
    assert ess([0.25] * 4) == pytest.approx(4.0)
    assert ess([1.0, 0.0]) == pytest.approx(1.0)
    assert expectation([1, 3], [0.5, 0.5]) == 2.0
    assert variance([1, 3], [0.5, 0.5]) == pytest.approx(1.0)


def test_marginal_and_conditional():
    items = [("a", 1), ("a", 2), ("b", 1)]
    probs = [0.2, 0.3, 0.5]
    assert marginal(items, probs, lambda x: x[0]) == pytest.approx({"a": 0.5, "b": 0.5})
    c = conditional(items, probs, lambda x: x[1] == 1)
    assert c.probs == pytest.approx((0.2 / 0.7, 0.0, 0.5 / 0.7))


def test_quantiles_and_credible_interval():
    vals = [10, 20, 30, 40]
    probs = [0.1, 0.4, 0.4, 0.1]
    assert weighted_quantile(vals, probs, 0.5) == 20
    assert credible_interval(vals, probs, 0.8) == (20, 30)
    assert credible_interval(vals, probs, 0.95) == (10, 40)


def test_weighted_sample_is_reproducible_and_proportional():
    a = weighted_sample(random.Random(1), [0.7, 0.3], 1000)
    b = weighted_sample(random.Random(1), [0.7, 0.3], 1000)
    assert a == b
    assert a.count(0) == 700  # systematic resampling: exact proportions
    with pytest.raises(ValueError):
        weighted_sample(random.Random(0), [0.0, 0.0], 3)


@pytest.mark.parametrize(
    "revealed,expected", [([], 20), (["a"], 10), (["a", "b"], 4), (["a", "b", "c"], 1)]
)
def test_selection_candidate_counts(revealed, expected):
    s = SelectionBelief(list("abcdef"))
    for k in revealed:
        s.reveal(k)
    dist = s.distribution()
    assert len(dist) == expected
    marg = s.marginals()
    assert sum(marg.values()) == pytest.approx(3.0)
    for k in revealed:
        assert marg[k] == pytest.approx(1.0)
    if not revealed:
        assert all(v == pytest.approx(0.5) for v in marg.values())


def test_selection_contradiction_and_unmatched_are_reported():
    s = SelectionBelief(list("abcdef"))
    for k in "abcd":
        s.reveal(k)
    assert s.distribution() == {}
    assert s.summary()["contradiction"] is True
    s2 = SelectionBelief(list("abcdef"))
    s2.reveal(None)  # unattributed (e.g. unmatched species): not treated as a fact
    assert len(s2.distribution()) == 20
    assert s2.summary()["unmatched_reveals"] == 1


def test_categorical_scores_with_other_mass_and_zero_truth():
    sc = categorical_scores({"x": 0.6, "y": 0.38}, 0.02, 2, "z")
    assert sc["p_true"] == pytest.approx(0.01)
    assert sc["top1"] == 0.0 and sc["truth_represented"] == 0.0
    zero = categorical_scores({"x": 1.0}, 0.0, 0, "z")
    assert zero["nll_clipped"] == 1.0  # clipped, counted, not dropped
    uni = categorical_scores({}, 1.0, 4, "z")
    assert uni["top1"] == pytest.approx(0.25)


def test_selection_scores_truth_lookup_is_order_independent():
    s = SelectionBelief(list("abcdef"))
    s.reveal("c")
    sc = selection_scores(s.distribution(), s.marginals(), {"c", "a", "f"}, {"c"})
    assert sc["p_true"] == pytest.approx(0.1)
    assert sc["candidates"] == 10
