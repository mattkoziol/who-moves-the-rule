import numpy as np
import pandas as pd
from analysis import attention_group, bootstrap_rate, logit_odds_ratios, risk_ratio


def test_bootstrap_rate_brackets_the_rate():
    r, lo, hi = bootstrap_rate(np.array([1, 0] * 50), n_boot=500, seed=0)
    assert r == 0.5 and lo < 0.5 < hi and hi - lo < 0.3


def test_risk_ratio_with_ci():
    y = np.array([1] * 30 + [0] * 10 + [1] * 10 + [0] * 30)
    g = np.array([True] * 40 + [False] * 40)
    rr, lo, hi = risk_ratio(y, g, n_boot=500, seed=0)
    assert rr == 3.0 and lo < 3.0 < hi


def test_attention_group():
    assert attention_group(pd.Series([0, 1, 2, 3, 10])).tolist() == ["none", "1-2", "1-2", "3+", "3+"]


def test_logit_recovers_direction():
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    y = (rng.random(600) < 1 / (1 + np.exp(-(1.5 * x)))).astype(int)
    out = logit_odds_ratios(pd.DataFrame({"x": x, "noise": rng.normal(size=600)}), y, n_boot=100, seed=0)
    assert out.loc["x", "odds_ratio"] > 2 and out.loc["x", "lo"] > 1
    assert out.loc["noise", "lo"] < 1 < out.loc["noise", "hi"]


def test_mantel_haenszel_removes_confounding_by_rule():
    from analysis import mh_risk_ratio
    # stratum A: high baseline, mostly unexposed; stratum B: low baseline, mostly exposed; RR = 1 in both
    yA = np.array([1] * 6 + [0] * 4 + [1] * 60 + [0] * 40); eA = np.array([True] * 10 + [False] * 100)
    yB = np.array([1] * 10 + [0] * 90 + [1] * 1 + [0] * 9); eB = np.array([True] * 100 + [False] * 10)
    y, e = np.concatenate([yA, yB]), np.concatenate([eA, eB])
    s = np.array(["A"] * 110 + ["B"] * 110)
    crude = y[e].mean() / y[~e].mean()
    rr, lo, hi = mh_risk_ratio(y, e, s, n_boot=300, seed=0)
    assert crude < 0.5 and abs(rr - 1.0) < 1e-9 and lo < 1 < hi


def test_risk_ratio_counts_empty_comparison_resamples_as_infinite():
    from analysis import risk_ratio
    y = np.array([1] * 5 + [0] * 5 + [1] + [0] * 39)
    g = np.array([True] * 10 + [False] * 40)
    rr, lo, hi = risk_ratio(y, g)
    assert rr == 20.0 and np.isinf(hi)  # a third of resamples have no rewritten comparison paragraph
    rr0, _, _ = risk_ratio(np.array([1, 0, 1, 0, 0, 0]), np.array([True, True, True, False, False, False]))
    assert np.isinf(rr0)


def test_mantel_haenszel_counts_empty_comparison_resamples_as_infinite():
    from analysis import mh_risk_ratio
    y = np.array([1] * 5 + [0] * 5 + [1] + [0] * 39)
    e = np.array([True] * 10 + [False] * 40)
    rr, lo, hi = mh_risk_ratio(y, e, np.zeros(50))
    assert abs(rr - 20.0) < 1e-9 and np.isinf(hi)
