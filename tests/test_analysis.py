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
