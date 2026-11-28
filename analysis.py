import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def bootstrap_rate(y: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(y, size=(n_boot, len(y))).mean(axis=1)
    return float(y.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def risk_ratio(y: np.ndarray, group: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    y, group = np.asarray(y, dtype=float), np.asarray(group, dtype=bool)
    a, b = y[group], y[~group]
    rng = np.random.default_rng(seed)
    ra = rng.choice(a, size=(n_boot, len(a))).mean(axis=1)
    rb = rng.choice(b, size=(n_boot, len(b))).mean(axis=1)
    rr = ra / np.where(rb == 0, np.nan, rb)
    return float(a.mean() / b.mean()), float(np.nanquantile(rr, 0.025)), float(np.nanquantile(rr, 0.975))


def attention_group(att: pd.Series) -> pd.Series:
    return pd.cut(att, [-1, 0, 2, np.inf], labels=["none", "1-2", "3+"]).astype(str)


def logit_odds_ratios(X: pd.DataFrame, y: np.ndarray, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Odds ratio per one-unit change in each column, with percentile bootstrap 95% intervals."""
    y = np.asarray(y)
    def fit(Xa, ya):
        with np.errstate(all="ignore"):  # macOS Accelerate emits spurious matmul warnings
            return LogisticRegression(C=1e6, max_iter=2000).fit(Xa, ya).coef_[0]
    coef = fit(X.values, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            boots.append(fit(X.values[i], y[i]))
    boots = np.array(boots)
    return pd.DataFrame({"odds_ratio": np.exp(coef), "lo": np.exp(np.quantile(boots, 0.025, axis=0)),
                         "hi": np.exp(np.quantile(boots, 0.975, axis=0))}, index=X.columns)
