"""A small synthetic credit dataset with known, injected problems.

Used for the app's "try a sample dataset" button and for tests. Each problem
mirrors one from the demo datasets in CLAUDE.md, so detection can be checked
against a known answer.
"""

import numpy as np
import pandas as pd

INJECTED = {
    "customer_id": "ID column (should be excluded)",
    "age": "impossible value 0 in a few rows",
    "monthly_income": "~15% missing, strongly right-skewed",
    "late_30_59_days": "98 used as a missing code (Give Me Some Credit style)",
    "region": '"?" used as a missing code (UCI Diabetes style)',
    "signup_date": "date column: becomes year/month/weekday features, can drive a time split",
    "branch": "constant column",
    "default": "target, ~10% positive class",
}


def make_synthetic(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 85, n).astype(float)
    age[rng.random(n) < 0.005] = 0

    income = rng.lognormal(8.5, 0.6, n).round(0)
    income[rng.random(n) < 0.15] = np.nan

    late = rng.poisson(0.4, n)
    late[rng.random(n) < 0.01] = 98

    region = rng.choice(["north", "south", "east", "west", "?"], n, p=[0.3, 0.3, 0.2, 0.17, 0.03])

    # Risk rises with lateness and falls with income, so a model has something to learn.
    risk = -2.6 + 0.8 * np.minimum(late, 5) - 0.3 * (np.nan_to_num(np.log(income), nan=8.5) - 8.5)
    default = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)

    return pd.DataFrame(
        {
            "customer_id": np.arange(100_000, 100_000 + n),
            "age": age,
            "monthly_income": income,
            "late_30_59_days": late,
            "region": region,
            "signup_date": pd.date_range("2020-01-01", periods=n, freq="h").strftime("%Y-%m-%d"),
            "branch": "main",
            "default": default,
        }
    )
