"""Paired statistics (R-STA-1..3)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from slosh.stats import PAIRED_COLUMNS, block_bootstrap_ci, paired_table


def test_bootstrap_reproducible_and_contains_shifted_mean():
    """R-STA-2: same seed, same interval; it contains the mean of a constant-shifted series."""
    rng = np.random.default_rng(1)
    diff = 0.3 + rng.normal(0, 0.1, size=60)
    a, b = block_bootstrap_ci(diff, seed=3), block_bootstrap_ci(diff, seed=3)
    assert a == b
    assert a[0] < diff.mean() < a[1] and a[0] > 0.2 and a[1] < 0.4
    const = np.full(30, 0.25)
    lo, hi = block_bootstrap_ci(const)
    assert lo == pytest.approx(0.25) and hi == pytest.approx(0.25)


def test_bootstrap_shrinks_with_n():
    rng = np.random.default_rng(2)
    small = block_bootstrap_ci(rng.normal(0, 1, 20))
    large = block_bootstrap_ci(rng.normal(0, 1, 2000))
    assert (large[1] - large[0]) < (small[1] - small[0]) / 4


def test_bootstrap_edge_cases():
    """R-STA-2: (nan, nan) for n = 0; b = n when n < block."""
    lo, hi = block_bootstrap_ci([])
    assert math.isnan(lo) and math.isnan(hi)
    assert block_bootstrap_ci([1.0, 3.0], block=3) == (2.0, 2.0)       # the only block is the whole series
    lo, hi = block_bootstrap_ci([5.0])
    assert lo == hi == 5.0


def _wm(policy, seed, values, wks=None, n_items=None, workload="surge", metric="tv"):
    wks = list(range(len(values))) if wks is None else wks
    n_items = [10] * len(values) if n_items is None else n_items
    return pd.DataFrame({"workload": workload, "policy": policy, "seed": seed, "wk": wks, "n_items": n_items,
                         metric: values})


def test_paired_single_seed_baseline_vs_three_slosh_seeds():
    """R-STA-3: a one-seed baseline is paired with every SLOSH seed; pairs match on wk."""
    base = _wm("reference_only", 1, [0.5] * 12)
    sl = pd.concat([_wm("slosh", s, [0.1 * s] * 12) for s in (1, 2, 3)])
    t = paired_table(pd.concat([base, sl]), "tv")
    assert list(t.columns) == PAIRED_COLUMNS and len(t) == 1
    r = t.iloc[0]
    assert (r["workload"], r["baseline"], r["metric"], r["n_pairs"]) == ("surge", "reference_only", "tv", 36)
    assert r["mean_slosh"] == pytest.approx(0.2) and r["mean_baseline"] == pytest.approx(0.5)
    assert r["mean_diff"] == pytest.approx(-0.3)
    assert not math.isnan(r["wilcoxon_p"]) and r["wilcoxon_p"] < 0.01


def test_paired_equal_seeds_when_baseline_has_several():
    """R-STA-3: with several baseline seeds, equal seeds are paired (seed 4 has no partner)."""
    base = pd.concat([_wm("random_shed", s, [1.0 * s] * 5) for s in (1, 2)])
    sl = pd.concat([_wm("slosh", s, [0.0] * 5) for s in (1, 2, 4)])
    r = paired_table(pd.concat([base, sl]), "tv").iloc[0]
    assert r["n_pairs"] == 10 and r["mean_baseline"] == pytest.approx(1.5)


def test_paired_skips_empty_and_nonfinite_windows_and_matches_wk():
    """R-STA-3: windows with no items or non-finite values are skipped; only common wk pair."""
    base = _wm("static_cascade", 1, [1.0, 1.0, np.inf, 1.0, 1.0], wks=[0, 1, 2, 3, 9], n_items=[5, 0, 5, 5, 5],
               metric="latency_s")
    sl = _wm("slosh", 1, [2.0, 2.0, 2.0, np.nan, 2.0], wks=[0, 1, 2, 3, 4], metric="latency_s")
    r = paired_table(pd.concat([base, sl]), "latency_s").iloc[0]
    assert r["n_pairs"] == 1                     # wk 0 only: 1 empty, 2 inf, 3 nan, 4/9 unmatched
    assert math.isnan(r["wilcoxon_p"])           # fewer than 10 non-zero differences


def test_wilcoxon_needs_ten_nonzero_differences_and_late_gets_interval_only():
    """R-STA-3: Wilcoxon only with >= 10 non-zero differences; the binary metric late has none."""
    base = _wm("reference_only", 1, [1.0] * 9 + [0.0] * 6)
    sl = _wm("slosh", 1, [0.0] * 15)
    p9 = paired_table(pd.concat([base, sl]), "tv").iloc[0]["wilcoxon_p"]
    assert math.isnan(p9)
    base10 = _wm("reference_only", 1, [1.0] * 10 + [0.0] * 5)
    assert not math.isnan(paired_table(pd.concat([base10, sl]), "tv").iloc[0]["wilcoxon_p"])
    late_b = _wm("reference_only", 1, [True] * 15, metric="late")
    late_s = _wm("slosh", 1, [False] * 15, metric="late")
    r = paired_table(pd.concat([late_b, late_s]), "late").iloc[0]
    assert r["mean_diff"] == pytest.approx(-1.0) and math.isnan(r["wilcoxon_p"])
    assert r["ci_lo"] == pytest.approx(-1.0) and r["ci_hi"] == pytest.approx(-1.0)


def test_paired_table_needs_slosh_and_ignores_nan_wk():
    only_base = _wm("reference_only", 1, [1.0] * 5)
    assert paired_table(only_base, "tv").empty
    live = _wm("slosh", 1, [0.1] * 3, wks=[np.nan] * 3)
    assert paired_table(pd.concat([live, _wm("reference_only", 1, [1.0] * 3, wks=[np.nan] * 3)]), "tv").empty
