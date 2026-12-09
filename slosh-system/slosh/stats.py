"""Statistics for the real-data evaluation: pure functions, no I/O (R-STA-1..3).

* wilson_interval      - confidence interval of a proportion (agreement rates)
* cohen_kappa          - chance-corrected agreement of two label sequences
* block_bootstrap_ci   - moving-block bootstrap interval of a mean (autocorrelated windows)
* paired_table         - window-by-window paired comparison of SLOSH against each baseline

Windows of one run are autocorrelated, and windows pooled across seeds of the same excerpt are not
independent either (they contain the same items); the block bootstrap accounts for the first, and
reports must state the second.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

PAIRED_COLUMNS = ["workload", "baseline", "metric", "n_pairs", "mean_slosh", "mean_baseline", "mean_diff",
                  "ci_lo", "ci_hi", "wilcoxon_p"]
WILCOXON_METRICS = ("tv", "latency_s")
FINITE_METRICS = ("tv", "latency_s")
MIN_NONZERO_FOR_WILCOXON = 10


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials; (nan, nan) for n = 0."""
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa of two equally long label sequences, ignoring pairs where either is None.
    nan when no pair remains; 1.0 when both annotators use one and the same label throughout."""
    if len(a) != len(b):
        raise ValueError("cohen_kappa needs two sequences of equal length")
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return math.nan
    labels = sorted({x for x, _ in pairs} | {y for _, y in pairs})
    po = sum(x == y for x, y in pairs) / n
    pe = sum((sum(x == c for x, _ in pairs) / n) * (sum(y == c for _, y in pairs) / n) for c in labels)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1 - pe)


def block_bootstrap_ci(diff: Sequence[float], block: int = 3, B: int = 5000, seed: int = 0,
                       alpha: float = 0.05) -> tuple[float, float]:
    """Moving-block bootstrap interval for the mean of `diff` (in its given order).

    Draw ceil(n/b) block starts uniformly from [0, n-b] (b = n if n < block), concatenate the
    blocks, truncate to n, take the mean; repeat B times; return the alpha/2 and 1-alpha/2
    percentiles. (nan, nan) for n = 0."""
    x = np.asarray(diff, dtype=float)
    n = len(x)
    if n == 0:
        return (math.nan, math.nan)
    b = n if n < block else int(block)
    k = int(math.ceil(n / b))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - b + 1, size=(B, k))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(B, k * b)[:, :n]
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def _pairs(sl: pd.DataFrame, base: pd.DataFrame) -> list[tuple[object, object]]:
    """(slosh seed, baseline seed) pairs: every SLOSH seed against a single-seed baseline, else equal seeds."""
    s_seeds = sorted(sl["seed"].unique())
    b_seeds = sorted(base["seed"].unique())
    if len(b_seeds) == 1:
        return [(s, b_seeds[0]) for s in s_seeds]
    return [(s, s) for s in s_seeds if s in set(b_seeds)]


def paired_table(window_metrics: pd.DataFrame, metric: str, ref_policy: str = "slosh") -> pd.DataFrame:
    """Window-by-window comparison of `ref_policy` against every other policy, per workload.

    `window_metrics` needs the columns workload, policy, seed, wk, n_items and `metric`. Windows are
    matched on wk; only windows with n_items > 0 on both sides (and, for tv and latency_s, finite
    values on both sides) are used. One row per (workload, baseline) with the columns of
    PAIRED_COLUMNS; mean_diff = mean_slosh - mean_baseline with a moving-block bootstrap interval
    over the differences ordered by wk; wilcoxon_p (two-sided) for tv and latency_s when at least
    10 differences are non-zero, else NaN. The binary metric `late` gets the interval only."""
    rows = []
    if window_metrics is None or window_metrics.empty or metric not in window_metrics:
        return pd.DataFrame(columns=PAIRED_COLUMNS)
    wm = window_metrics.dropna(subset=["wk"]).copy()
    wm["wk"] = wm["wk"].astype(int)
    for workload in sorted(wm["workload"].astype(str).unique()):
        w = wm[wm["workload"].astype(str) == workload]
        sl = w[w["policy"] == ref_policy]
        if sl.empty:
            continue
        for baseline in sorted(p for p in w["policy"].unique() if p != ref_policy):
            base = w[w["policy"] == baseline]
            chunks = []
            for s_seed, b_seed in _pairs(sl, base):
                a = sl[sl["seed"] == s_seed][["wk", "n_items", metric]]
                b = base[base["seed"] == b_seed][["wk", "n_items", metric]]
                m = a.merge(b, on="wk", suffixes=("_s", "_b"))
                m = m[(m["n_items_s"] > 0) & (m["n_items_b"] > 0)]
                vs = pd.to_numeric(m[f"{metric}_s"], errors="coerce").astype(float)
                vb = pd.to_numeric(m[f"{metric}_b"], errors="coerce").astype(float)
                ok = np.isfinite(vs) & np.isfinite(vb) if metric in FINITE_METRICS else vs.notna() & vb.notna()
                chunks.append(pd.DataFrame({"wk": m["wk"][ok], "seed": s_seed, "s": vs[ok], "b": vb[ok]}))
            d = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["wk", "seed", "s", "b"])
            d = d.sort_values(["wk", "seed"], kind="mergesort")
            diff = (d["s"] - d["b"]).to_numpy(dtype=float)
            lo, hi = block_bootstrap_ci(diff)
            p = math.nan
            if metric in WILCOXON_METRICS and int(np.count_nonzero(diff)) >= MIN_NONZERO_FOR_WILCOXON:
                from scipy.stats import wilcoxon

                p = float(wilcoxon(diff, alternative="two-sided").pvalue)
            rows.append({"workload": workload, "baseline": baseline, "metric": metric, "n_pairs": int(len(diff)),
                         "mean_slosh": float(d["s"].mean()) if len(d) else math.nan,
                         "mean_baseline": float(d["b"].mean()) if len(d) else math.nan,
                         "mean_diff": float(diff.mean()) if len(diff) else math.nan,
                         "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p})
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)
