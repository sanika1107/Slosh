"""Statistical checks of the window estimator (proposal Section 8.2, Proposition 1).

A synthetic window is built once (fixed proxy, small-LLM and reference labels, with a proxy
that is badly biased towards one class). The sampling design is then replayed many times;
the SLOSH estimate must be unbiased for the reference counts and its 95% intervals must
cover them about 95% of the time, while naive counting of final labels stays biased.
"""
from __future__ import annotations

import numpy as np

from slosh.estimator import naive_counts, slosh_estimate

C = 4


def make_window(n: int = 400, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    y = rng.choice(C, size=n, p=[0.55, 0.15, 0.15, 0.15])          # a burst-heavy class 0
    h1 = y.copy()
    flip = rng.random(n) < 0.35                                   # proxy confuses class 0 with 2
    h1[flip & (y == 0)] = 2
    h1[flip & (y != 0)] = rng.integers(0, C, size=(flip & (y != 0)).sum())
    g1 = np.where(h1 == y, rng.uniform(0.6, 1.0, n), rng.uniform(0.3, 0.8, n))
    h2 = np.where(rng.random(n) < 0.85, y, (y + 1) % C)
    g2 = np.where(h2 == y, rng.uniform(0.6, 1.0, n), rng.uniform(0.3, 0.75, n))
    return [{"y_true": int(y[i]), "h1": int(h1[i]), "g1": float(g1[i]), "h2": int(h2[i]), "g2": float(g2[i]),
             "z": int(h1[i]) * 3 + (0 if g1[i] < 0.6 else 1 if g1[i] < 0.85 else 2)} for i in range(n)]


def sample_design(window, rng, pi_by_bin=(0.5, 0.25, 0.0), tau2=0.7, alpha=0.1, cancel=0.0):
    """One realization of SLOSH's routing for a fixed window; returns engine-style records."""
    recs = []
    for it in window:
        b = it["z"] % 3
        pi = pi_by_bin[b]
        r = {"h1": it["h1"], "z": it["z"], "R": pi > 0, "pi": pi if pi > 0 else 1.0, "alpha": alpha,
             "K_sel": False, "K_done": False, "hhat": None, "y": None, "A_sel": False, "A_done": False}
        if r["R"]:
            if rng.random() < pi:
                r["K_sel"] = True
                done = rng.random() >= cancel
                if it["g2"] < tau2:                       # deferred: the LLM path ends at the reference
                    r["hhat"] = r["y"] = it["y_true"]
                else:
                    r["hhat"] = it["h2"]
                    if rng.random() < alpha:
                        r["A_sel"] = True
                        if rng.random() >= cancel:
                            r["A_done"], r["y"] = True, it["y_true"]
                r["K_done"] = done
                if not done:
                    r["A_done"] = False
        elif rng.random() < alpha:
            r["A_sel"] = True
            if rng.random() >= cancel:
                r["A_done"], r["y"] = True, it["y_true"]
        for lab in (r["y"], r["hhat"]):
            if lab is not None:
                r["final"] = lab
                break
        else:
            r["final"] = r["h1"]
        recs.append(r)
    return recs


def _replicate(window, reps=3000, seed=1, **kw):
    rng = np.random.default_rng(seed)
    truth = np.bincount([it["y_true"] for it in window], minlength=C).astype(float)
    est, naive, covered = [], [], []
    for _ in range(reps):
        recs = sample_design(window, rng, **kw)
        n_hat, var = slosh_estimate(recs, C)
        half = 1.96 * np.sqrt(np.maximum(var, 0))
        est.append(n_hat)
        naive.append(naive_counts(recs, C))
        covered.append((n_hat - half <= truth) & (truth <= n_hat + half))
    return truth, np.array(est), np.array(naive), np.array(covered)


def test_unbiased_and_naive_biased():
    window = make_window()
    truth, est, naive, _ = _replicate(window)
    se = est.std(axis=0) / np.sqrt(len(est))
    assert np.all(np.abs(est.mean(axis=0) - truth) < 4 * se + 0.5), (est.mean(axis=0), truth)
    # the proxy shifts class-0 mass to class 2, and naive counting inherits that bias
    assert abs(naive.mean(axis=0)[0] - truth[0]) > 10


def test_interval_coverage_near_nominal():
    window = make_window(seed=3)
    _, _, _, covered = _replicate(window, reps=2000, seed=4)
    cov = covered.mean()
    assert 0.90 <= cov <= 0.99, cov


def test_without_sampling_equals_reference():
    """pi = 1 everywhere, alpha = 1: every label is checked, so the estimate is exact."""
    window = make_window(n=120, seed=5)
    truth = np.bincount([it["y_true"] for it in window], minlength=C).astype(float)
    rng = np.random.default_rng(0)
    recs = sample_design(window, rng, pi_by_bin=(1.0, 1.0, 1.0), alpha=1.0)
    n_hat, var = slosh_estimate(recs, C)
    assert np.allclose(n_hat, truth)
    assert np.allclose(var, 0)


def test_variance_floor_fixes_small_window_coverage():
    """In a 30-item window the design-based variance is often zero; the model floor restores coverage."""
    from slosh.estimator import model_variance

    window = make_window(n=30, seed=11)
    truth = np.bincount([it["y_true"] for it in window], minlength=C).astype(float)
    # pooled stratum statistics, as the controller would have them from earlier windows
    big = make_window(n=4000, seed=12)
    moments = []
    for z in range(C * 3):
        s = [it for it in big if it["z"] == z] or big
        e1 = np.mean([it["h1"] != it["y_true"] for it in s])
        q = np.mean([it["g2"] < 0.7 for it in s])
        fin = [it for it in s if it["g2"] >= 0.7] or s
        e2 = np.mean([it["h2"] != it["y_true"] for it in fin])
        diff = np.mean([(it["y_true"] if it["g2"] < 0.7 else it["h2"]) != it["h1"] for it in s])
        kap = np.mean([float(it["h2"] == it["y_true"]) - 1 - float(it["h1"] == it["y_true"])
                       + float(it["h1"] == it["h2"]) for it in fin])
        moments.append({"e1": e1, "diff": diff, "q": q, "e2": e2, "kappa": kap})
    rng = np.random.default_rng(13)
    cov_design, cov_floor = [], []
    for _ in range(2000):
        recs = sample_design(window, rng)
        n_hat, var = slosh_estimate(recs, C)
        var_f = np.maximum(var, model_variance(recs, C, moments))
        cov_design.append(np.abs(n_hat - truth) <= 1.96 * np.sqrt(var))
        cov_floor.append(np.abs(n_hat - truth) <= 1.96 * np.sqrt(var_f))
    assert np.mean(cov_floor) >= 0.93, np.mean(cov_floor)
    assert np.mean(cov_floor) > np.mean(cov_design)


def test_random_cancellation_is_corrected():
    """Work cancelled by the deadline guard at random is absorbed by the completion-rate correction."""
    window = make_window(seed=7)
    truth, est, _, _ = _replicate(window, reps=2000, seed=8, cancel=0.3)
    se = est.std(axis=0) / np.sqrt(len(est))
    assert np.all(np.abs(est.mean(axis=0) - truth) < 4 * se + 1.0), (est.mean(axis=0), truth)
