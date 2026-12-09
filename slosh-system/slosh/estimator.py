"""The three-phase, design-unbiased window estimator (proposal Section 8.2).

Every item contributes its proxy label; kept eligible items add an inverse-probability
weighted correction towards their LLM label; audited items add a correction towards the
reference label. With design probabilities known when each decision is made, the
estimate is unbiased for the reference counts whatever the proxy's error pattern.

Per-item record fields (all produced by the engine):
  h1        proxy label                     R       eligible for escalation
  z         stratum                         pi      keep probability used for this item
  K_sel     kept (sent to the LLM tiers)    K_done  LLM path finished before emission
  hhat      LLM label (= y if deferred)     y       reference label, if obtained
  A_sel     selected for audit              A_done  audit finished before emission
  alpha     audit probability               final   best available label (naive estimator)
"""
from __future__ import annotations

from collections import defaultdict
from statistics import NormalDist

import numpy as np


def effective_probabilities(records: list[dict]) -> list[tuple[float, float]]:
    """Inclusion probabilities after the deadline guard cancelled unfinished work.

    Cancellation is treated as a second sampling phase that is random within a stratum
    (kept items) or within an audit group: the design probability is multiplied by the
    realized completion rate. With no cancellations every factor is exactly 1.
    """
    kept_sel, kept_done = defaultdict(int), defaultdict(int)
    aud_sel, aud_done = defaultdict(int), defaultdict(int)
    for r in records:
        if r["R"] and r["K_sel"]:
            kept_sel[r["z"]] += 1
            kept_done[r["z"]] += int(r["K_done"])
        if r["A_sel"]:
            group = "eligible" if r["R"] else "proxy"
            aud_sel[group] += 1
            aud_done[group] += int(r["A_done"])
    out = []
    for r in records:
        pi = float(r["pi"])
        if r["R"] and kept_sel[r["z"]]:
            pi *= kept_done[r["z"]] / kept_sel[r["z"]]
        group = "eligible" if r["R"] else "proxy"
        alpha = float(r["alpha"]) if r["alpha"] else 0.0
        if aud_sel[group]:
            alpha *= aud_done[group] / aud_sel[group]
        out.append((pi, alpha))
    return out


def slosh_estimate(records: list[dict], n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the estimated reference counts and an unbiased estimate of their variance."""
    eye = np.eye(n_classes)
    n_hat = np.zeros(n_classes)
    var = np.zeros(n_classes)
    for r, (pi, alpha) in zip(records, effective_probabilities(records)):
        base = eye[r["h1"]]
        n_hat += base
        if r["R"]:
            if not (r["K_sel"] and r["K_done"]) or pi <= 0:
                continue  # K = 0: the proxy label stands, with no variance contribution
            d = eye[r["hhat"]] - base
            if r["A_done"] and alpha > 0:
                rr = eye[r["y"]] - eye[r["hhat"]]
                u = d + rr / alpha
                var += (1 / pi) * ((1 / pi - 1) * u**2 + (1 / alpha) * (1 / alpha - 1) * rr**2)
            else:
                u = d
                var += (1 / pi) * (1 / pi - 1) * u**2
            n_hat += u / pi
        elif r["A_done"] and alpha > 0:
            rr = eye[r["y"]] - base
            n_hat += rr / alpha
            var += (1 / alpha) * (1 / alpha - 1) * rr**2
    return n_hat, var


def _class_weights(h1: int, n_classes: int) -> np.ndarray:
    """How an item's disagreement mass splits over classes: half on its proxy class, the rest spread."""
    w = np.full(n_classes, 0.5 / max(n_classes - 1, 1))
    w[h1] = 0.5
    return w


def model_variance(records: list[dict], n_classes: int, moments: list[dict]) -> np.ndarray:
    """Expected design variance of `slosh_estimate`, using pooled per-stratum disagreement rates.

    The design-based (Horvitz-Thompson) variance estimate is unbiased but, in a small window, is
    often zero simply because no sampled item happened to disagree. This version replaces each
    item's unknown squared corrections with their stratum averages from the controller (pooled
    over recent windows), so it does not collapse. The reported variance is the larger of the two.
    Items whose correction was impossible (every escalation or audit of their group cancelled)
    contribute their expected squared error instead, i.e. the variance becomes a mean squared error.
    """
    var = np.zeros(n_classes)
    for r, (pi, alpha) in zip(records, effective_probabilities(records)):
        m = moments[r["z"]] if r["z"] < len(moments) else moments[-1]
        w = _class_weights(r["h1"], n_classes)
        e1 = 2.0 * m["e1"]                                   # E||e_y - e_h1||^2
        if r["R"]:
            if pi <= 0:
                var += e1 * w
                continue
            q = m["q"]
            sigma2 = 2.0 * m["diff"]                         # E||e_hhat - e_h1||^2
            kappa = (1.0 - q) * m["kappa"]                   # E<d, r>
            rho = 2.0 * (1.0 - q) * m["e2"]                  # E||e_y - e_hhat||^2
            if alpha > 0:
                psi = sigma2 + 2.0 * kappa + rho / alpha
                audit = (1.0 / alpha - 1.0) * rho
            else:
                psi = sigma2 + 2.0 * kappa + rho
                audit = rho
            var += ((1.0 / pi - 1.0) * psi + audit) * w
        else:
            var += ((1.0 / alpha - 1.0) * e1 if alpha > 0 else e1) * w
    return np.maximum(var, 0.0)


def naive_counts(records: list[dict], n_classes: int) -> np.ndarray:
    counts = np.zeros(n_classes)
    for r in records:
        counts[r["final"]] += 1
    return counts


def to_proportions(counts: np.ndarray, n_items: int) -> np.ndarray:
    clipped = np.clip(counts, 0, max(n_items, 0))
    total = clipped.sum()
    return clipped / total if total > 0 else np.full(len(counts), 1 / len(counts))


def summarize(records: list[dict], n_classes: int, confidence: float, reported: str,
              moments: list[dict] | None = None) -> dict:
    """Everything the engine publishes for one window."""
    n = len(records)
    naive = naive_counts(records, n_classes)
    out = {"n_items": n, "naive_counts": naive.round(4).tolist()}
    if reported == "slosh":
        n_hat, var = slosh_estimate(records, n_classes)
        out["var_design"] = var.round(6).tolist()
        if moments:
            var_model = model_variance(records, n_classes, moments)
            out["var_model"] = var_model.round(6).tolist()
            var = np.maximum(var, var_model)
        z = NormalDist().inv_cdf(0.5 + confidence / 2)
        half = z * np.sqrt(np.maximum(var, 0))
        out.update(
            counts=n_hat.round(4).tolist(),
            var=var.round(6).tolist(),
            ci_lo=(n_hat - half).round(4).tolist(),
            ci_hi=(n_hat + half).round(4).tolist(),
        )
        p = to_proportions(n_hat, n)
    else:
        out.update(counts=naive.tolist(), var=None, ci_lo=None, ci_hi=None)
        p = to_proportions(naive, n)
    out["proportions"] = p.round(6).tolist()
    out["top_label"] = int(np.argmax(p)) if n else None
    return out
