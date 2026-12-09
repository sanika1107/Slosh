"""Behaviour of the drift-plus-penalty controller (proposal Section 8.3)."""
from __future__ import annotations

import yaml

from slosh.config import DEFAULT_CONFIG
from slosh.controller import Controller


def _ctrl(**overrides) -> Controller:
    p = yaml.safe_load(DEFAULT_CONFIG.read_text())["policy"]
    p.update(overrides)
    return Controller(p, n_classes=4, s2=0.05, s3=0.4, V=0.05)


def _mean_alpha(c: Controller) -> float:
    return sum(d.alpha for d in c.decisions) / len(c.decisions)


def _mean_pi(c: Controller) -> float:
    el = [d.pi for d in c.decisions if d.eligible]
    return sum(el) / len(el) if el else 1.0


def test_idle_system_checks_everything():
    c = _ctrl()
    c.step(backlog_s=0.0)
    # with no backlog inference is free: every stratum is fully checked
    assert all((d.eligible and d.pi == 1.0) or (not d.eligible and d.alpha == 1.0) for d in c.decisions)


def test_backlog_reduces_work_monotonically():
    c = _ctrl()
    work = []
    for b in (0.5, 2.0, 8.0, 32.0):
        c.step(backlog_s=b)
        work.append(_mean_pi(c) + _mean_alpha(c))
    assert all(a >= b for a, b in zip(work, work[1:])), work
    assert work[-1] < work[0]


def test_floors_respected_under_extreme_backlog():
    c = _ctrl()
    c.step(backlog_s=1e6)
    for d in c.decisions:
        assert d.alpha >= c.p["alpha"] - 1e-12
        if d.eligible:
            assert d.pi >= c.p["pi_min"] - 1e-12


def test_virtual_queue_tracks_guard_rate():
    c = _ctrl(epsilon=0.1)
    for _ in range(10):
        c.on_window_emitted(guard=True)
    assert c.Z > 5
    for _ in range(200):
        c.on_window_emitted(guard=False)
    assert c.Z == 0.0


def test_unreliable_stratum_gets_more_checks():
    c = _ctrl()
    good, bad = c.stratum(0, 0.97), c.stratum(1, 0.97)
    for _ in range(300):
        c.observe_reference(good, 0, 0, 1.0)      # proxy right
        c.observe_reference(bad, 1, 2, 1.0)       # proxy wrong
    c.step(backlog_s=4.0)
    work = lambda d: d.pi if d.eligible else d.alpha  # noqa: E731
    assert work(c.decisions[bad]) > work(c.decisions[good])
