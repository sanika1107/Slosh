"""The recorded workload (R-WLD-1..6, I4)."""
from __future__ import annotations

import numpy as np
import pytest

from slosh.config import load_config
from slosh.tasks import load_eval_items
from slosh.trace import Trace
from slosh.workloads import build_schedule
from tests.fakes import trace_setup

# a bursty 300-second recording: an item at 0, nothing until 5 s, then 1 item/s with a 5 items/s
# surge in 100-140 s (offsets count from the first item)
OFFS = sorted([0.0] + [5.0 + i for i in range(295)] + [100.25 + k / 4 for k in range(159)])


def setup(tmp_path, *extra, rate_unit="items_per_s"):
    sets = trace_setup(tmp_path, eval_offsets=OFFS) + ["workload.kind=recorded", f"workload.rate_unit={rate_unit}",
                                                        *extra]
    cfg = load_config([], sets)
    return cfg, load_eval_items(cfg)


def test_pairing_text_at_replay_time_is_recorded_text(tmp_path):
    """R-WLD-2: every replayed text arrives at its recorded offset (minus start, over speed)."""
    cfg, items = setup(tmp_path, "workload.recorded.start_s=50", "workload.recorded.end_s=200",
                       "workload.recorded.speed=1.5")
    s = build_schedule(cfg, items, None, 1)
    trace = Trace.load(tmp_path / "traces", "evalA")
    by_id = {it.item_id: it.text for it in items}
    for t, i in zip(s.times, s.item_ids):
        rec = trace.items[int(i)]
        assert by_id[int(i)] == rec.text
        assert t == pytest.approx((trace.offset(rec) - 50) / 1.5)
    assert np.all(np.diff(s.times) >= 0) and s.times[0] == pytest.approx(0.0)   # 50 s is an item


def test_excerpt_bounds_and_quiet_start(tmp_path):
    """R-WLD-2: only offsets in [start, end); a quiet start of the excerpt is preserved."""
    cfg, items = setup(tmp_path, "workload.recorded.start_s=1", "workload.recorded.end_s=101")
    s = build_schedule(cfg, items, None, 1)
    assert s.times[0] == pytest.approx(4.0)                     # first item 4 s into the excerpt
    assert len(s.times) == sum(1 for o in OFFS if 1 <= o < 101)
    assert s.times.max() < 100
    assert s.meta["duration_s"] == pytest.approx(100.0) and s.meta["label"] == "recorded_1-101"


def test_speed_two_halves_offsets_doubles_rates(tmp_path):
    """R-WLD-3."""
    cfg1, items = setup(tmp_path, "workload.recorded.end_s=200")
    cfg2, _ = setup(tmp_path / "b", "workload.recorded.end_s=200", "workload.recorded.speed=2.0")
    s1, s2 = build_schedule(cfg1, items, None, 1), build_schedule(cfg2, items, None, 1)
    assert np.allclose(s2.times, s1.times / 2)
    assert s2.peak_rate == pytest.approx(2 * s1.peak_rate, rel=0.15)
    assert s2.base_rate == pytest.approx(2 * s1.base_rate)
    assert s2.meta["duration_s"] == pytest.approx(100.0)


@pytest.mark.parametrize("unit,target,ref,expect", [("items_per_s", 3.0, None, 3.0),
                                                    ("ref_capacity", 1.5, 2.0, 3.0)])
def test_target_mean_rate(tmp_path, unit, target, ref, expect):
    """R-WLD-3: target_mean_rate sets the speed so the excerpt's mean rate is the target."""
    cfg, items = setup(tmp_path, "workload.recorded.start_s=100", "workload.recorded.end_s=300",
                       f"workload.recorded.target_mean_rate={target}", rate_unit=unit)
    s = build_schedule(cfg, items, ref, 1)
    assert s.base_rate == pytest.approx(expect)
    assert len(s.times) / s.meta["duration_s"] == pytest.approx(expect)
    assert s.meta["speed"] == pytest.approx(expect / (sum(1 for o in OFFS if 100 <= o < 300) / 200))


def test_speed_and_target_together_is_an_error(tmp_path):
    """R-WLD-3, R-CFG-2."""
    with pytest.raises(ValueError, match="not both"):
        setup(tmp_path, "workload.recorded.speed=2.0", "workload.recorded.target_mean_rate=3")


def test_independent_of_seed_and_repeatable(tmp_path):
    """R-WLD-5, I4: identical output for seeds 1, 2, 3 and across calls (engine and replayer)."""
    cfg, items = setup(tmp_path, "workload.recorded.end_s=250")
    ref = build_schedule(cfg, items, None, 1)
    for seed in (1, 2, 3):
        cfg_again, items_again = setup(tmp_path, "workload.recorded.end_s=250")   # a separate process's view
        s = build_schedule(cfg_again, items_again, None, seed)
        assert np.array_equal(s.times, ref.times) and np.array_equal(s.item_ids, ref.item_ids)
        assert s.segments == ref.segments and s.peak_rate == ref.peak_rate and s.meta == ref.meta


def test_peak_rate_is_max_10s_bin(tmp_path):
    """R-WLD-4: segments are 10-second bins; peak_rate = maximum bin rate; base_rate = mean."""
    cfg, items = setup(tmp_path)
    s = build_schedule(cfg, items, None, 1)
    counts = np.bincount((s.times // 10).astype(int))
    assert s.peak_rate == pytest.approx(counts.max() / 10) == s.meta["peak_rate_10s"]
    assert all(seg[3] == "recorded" and seg[1] - seg[0] <= 10 + 1e-9 for seg in s.segments)
    assert [seg[0] for seg in s.segments] == [10.0 * k for k in range(len(s.segments))]
    assert s.base_rate == pytest.approx(len(s.times) / s.meta["duration_s"]) == s.meta["mean_rate"]


def test_works_without_calibration(tmp_path):
    """R-WLD-6: rate_unit ref_capacity without a calibration is fine unless a target is used."""
    cfg, items = setup(tmp_path, rate_unit="ref_capacity")
    assert len(build_schedule(cfg, items, None, 1).times) == len(OFFS)
    cfg, items = setup(tmp_path / "b", "workload.recorded.target_mean_rate=1.5", rate_unit="ref_capacity")
    with pytest.raises(RuntimeError, match="slosh.calibrate"):
        build_schedule(cfg, items, None, 1)


def test_missing_id_raises(tmp_path):
    """R-WLD-2: an excerpt item missing from the pool is a clear error."""
    cfg, items = setup(tmp_path)
    with pytest.raises(ValueError, match="pool and the recording disagree"):
        build_schedule(cfg, items[:-10], None, 1)


def test_engine_and_replayer_build_the_same_schedule(tmp_path, monkeypatch):
    """I4: the replayer's and the engine's calls agree (the engine derives V from peak_rate)."""
    from slosh import engine as engine_mod
    from slosh import replayer as replayer_mod

    cfg, items = setup(tmp_path, "workload.recorded.end_s=200")
    assert engine_mod.build_schedule is replayer_mod.build_schedule
    a = engine_mod.build_schedule(cfg, engine_mod.load_eval_items(cfg), None, int(cfg["run"]["seed"]))
    b = replayer_mod.build_schedule(cfg, replayer_mod.load_eval_items(cfg), None, int(cfg["run"]["seed"]))
    assert np.array_equal(a.times, b.times) and a.peak_rate == b.peak_rate
