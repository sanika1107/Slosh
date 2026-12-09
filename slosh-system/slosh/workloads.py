"""Arrival processes for the replayer (Section 8.6, scenarios S1-S5), plus `recorded`.

A schedule is a list of arrival offsets (seconds from the start of the run) and the
evaluation-pool item replayed at each arrival. Schedules depend only on the
configuration and run.seed, so every policy sees exactly the same stream.

`recorded` replays an excerpt of a recording of a public stream (dataset.source=trace) with
each text at its original relative arrival time, optionally time-compressed. It ignores the
seed: every seed and every policy sees the identical stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import math

import numpy as np

from .config import resolve
from .tasks import Item


@dataclass
class Schedule:
    times: np.ndarray
    item_ids: np.ndarray
    segments: list[tuple[float, float, float, str]] = field(default_factory=list)  # (start, end, rate, tag)
    base_rate: float = 0.0
    meta: dict = field(default_factory=dict)        # extra facts written to schedule.json (recorded workload)

    @property
    def peak_rate(self) -> float:
        return max((s[2] for s in self.segments), default=self.base_rate)


def base_rate(cfg: dict, ref_capacity: float | None) -> float:
    w = cfg["workload"]
    if w["rate_unit"] == "ref_capacity":
        if not ref_capacity:
            raise RuntimeError(
                "workload.rate_unit=ref_capacity needs the reference throughput: run "
                "`python -m slosh.calibrate` first, or use --set workload.rate_unit=items_per_s"
            )
        return float(w["base_rate"]) * ref_capacity
    return float(w["base_rate"])


def _segments(cfg: dict, rate: float, rng: np.random.Generator) -> list[tuple[float, float, float, str]]:
    w = cfg["workload"]
    dur = float(w["duration_s"])
    kind = w["kind"]
    if kind == "steady":
        return [(0.0, dur, rate, "normal")]
    if kind == "step":
        at = min(float(w["step"]["at_s"]), dur)
        return [(0.0, at, rate, "normal"), (at, dur, rate * w["step"]["factor"], "burst")]
    if kind == "flash":
        f = w["flash"]
        at, end = min(float(f["at_s"]), dur), min(float(f["at_s"]) + float(f["duration_s"]), dur)
        segs = [(0.0, at, rate, "normal"), (at, end, rate * f["factor"], "flash")]
        if end < dur:
            segs.append((end, dur, rate, "normal"))
        return segs
    if kind == "mmpp":
        m = w["mmpp"]
        segs, t, burst = [], 0.0, False
        while t < dur:
            mean = m["mean_burst_s"] if burst else m["mean_normal_s"]
            length = float(rng.exponential(mean))
            end = min(t + length, dur)
            segs.append((t, end, rate * (m["burst_factor"] if burst else 1.0), "burst" if burst else "normal"))
            t, burst = end, not burst
        return segs
    raise ValueError(kind)


def _poisson(start: float, end: float, rate: float, rng: np.random.Generator) -> np.ndarray:
    if rate <= 0 or end <= start:
        return np.empty(0)
    n = rng.poisson(rate * (end - start))
    return np.sort(rng.uniform(start, end, size=n))


def _trace_times(cfg: dict, rate: float) -> np.ndarray:
    """Arrival offsets from a public trace (Azure LLM inference or BurstGPT), rescaled to `rate`."""
    import pandas as pd

    t = cfg["workload"]["trace"]
    if not t["path"]:
        raise ValueError("workload.trace.path is required for workload.kind=trace")
    df = pd.read_csv(resolve(t["path"]))
    col = df[t["column"]]
    if np.issubdtype(col.dtype, np.number):
        secs = col.to_numpy(dtype=float)
    else:
        secs = pd.to_datetime(col).astype("int64").to_numpy() / 1e9
    secs = np.sort(secs - secs.min())
    observed = (len(secs) - 1) / max(secs[-1], 1e-9)
    scaled = secs * (observed / rate)
    return scaled[scaled < float(cfg["workload"]["duration_s"])]


RECORDED_BIN_S = 10.0


def recorded_schedule(cfg: dict, items: list[Item], ref_capacity: float | None) -> Schedule:
    """The excerpt [start_s, end_s) of the evaluation recording at its original relative arrival
    times divided by the speed (R-WLD-2..6). A pure function of the recording, the excerpt, the
    speed or target rate and ref_capacity; no random numbers."""
    import warnings

    from .tasks import require_trace, trace_dir
    from .trace import Trace

    require_trace(cfg)
    w, r = cfg["workload"], cfg["workload"]["recorded"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trace = Trace.load(trace_dir(cfg), cfg["dataset"]["trace"]["eval"])
    start = float(r["start_s"])
    end = None if r["end_s"] is None else float(r["end_s"])
    excerpt = trace.excerpt(start, end)
    if not excerpt:
        raise ValueError(f"the excerpt {start:g}-{'end' if end is None else f'{end:g}'} of recording "
                         f"'{trace.name}' contains no items (the recording lasts {trace.duration_s:.0f} s); "
                         "choose excerpts with: python -m slosh.trace summary " + trace.name)
    pool = {it.item_id for it in items}
    missing = [it.id for it in excerpt if it.id not in pool]
    if missing:
        raise ValueError(f"item {missing[0]} of recording '{trace.name}' (and {len(missing) - 1} more) is not in the "
                         "evaluation pool: the pool and the recording disagree (check dataset.trace.max_items and "
                         "that dataset.trace.eval names this recording)")
    span = (end if end is not None else trace.duration_s) - start
    span = max(span, 1e-9)
    observed = len(excerpt) / span
    speed = float(r["speed"])
    target = r["target_mean_rate"]
    if target is not None:
        if speed != 1.0:
            raise ValueError("set either workload.recorded.speed or workload.recorded.target_mean_rate, not both")
        if w["rate_unit"] == "ref_capacity":
            if not ref_capacity:
                raise RuntimeError(
                    "workload.recorded.target_mean_rate is in multiples of the reference throughput "
                    "(workload.rate_unit=ref_capacity), which needs a calibration: run `python -m slosh.calibrate` "
                    "first, or use --set workload.rate_unit=items_per_s")
            goal = float(target) * float(ref_capacity)
        else:
            goal = float(target)
        speed = goal / observed
    if speed <= 0:
        raise ValueError("workload.recorded.speed must be > 0")
    times = np.array([(trace.offset(it) - start) / speed for it in excerpt], dtype=float)
    ids = np.array([it.id for it in excerpt], dtype=np.int64)
    duration = span / speed
    n_bins = max(int(math.ceil(duration / RECORDED_BIN_S - 1e-9)), 1)
    counts = np.bincount(np.minimum((times // RECORDED_BIN_S).astype(int), n_bins - 1), minlength=n_bins)
    segs = [(k * RECORDED_BIN_S, min((k + 1) * RECORDED_BIN_S, duration), float(c) / RECORDED_BIN_S, "recorded")
            for k, c in enumerate(counts)]
    mean = len(excerpt) / duration
    peak = max(s[2] for s in segs)
    label = r["label"] or f"recorded_{start:g}-{'end' if end is None else f'{end:g}'}"
    meta = {"trace": trace.name, "start_s": start, "end_s": end, "speed": speed, "label": label,
            "duration_s": duration, "mean_rate": mean, "peak_rate_10s": peak}
    return Schedule(times=times, item_ids=ids, segments=segs, base_rate=mean, meta=meta)


def build_schedule(cfg: dict, items: list[Item], ref_capacity: float | None, seed: int) -> Schedule:
    if cfg["workload"]["kind"] == "recorded":
        return recorded_schedule(cfg, items, ref_capacity)      # never calls base_rate unless it needs it
    rng = np.random.default_rng(seed)
    rate = base_rate(cfg, ref_capacity)
    w = cfg["workload"]
    if w["kind"] == "trace":
        times = _trace_times(cfg, rate)
        segs = [(0.0, float(w["duration_s"]), rate, "trace")]
        flash = None
    else:
        segs = _segments(cfg, rate, rng)
        times = np.concatenate([_poisson(s, e, r, rng) for s, e, r, _ in segs]) if segs else np.empty(0)
        flash = next(((s, e) for s, e, _, tagname in segs if tagname == "flash"), None)

    # Items are replayed in pool order; during a flash crowd most items come from one class.
    order = [it.item_id for it in items]
    by_class: dict[int, list[int]] = {}
    for it in items:
        by_class.setdefault(it.label, []).append(it.item_id)
    hot = int(w["flash"]["class"]) if flash else None
    others = [it.item_id for it in items if it.label != hot] if flash else []
    ptr = {"all": 0, "hot": 0, "other": 0}
    ids = np.empty(len(times), dtype=np.int64)
    for k, t in enumerate(times):
        if flash and flash[0] <= t < flash[1] and by_class.get(hot):
            if rng.random() < float(w["flash"]["class_share"]):
                pool, key = by_class[hot], "hot"
            else:
                pool, key = others, "other"
        else:
            pool, key = order, "all"
        ids[k] = pool[ptr[key] % len(pool)]
        ptr[key] += 1
    return Schedule(times=times, item_ids=ids, segments=segs, base_rate=rate)
