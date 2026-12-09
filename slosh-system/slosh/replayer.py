"""Replays the evaluation pool into Kafka in real time, following the configured arrival process.

Each record carries the text, the dataset item id and the wall-clock time at which it was
produced (its event time). Ground-truth labels are never sent. When the schedule ends, an
end-of-stream marker is written to every partition.

For the recorded workload (an excerpt of a recording of a public stream) the replay starts on a
window boundary, so that every run of the same excerpt and speed puts the same items into the same
windows; schedule.json then also records the excerpt, the speed, start_epoch and the replay
fidelity (max_send_lag_s, the largest delay of a send behind its scheduled time).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time

from .config import add_common_args, load_calibration, load_config, run_dir, run_name, topic_name
from .kafka_utils import ensure_topic, make_producer
from .tasks import load_eval_items
from .workloads import build_schedule

LAG_WARN_S = 0.5


def _write_schedule(out, cfg: dict, sched, calib: dict, extra: dict) -> None:
    info = {
        "kind": cfg["workload"]["kind"], "base_rate": sched.base_rate, "peak_rate": sched.peak_rate,
        "segments": sched.segments, "n_items": int(len(sched.times)),
        "ref_capacity": calib.get("ref_capacity"),
    }
    info.update(sched.meta)
    info.update(extra)
    (out / "schedule.json").write_text(json.dumps(info, indent=2))


async def replay(cfg: dict, name: str, out, topic: str) -> int:
    items = load_eval_items(cfg)
    calib = load_calibration(cfg) or {}
    sched = build_schedule(cfg, items, calib.get("ref_capacity"), int(cfg["run"]["seed"]))
    by_id = {it.item_id: it for it in items}
    k = cfg["kafka"]
    recorded = cfg["workload"]["kind"] == "recorded"
    await ensure_topic(k["bootstrap"], topic, int(k["partitions"]))
    producer = make_producer(k["bootstrap"])
    await producer.start()
    n = len(sched.times)
    duration = sched.meta.get("duration_s", cfg["workload"]["duration_s"])
    what = (f"recorded excerpt {sched.meta.get('label')} of '{sched.meta.get('trace')}' at speed "
            f"{sched.meta.get('speed', 1.0):.3g}" if recorded else f"workload={cfg['workload']['kind']}")
    print(f"[replayer] {n} items over {float(duration):.0f}s, {what}, "
          f"base rate {sched.base_rate:.2f}/s, peak {sched.peak_rate:.2f}/s -> topic {topic}", flush=True)
    max_lag = 0.0
    try:
        parts = sorted(await producer.partitions_for(topic))
        if recorded:
            T = float(cfg["window"]["length_s"])
            start = math.ceil((time.time() + 1.0) / T) * T       # offset 0 on a window boundary (R-REP-1)
        else:
            start = time.time() + 1.0
        _write_schedule(out, cfg, sched, calib, {"start_epoch": start})
        next_report = 0.1
        for seq, (offset, item_id) in enumerate(zip(sched.times, sched.item_ids)):
            delay = start + float(offset) - time.time()
            if delay > 0:
                await asyncio.sleep(delay)
            it = by_id[int(item_id)]
            now = time.time()
            max_lag = max(max_lag, now - (start + float(offset)))
            await producer.send(topic, {"type": "item", "seq": seq, "item_id": it.item_id,
                                        "text": it.text, "event_ts": now}, key=str(seq).encode())
            if n and (seq + 1) / n >= next_report:
                print(f"[replayer] {seq + 1}/{n} sent ({time.time() - start:.0f}s)", flush=True)
                next_report += 0.1
        await producer.flush()
        for p in parts:
            await producer.send_and_wait(topic, {"type": "eos", "total": n, "partitions": len(parts)}, partition=p)
        _write_schedule(out, cfg, sched, calib, {"start_epoch": start, "max_send_lag_s": round(max_lag, 4)})
    finally:
        await producer.stop()
    if max_lag > LAG_WARN_S:
        print(f"[replayer] WARNING sends fell up to {max_lag:.2f}s behind schedule (> {LAG_WARN_S}s): the machine "
              "is overloaded, so the replayed arrival pattern is distorted", flush=True)
    print(f"[replayer] done (max send lag {max_lag * 1000:.0f} ms)", flush=True)
    return n


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Replay the evaluation pool into Kafka.")
    add_common_args(ap)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    name = run_name(cfg)
    asyncio.run(replay(cfg, name, run_dir(cfg, name), topic_name(cfg, name)))


if __name__ == "__main__":
    main()
