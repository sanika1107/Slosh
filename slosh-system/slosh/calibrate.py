"""Checks the set-up and measures what the controller and the workloads need.

  * Kafka is reachable.
  * Both model tiers answer with option letters and log-probabilities.
  * Throughput of each tier at its configured concurrency (items/s) and the work per item.
  * Accuracy of the proxy and both LLM tiers against the ground-truth labels (dataset labels, or
    human consensus labels for a recording; reported as null when too few items have one), and
    how often the small LLM agrees with the reference model.
  * A temperature for the small LLM's confidences, fitted to the reference labels.

The result is written to cache/calibration_<task>_<tier2>_<tier3>.json and is picked up
automatically by the engine and the replayer.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time

import aiohttp
import numpy as np

from .sources.base import client_ssl_context
from .config import add_common_args, calibration_path, load_config
from .kafka_utils import check_broker
from .llm import LLMClient
from .proxy import ProxyModel
from .tasks import get_task, load_eval_items, load_warmup_items


async def _measure(client: LLMClient, texts: list[str], concurrency: int):
    q: asyncio.Queue = asyncio.Queue()
    for i, t in enumerate(texts):
        q.put_nowait((i, t))
    results = [None] * len(texts)

    async def worker():
        while not q.empty():
            i, t = q.get_nowait()
            results[i] = await client.classify(t)

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results, time.perf_counter() - start


MIN_GT_PROXY, MIN_GT_TIER = 50, 20


def throughput_sample(pool: list) -> list:
    """Items used to measure throughput: pool[500:] as before; for pools shorter than 600 items
    the last 100 items (or the whole pool)."""
    return pool[500:] if len(pool) >= 600 else pool[-100:]


def _fit_temperature(results2, labels3) -> float:
    pairs = [(r.probs, y) for r, y in zip(results2, labels3) if r.ok and r.probs and y is not None and y >= 0]
    if len(pairs) < 10:
        return 1.0
    best_t, best_nll = 1.0, math.inf
    for t in np.exp(np.linspace(np.log(0.3), np.log(5.0), 40)):
        nll = 0.0
        for probs, y in pairs:
            w = np.power(np.clip(np.array(probs), 1e-12, 1.0), 1.0 / t)
            nll -= math.log(max(w[y] / w.sum(), 1e-12))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return round(best_t, 3)


async def calibrate(cfg: dict, n_items: int | None) -> dict:
    task = get_task(cfg)
    print(f"[calibrate] task={task.name}  tier2={cfg['models']['tier2']['model']}  "
          f"tier3={cfg['models']['tier3']['model']}")
    topics = await check_broker(cfg["kafka"]["bootstrap"])
    print(f"[calibrate] Kafka OK at {cfg['kafka']['bootstrap']} ({len(topics)} topics)")

    warm, pool = load_warmup_items(cfg), load_eval_items(cfg)
    proxy = ProxyModel(task.n_classes).fit(warm)
    test = [it for it in pool[:500] if it.label >= 0]
    if len(test) >= MIN_GT_PROXY:
        lab, conf = proxy.predict([it.text for it in test])
        gt = np.array([it.label for it in test])
        proxy_acc = round(float((lab == gt).mean()), 4)
        print(f"[calibrate] proxy accuracy {proxy_acc:.3f} on {len(test)} items "
              f"(mean confidence {conf.mean():.2f})")
    else:
        proxy_acc = None
        print(f"[calibrate] proxy accuracy: null (only {len(test)} of the first 500 pool items have a ground-truth "
              f"label; need {MIN_GT_PROXY}). Human labels are needed: python -m slosh.label, then "
              "python -m slosh.agreement")

    out: dict = {"task": task.name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "proxy_accuracy": proxy_acc}
    sample = throughput_sample(pool)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=client_ssl_context())) as session:
        res = {}
        for tier in (2, 3):
            tcfg = cfg["models"][f"tier{tier}"]
            conc = int(tcfg["concurrency"])
            n = n_items or max(8 * conc, 40)
            client = LLMClient(tcfg, task, session, temperature=1.0)
            await client.check()
            await _measure(client, [it.text for it in sample[:conc]], conc)  # warm-up
            results, elapsed = await _measure(client, [it.text for it in sample[:n]], conc)
            ok = [r for r in results if r.ok]
            thr = len(results) / elapsed
            lat = float(np.mean([r.latency for r in results]))
            scored = [r.label == it.label for r, it in zip(results, sample[:n]) if r.ok and it.label >= 0]
            acc = round(float(np.mean(scored)), 4) if len(scored) >= MIN_GT_TIER else None
            res[tier] = results
            out[f"tier{tier}"] = {
                "model": tcfg["model"], "concurrency": conc, "n": n, "throughput": round(thr, 4),
                "work_s": round(1.0 / thr, 5), "mean_latency_s": round(lat, 4),
                "accuracy": acc, "accuracy_n": len(scored), "failures": len(results) - len(ok),
            }
            acc_txt = f"{acc:.3f}" if acc is not None else (
                f"null (only {len(scored)} measured items have a ground-truth label; need {MIN_GT_TIER}; "
                "human labels are needed)")
            print(f"[calibrate] tier {tier} {tcfg['model']}: {thr:.2f} items/s at concurrency {conc} "
                  f"(latency {lat:.2f}s), accuracy {acc_txt}, failures {len(results) - len(ok)}")
        m = min(len(res[2]), len(res[3]))
        y3 = [r.label if r.ok else None for r in res[3][:m]]
        agree = float(np.mean([a.label == b for a, b in zip(res[2][:m], y3) if a.ok and b is not None]))
        temp = _fit_temperature(res[2][:m], y3)
        tau2 = float(cfg["policy"]["tau2"])
        defer = float(np.mean([(not r.ok) or r.conf < tau2 for r in res[2][:m]]))
    out["tier2"]["temperature"] = temp
    out["tier2_tier3_agreement"] = round(agree, 4)
    out["tier2_defer_rate_at_tau2"] = round(defer, 4)
    out["ref_capacity"] = out["tier3"]["throughput"]
    path = calibration_path(cfg)
    path.write_text(json.dumps(out, indent=2))
    print(f"[calibrate] small/reference agreement {agree:.3f}; small-LLM temperature {temp}; "
          f"deferral rate at tau2={tau2}: {defer:.2f}")
    print(f"[calibrate] reference capacity = {out['ref_capacity']:.2f} items/s. With the default workload "
          f"(base_rate 0.6, burst x4) the stream runs at {0.6 * out['ref_capacity']:.2f}/s and bursts to "
          f"{2.4 * out['ref_capacity']:.2f}/s.")
    print(f"[calibrate] written to {path}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Check the set-up and measure model throughput and accuracy.")
    add_common_args(ap)
    ap.add_argument("--items", type=int, default=None, help="items per tier for the throughput test")
    args = ap.parse_args(argv)
    asyncio.run(calibrate(load_config(args.config, args.overrides), args.items))


if __name__ == "__main__":
    main()
