"""A downstream consumer: prints window results from the results topic as they are published.

    python -m slosh.tail
    python -m slosh.tail --run live-20261121-101500      # only the results of one run
"""
from __future__ import annotations

import argparse
import asyncio
import time

from .config import add_common_args, load_config
from .kafka_utils import make_consumer


async def tail(cfg: dict, run: str | None = None) -> None:
    consumer = make_consumer(cfg["kafka"]["bootstrap"], cfg["kafka"]["results_topic"], f"tail-{time.time():.0f}",
                             offset_reset="latest")  # only results published from now on
    await consumer.start()
    print(f"listening on {cfg['kafka']['results_topic']} (Ctrl+C to stop)")
    try:
        async for msg in consumer:
            r = msg.value
            if run is not None and r.get("run") != run:
                continue
            shares = "  ".join(f"{name}={p:.2f}" for name, p in zip(r["labels"], r["proportions"]))
            when = time.strftime("%H:%M:%S", time.localtime(r["window_end"]))
            flag = " [guard]" if r.get("guard") else ""
            print(f"{r['run']} window ending {when}: {r['n_items']} items  {shares}  "
                  f"(+{r['emitted_at'] - r['window_end']:.1f}s){flag}", flush=True)
    finally:
        await consumer.stop()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Print window results from the results topic.")
    add_common_args(ap)
    ap.add_argument("--run", default=None, help="print only the results of this run (its run.name)")
    args = ap.parse_args(argv)
    try:
        asyncio.run(tail(load_config(args.config, args.overrides, check_files=False), args.run))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
