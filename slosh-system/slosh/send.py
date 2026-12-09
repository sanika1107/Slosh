"""Type your own text into a running SLOSH stream (useful for live demos).

Start an engine with no replayer, so it keeps running until you stop it:
    python -m slosh.engine --set run.name=live
In another terminal, send items to it (one per line; Ctrl+D to finish):
    python -m slosh.send --run live
    python -m slosh.send --run live "Apple shares jump after record iPhone sales"
Watch the window results arrive on the results topic:
    python -m slosh.tail
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time

from .config import add_common_args, load_config, topic_name
from .kafka_utils import make_producer


async def send(cfg: dict, run: str, texts: list[str]) -> None:
    topic = topic_name(cfg, run)
    producer = make_producer(cfg["kafka"]["bootstrap"])
    await producer.start()
    try:
        base = int(time.time() * 1000)

        async def one(i: int, text: str) -> None:
            await producer.send_and_wait(topic, {"type": "item", "seq": base + i, "item_id": -1,
                                                 "text": text, "event_ts": time.time()})
            print(f"sent to {topic}: {text[:80]}", flush=True)

        if texts:
            for i, t in enumerate(texts):
                await one(i, t)
        else:
            print(f"type one item per line for '{topic}' (Ctrl+D to finish)", flush=True)
            loop = asyncio.get_running_loop()
            i = 0
            while True:
                line = await loop.run_in_executor(None, sys.stdin.readline)
                if not line:
                    break
                if line.strip():
                    await one(i, line.strip())
                    i += 1
    finally:
        await producer.stop()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Send your own text items into a running SLOSH engine.")
    add_common_args(ap)
    ap.add_argument("--run", required=True, help="run name the engine was started with (run.name)")
    ap.add_argument("texts", nargs="*", help="items to send; reads stdin when omitted")
    args = ap.parse_args(argv)
    asyncio.run(send(load_config(args.config, args.overrides), args.run, args.texts))


if __name__ == "__main__":
    main()
