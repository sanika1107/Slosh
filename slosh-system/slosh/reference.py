"""Offline reference labels for evaluation.

Labels every item of the evaluation pool once with the reference (tier-3) model and caches
the result. The evaluator uses these labels to compute the true reference counts of every
window, so that each policy's window results can be scored. The online system never reads
this file. The run is resumable: rerunning it labels only what is missing.

For recordings of public streams (dataset.source=trace) there is one cache per recording,
cache/reference_<task>_<tier3 model>_<recording>.jsonl, because item ids restart at 0 in every
recording. `--pool warmup` labels the warm-up recording; its labels warm-start the proxy.

    python -m slosh.reference --config configs/live-bluesky.yaml --pool warmup --limit 1500
    python -m slosh.reference --config configs/live-bluesky.yaml --excerpt 3600-4200 --excerpt 9000-9600
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

import aiohttp

from .sources.base import client_ssl_context
from .config import add_common_args, cache_dir, load_config, tag
from .llm import LLMClient
from .tasks import get_task, load_eval_items, pool_tag


def reference_path(cfg: dict, pool: str = "eval"):
    base = f"reference_{cfg['dataset']['task']}_{tag(cfg['models']['tier3']['model'])}"
    ptag = pool_tag(cfg, pool)
    return cache_dir(cfg) / (f"{base}.jsonl" if ptag is None else f"{base}_{ptag}.jsonl")


def load_reference(cfg: dict, pool: str = "eval") -> dict[int, int]:
    path = reference_path(cfg, pool)
    out: dict[int, int] = {}
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue                       # a line cut short by a crash; it is relabelled
                if r.get("ok"):
                    out[int(r["item_id"])] = int(r["y"])
    return out


def parse_excerpt(text: str) -> tuple[float, float]:
    try:
        a, b = text.split("-", 1)
        start, end = float(a), float(b)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--excerpt expects START-END in seconds, e.g. 3600-4200, got {text!r}")
    if start < 0 or end <= start:
        raise argparse.ArgumentTypeError(f"--excerpt {text}: need 0 <= START < END")
    return start, end


def select_items(cfg: dict, pool: str, limit: int | None, excerpts: list[tuple[float, float]]):
    """The items to label and, for excerpts, {excerpt: ids} for the final report."""
    source = cfg["dataset"]["source"]
    if pool == "warmup":
        if source != "trace":
            raise SystemExit("--pool warmup is only for dataset.source=trace (labelled datasets warm-start the "
                             "proxy with their own labels)")
        if excerpts:
            raise SystemExit("--excerpt applies to the evaluation recording (--pool eval) only")
        from .tasks import trace_warmup_candidates

        return trace_warmup_candidates(cfg)[: limit or None], {}
    items = load_eval_items(cfg)
    if not excerpts:
        return items[: limit or None], {}
    if source != "trace":
        raise SystemExit("--excerpt needs dataset.source=trace (offsets are seconds in the evaluation recording)")
    from .tasks import _load_trace

    trace = _load_trace(cfg, "eval")
    offset = {it.id: trace.offset(it) for it in trace.items}
    groups = {ex: [it.item_id for it in items if ex[0] <= offset[it.item_id] < ex[1]] for ex in excerpts}
    wanted = set().union(*groups.values())
    chosen = [it for it in items if it.item_id in wanted]
    return chosen[: limit or None], groups


async def label_pool(cfg: dict, limit: int | None = None, pool: str = "eval",
                     excerpts: list[tuple[float, float]] | None = None) -> None:
    task = get_task(cfg)
    items, groups = select_items(cfg, pool, limit, excerpts or [])
    path = reference_path(cfg, pool)
    done = set(load_reference(cfg, pool))
    todo = [it for it in items if it.item_id not in done]
    print(f"[reference] pool={pool} cache={path.name}: {len(items)} items selected, "
          f"{len(items) - len(todo)} already labelled, {len(todo)} to go", flush=True)
    if todo:
        tier = cfg["models"]["tier3"]
        q: asyncio.Queue = asyncio.Queue()
        for it in todo:
            q.put_nowait(it)
        start = time.time()
        count = {"n": 0, "fail": 0}
        # a crash can leave a last line without its newline: start new lines on a fresh line
        if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
            with open(path, "a", encoding="utf-8") as fh:
                fh.write("\n")
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=client_ssl_context())) as session:
            client = LLMClient(tier, task, session, temperature=1.0)
            await client.check()
            with open(path, "a", encoding="utf-8") as fh:
                async def worker():
                    while not q.empty():
                        it = q.get_nowait()
                        res = await client.classify(it.text)
                        fh.write(json.dumps({"item_id": it.item_id, "y": res.label, "conf": round(res.conf, 4),
                                             "ok": res.ok}) + "\n")
                        fh.flush()
                        count["n"] += 1
                        count["fail"] += int(not res.ok)
                        if count["n"] % 50 == 0 or count["n"] == len(todo):
                            os.fsync(fh.fileno())
                            rate = count["n"] / (time.time() - start)
                            eta = (len(todo) - count["n"]) / max(rate, 1e-9)
                            print(f"[reference] {count['n']}/{len(todo)} done  {rate:.2f} items/s  "
                                  f"ETA {eta / 60:.1f} min", flush=True)

                await asyncio.gather(*(worker() for _ in range(int(tier["concurrency"]))))
        print(f"[reference] done, {count['fail']} failures (rerun the same command to retry them), cache: {path}")
    if groups:
        have = set(load_reference(cfg, pool))
        for (s, e), ids in groups.items():
            print(f"[reference] excerpt {s:g}-{e:g}: {len(ids)} items, {sum(i not in have for i in ids)} unlabelled")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Label a pool with the reference model (offline, for scoring).")
    add_common_args(ap)
    ap.add_argument("--pool", choices=("eval", "warmup"), default="eval",
                    help="eval: the evaluation pool (default); warmup: the warm-up recording (trace source)")
    ap.add_argument("--excerpt", action="append", default=[], type=parse_excerpt, metavar="START-END",
                    help="label only items whose offset in the evaluation recording lies in START-END (repeatable)")
    ap.add_argument("--limit", type=int, default=None, help="label only the first N items of the pool")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    asyncio.run(label_pool(cfg, args.limit, args.pool, args.excerpt))


if __name__ == "__main__":
    main()
