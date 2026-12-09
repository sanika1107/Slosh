"""Blind human labelling of a recording in the terminal.

    python -m slosh.label --trace bsky-eval --annotator amritesh -n 300 --seed 11 \\
        --excerpt 3600-4200 --excerpt 9000-9600

The first invocation for a recording draws the sample (n items, uniformly without replacement
from the given excerpts, or the whole recording) and stores it in <name>.human.sample.json; every
later invocation, by any annotator, labels exactly that sample. Each annotator sees the items in
their own order. Every decision is appended and fsynced at once to <name>.human.<annotator>.jsonl
(the last line for an item wins), so the session can be quit and resumed at any time.

The tool never shows a model's label, a proxy label or a confidence: it does not read them.
Keys: an option letter, s skip, u undo the last decision, ? guidelines, q save and quit.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import sys
import textwrap
import time
import warnings
from hashlib import blake2b
from typing import Callable, Iterable

from .config import ROOT, add_common_args, load_config, resolve
from .llm import LETTERS
from .tasks import TASKS, Task
from .trace import Trace, check_name

ANNOTATOR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
RESERVED = {"sample", "agreement"}
GUIDELINES = {"bluesky_topic": ROOT / "docs" / "labelling_guidelines.md",
              "wiki_edit_type": ROOT / "docs" / "labelling_guidelines_wiki_edit_type.md"}
CONTENT_WARNING = (
    "CONTENT WARNING: these are real public posts written by people who are not part of this study. Some may "
    "be offensive or distressing. You may skip any item (s) and stop at any time (q); your work is saved after "
    "every decision. Do not copy, share or look up the texts or their authors.")


def sample_path(d: pathlib.Path, name: str) -> pathlib.Path:
    return d / f"{name}.human.sample.json"


def annotator_path(d: pathlib.Path, name: str, annotator: str) -> pathlib.Path:
    return d / f"{name}.human.{annotator}.jsonl"


def check_annotator(annotator: str) -> str:
    if not ANNOTATOR_RE.match(annotator or "") or annotator in RESERVED:
        raise ValueError(f"--annotator {annotator!r}: use letters, digits, '-' or '_' (e.g. amritesh); "
                         f"{sorted(RESERVED)} are reserved")
    return annotator


def load_trace_quiet(d: pathlib.Path, name: str) -> Trace:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Trace.load(d, name)


def ensure_sample(d: pathlib.Path, name: str, trace: Trace, n: int, seed: int,
                  excerpts: list[tuple[float, float]], write: Callable[[str], None] = print) -> dict:
    """Read the sample of a recording, drawing and storing it on first use (R-LAB-1)."""
    path = sample_path(d, name)
    if path.exists():
        sample = json.loads(path.read_text(encoding="utf-8"))
        asked = (n, seed, [[float(s), float(e)] for s, e in excerpts])
        if asked != (sample["n"], sample["seed"], sample["excerpts"]):
            write(f"note: using the existing sample of {len(sample['ids'])} items in {path.name} "
                  f"(seed {sample['seed']}); -n, --seed and --excerpt are ignored")
        return sample
    if excerpts:
        cand = [it.id for it in trace.items if any(s <= trace.offset(it) < e for s, e in excerpts)]
    else:
        cand = [it.id for it in trace.items]
    if not cand:
        raise ValueError("no items of the recording lie in the given excerpts")
    rng = random.Random(seed)
    ids = sorted(rng.sample(cand, min(n, len(cand))))
    sample = {"seed": seed, "n": n, "excerpts": [[float(s), float(e)] for s, e in excerpts], "ids": ids}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(sample), encoding="utf-8")
    os.replace(tmp, path)
    write(f"drew a sample of {len(ids)} items (seed {seed}) into {path.name}; every annotator labels these")
    return sample


def read_decisions(path: pathlib.Path) -> list[dict]:
    out = []
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue           # a line cut short by a crash
    return out


def final_labels(decisions: Iterable[dict]) -> dict[int, int | None]:
    """The last line per id wins; None means skipped or undone."""
    out: dict[int, int | None] = {}
    for r in decisions:
        out[int(r["id"])] = r.get("label")
    return out


def presentation_order(ids: list[int], seed: int, annotator: str) -> list[int]:
    """A shuffle of the sample seeded with the sample seed plus a stable hash of the annotator."""
    h = int.from_bytes(blake2b(annotator.encode("utf-8"), digest_size=8).digest(), "big")
    order = list(ids)
    random.Random(seed + h).shuffle(order)
    return order


def guidelines_text(task: Task) -> str:
    path = GUIDELINES.get(task.name)
    if path and path.exists():
        return path.read_text(encoding="utf-8")
    return "No written guidelines for this task. Options:\n" + "\n".join(
        f"{LETTERS[i]}. {lab}" for i, lab in enumerate(task.labels))


class Session:
    def __init__(self, d: pathlib.Path, name: str, annotator: str, task: Task, sample: dict, texts: dict[int, str],
                 read: Callable[[str], str] = input, write: Callable[[str], None] = print,
                 clock: Callable[[], float] = time.time):
        self.d, self.name, self.annotator, self.task = d, name, check_annotator(annotator), task
        self.sample, self.texts = sample, texts
        self.read, self.write, self.clock = read, write, clock
        self.path = annotator_path(d, name, annotator)
        self.letters = LETTERS[: task.n_classes]

    def _append(self, item_id: int, label: int | None, undone: bool) -> None:
        rec = {"id": item_id, "label": label, "annotator": self.annotator, "labelled_at": round(self.clock(), 3),
               "undone": undone}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _ask(self, prompt: str) -> str:
        try:
            return self.read(prompt).strip()
        except EOFError:
            return "q"

    def run(self) -> dict:
        ids = list(self.sample["ids"])
        total = len(ids)
        decisions = read_decisions(self.path)
        final = final_labels(decisions)
        history = [int(r["id"]) for r in decisions if r.get("label") is not None and final.get(int(r["id"])) is not None]
        order = presentation_order(ids, int(self.sample["seed"]), self.annotator)
        queue = [i for i in order if final.get(i) is None]
        self.write(CONTENT_WARNING)
        self.write(f"annotator {self.annotator}, recording {self.name}, task {self.task.name}: "
                   f"{total - len(queue)} of {total} done, {len(queue)} to go")
        skipped: list[int] = []
        second_pass = False
        while True:
            if not queue:
                if skipped and not second_pass:
                    second_pass = True
                    queue, skipped = skipped, []
                    self.write(f"\n{len(queue)} skipped item(s) are offered once more (s skips them again)")
                    continue
                break
            item = queue[0]
            done = sum(1 for i in ids if final.get(i) is not None)
            self.write(f"\n[{done + 1}/{total}]")
            self.write(textwrap.fill(self.texts.get(item, ""), width=88, initial_indent="  ",
                                     subsequent_indent="  "))
            for k, lab in enumerate(self.task.labels):
                self.write(f"    {self.letters[k]}. {lab}")
            key = self._ask(f"label ({'/'.join(self.letters)}), s skip, u undo, ? guidelines, q quit: ")
            up = key.upper()
            if len(up) == 1 and up in self.letters:
                label = self.letters.index(up)
                self._append(item, label, False)
                final[item] = label
                history.append(item)
                queue.pop(0)
            elif key.lower() == "s":
                self._append(item, None, False)
                final[item] = None
                history.append(item)
                queue.pop(0)
                if not second_pass:
                    skipped.append(item)
            elif key.lower() == "u":
                if not history:
                    self.write("nothing to undo")
                    continue
                last = history.pop()                    # the last label or skip
                self._append(last, None, True)
                final[last] = None
                if last in skipped:
                    skipped.remove(last)
                if last in queue:
                    queue.remove(last)
                queue.insert(0, last)
                self.write("undone: the previous decision is cleared; label it again")
            elif key == "?":
                self.write(guidelines_text(self.task))
            elif key.lower() == "q":
                self.write("saved; run the same command to continue")
                break
            else:
                self.write(f"unknown key {key!r}")
        labelled = sum(1 for i in ids if final.get(i) is not None)
        self.write(f"{labelled} of {total} items labelled by {self.annotator} ({self.path.name})")
        return {"labelled": labelled, "total": total}


def pick_task(args_task: str | None, trace: Trace, cfg: dict) -> Task:
    """--task, else the recording's task_hint, else dataset.task of the configuration."""
    name = args_task or trace.meta.get("task_hint") or cfg["dataset"]["task"]
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; use --task with one of {tuple(TASKS)}")
    return TASKS[name]


def parse_excerpt(text: str) -> tuple[float, float]:
    from .reference import parse_excerpt as p

    return p(text)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Blind human labelling of a recording.")
    add_common_args(ap)
    ap.add_argument("--trace", required=True, help="recording name, e.g. bsky-eval")
    ap.add_argument("--annotator", required=True, help="your name, e.g. amritesh (letters, digits, - and _)")
    ap.add_argument("-n", type=int, default=300, help="sample size (first invocation only)")
    ap.add_argument("--seed", type=int, default=11, help="sample seed (first invocation only)")
    ap.add_argument("--excerpt", action="append", default=[], type=parse_excerpt, metavar="START-END",
                    help="draw the sample from these offsets of the recording (repeatable; first invocation only)")
    ap.add_argument("--task", default=None, help="task (default: the recording's task_hint)")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.overrides, check_files=False)
        d = resolve(cfg["dataset"]["trace"]["dir"])
        name = check_name(args.trace)
        check_annotator(args.annotator)
        trace = load_trace_quiet(d, name)
        task = pick_task(args.task, trace, cfg)
        sample = ensure_sample(d, name, trace, args.n, args.seed, args.excerpt)
        texts = {it.id: it.text for it in trace.items}
        Session(d, name, args.annotator, task, sample, texts).run()
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nsaved; run the same command to continue")


if __name__ == "__main__":
    main()
