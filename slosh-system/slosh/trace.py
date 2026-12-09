"""Recordings of public streams ("traces") and the tool that inspects them.

A trace is data/traces/<name>.jsonl (one sanitised item per line, in arrival order) plus
<name>.meta.json written by `python -m slosh.capture` (see the build specification, Section 4).

    python -m slosh.trace summary bsky-eval [--excerpt-length-s 600]
    python -m slosh.trace sample  bsky-eval [-n 20] [--seed 1]
    python -m slosh.trace verify  bsky-eval
    python -m slosh.trace overlap bsky-warm bsky-eval
    python -m slosh.trace table   bsky-warm bsky-eval        # data table for the paper (from meta files)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import re
import sys
import textwrap
import warnings
from dataclasses import dataclass

import numpy as np

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class TraceWarning(UserWarning):
    """A recoverable problem with a trace file (truncated line, missing meta, hash mismatch)."""


@dataclass(frozen=True)
class TraceItem:
    id: int
    ts: float
    src_ts: float | None
    text: str
    lang: str | None


def check_name(name: str) -> str:
    if not NAME_RE.match(str(name)):
        raise ValueError(f"trace name {name!r} may contain only letters, digits, '-' and '_' (e.g. bsky-eval)")
    return str(name)


def file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_meta(directory: pathlib.Path, name: str) -> tuple[dict, str]:
    """The trace's meta data and where it came from ("final", "partial" or "missing")."""
    for suffix, kind in ((".meta.json", "final"), (".meta.json.partial", "partial")):
        p = directory / f"{name}{suffix}"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8")), kind
            except json.JSONDecodeError:
                warnings.warn(f"{p} is not valid JSON; ignoring it", TraceWarning, stacklevel=3)
    return {}, "missing"


class Trace:
    def __init__(self, name: str, items: list[TraceItem], meta: dict, directory: pathlib.Path | None = None,
                 meta_kind: str = "final"):
        self.name = name
        self.items = items
        self.meta = meta
        self.directory = directory
        self.meta_kind = meta_kind
        self.t0 = items[0].ts if items else float(meta.get("started_epoch") or 0.0)
        self._offsets = np.array([it.ts - self.t0 for it in items], dtype=float)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, directory: str | pathlib.Path, name: str) -> "Trace":
        d = pathlib.Path(directory)
        check_name(name)
        path = d / f"{name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"recording {path} not found; record it with: python -m slosh.capture --source bluesky "
                f"--name {name} --duration-s <seconds> --keep-fraction <K> (or fix dataset.trace.dir)")
        raw = path.read_bytes()
        lines = raw.split(b"\n")
        if lines and lines[-1] == b"":
            lines.pop()
        items: list[TraceItem] = []
        truncated = False
        for k, line in enumerate(lines):
            try:
                r = json.loads(line.decode("utf-8"))
                item = TraceItem(int(r["id"]), float(r["ts"]),
                                 None if r.get("src_ts") is None else float(r["src_ts"]),
                                 str(r["text"]), r.get("lang"))
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError, ValueError):
                if k == len(lines) - 1:
                    truncated = True
                    break
                raise ValueError(f"{path}: line {k + 1} is not a valid trace record; the file is corrupted "
                                 f"(only a truncated last line is tolerated)") from None
            items.append(item)
        if truncated:
            warnings.warn(f"{path}: skipped a truncated last line (the capture was interrupted)", TraceWarning,
                          stacklevel=2)
        meta, kind = read_meta(d, name)
        if kind == "missing":
            warnings.warn(f"{d / (name + '.meta.json')} not found (nor .partial); using empty meta data",
                          TraceWarning, stacklevel=2)
        elif kind == "partial":
            warnings.warn(f"{name}: using {name}.meta.json.partial (the capture did not finish cleanly)",
                          TraceWarning, stacklevel=2)
        for k, it in enumerate(items):
            if it.id != k:
                warnings.warn(f"{path}: ids are not consecutive from 0 (line {k + 1} has id {it.id})",
                              TraceWarning, stacklevel=2)
                break
        for a, b in zip(items, items[1:]):
            if b.ts < a.ts - 1.0:
                raise ValueError(f"{path}: ts decreases by {a.ts - b.ts:.3f}s between ids {a.id} and {b.id}; "
                                 "a recording must be in arrival order")
        want = meta.get("file_sha256")
        if want and not truncated and hashlib.sha256(raw).hexdigest() != want:
            warnings.warn(f"{path}: SHA-256 differs from {name}.meta.json; the recording was modified after "
                          "capture (check it with: python -m slosh.trace verify " + name + ")", TraceWarning,
                          stacklevel=2)
        return cls(name, items, meta, d, kind)

    # ------------------------------------------------------------------ queries
    @property
    def duration_s(self) -> float:
        """Offset of the last item (0 for an empty trace)."""
        return float(self._offsets[-1]) if len(self._offsets) else 0.0

    def offset(self, item: TraceItem) -> float:
        return item.ts - self.t0

    def offsets(self) -> np.ndarray:
        return self._offsets.copy()

    def excerpt(self, start_s: float, end_s: float | None = None) -> list[TraceItem]:
        """Items with offset in [start_s, end_s) (to the end when end_s is None)."""
        lo = int(np.searchsorted(self._offsets, start_s, side="left"))
        hi = len(self.items) if end_s is None else int(np.searchsorted(self._offsets, end_s, side="left"))
        return self.items[lo:hi]

    def rate_profile(self, bin_s: float = 10.0, start_s: float = 0.0, end_s: float | None = None) -> np.ndarray:
        """Items per second in consecutive bins of bin_s seconds starting at start_s."""
        if end_s is None:
            if not len(self._offsets) or self.duration_s < start_s:
                return np.zeros(0)
            n_bins = int((self.duration_s - start_s) // bin_s) + 1
        else:
            n_bins = max(int(math.ceil((end_s - start_s) / bin_s)), 0)
        offs = self._offsets[(self._offsets >= start_s) & ((self._offsets < end_s) if end_s is not None else True)]
        idx = np.floor((offs - start_s) / bin_s).astype(int)
        idx = idx[(idx >= 0) & (idx < n_bins)]
        return np.bincount(idx, minlength=n_bins)[:n_bins] / float(bin_s)

    def gaps(self) -> list[tuple[float, float]]:
        """Recorded outages as (start, end) offsets from the first item."""
        return [(float(g["start_ts"]) - self.t0, float(g["end_ts"]) - self.t0) for g in self.meta.get("gaps", [])]

    def suggest_excerpts(self, length_s: float, gap_tolerance_s: float = 3.0) -> dict[str, tuple[float, float]]:
        """Three non-overlapping excerpts: surge (highest mean rate), typical (closest to the
        median), quiet (lowest). Windows slide in 60 s steps; windows overlapping a gap longer than
        gap_tolerance_s are skipped; ties break towards the earlier window."""
        long_gaps = [(a, b) for a, b in self.gaps() if b - a > gap_tolerance_s]
        cands: list[tuple[float, float]] = []      # (start, mean rate)
        s = 0.0
        while s + length_s <= self.duration_s + 1e-9:
            e = s + length_s
            if not any(a < e and b > s for a, b in long_gaps):
                n = int(np.searchsorted(self._offsets, e, side="left") - np.searchsorted(self._offsets, s, side="left"))
                cands.append((s, n / length_s))
            s += 60.0
        if not cands:
            return {}
        median = float(np.median([r for _, r in cands]))
        chosen: dict[str, tuple[float, float]] = {}

        def free(start: float) -> bool:
            return all(start + length_s <= a or b <= start for a, b in chosen.values())

        def pick(label: str, key) -> None:
            best = None
            for start, rate in cands:                     # in time order, so ties go to the earlier window
                if not free(start):
                    continue
                if best is None or key(rate) < key(best[1]):
                    best = (start, rate)
            if best is not None:
                chosen[label] = (best[0], best[0] + length_s)

        pick("surge", lambda r: -r)
        pick("typical", lambda r: abs(r - median))
        pick("quiet", lambda r: r)
        return chosen


def normalise_text(text: str) -> str:
    """Casefolded text with collapsed whitespace: the key for overlap and duplicate checks."""
    return " ".join(str(text).casefold().split())


def text_overlap(a: Trace, b: Trace) -> set[str]:
    return {normalise_text(it.text) for it in a.items} & {normalise_text(it.text) for it in b.items}


# ---------------------------------------------------------------------- summary helpers
def duplicate_flags(trace: Trace) -> np.ndarray:
    """True for items whose normalised text already occurred earlier in the trace."""
    seen: set[str] = set()
    out = np.zeros(len(trace.items), dtype=bool)
    for k, it in enumerate(trace.items):
        key = normalise_text(it.text)
        out[k] = key in seen
        seen.add(key)
    return out


def summary_stats(trace: Trace) -> dict:
    n = len(trace.items)
    dur = trace.duration_s
    mean = n / dur if dur > 0 else float("nan")
    prof = trace.rate_profile(10.0)
    peak = float(prof.max()) if len(prof) else 0.0
    dup = duplicate_flags(trace)
    return {"items": n, "duration_s": dur, "mean_rate": mean, "peak_10s": peak,
            "peak_to_mean": peak / mean if mean and mean > 0 else float("nan"),
            "duplicate_share": float(dup.mean()) if n else 0.0}


def summary_warnings(stats: dict) -> list[str]:
    """R-TRC-4 warnings for a summary."""
    out = []
    if not (stats["peak_to_mean"] >= 2):
        out.append(f"WARNING: peak-to-mean ratio of 10-second rates is {stats['peak_to_mean']:.2f} (< 2): the "
                   "recording contains no real surge; use time compression (workload.recorded.speed or "
                   "target_mean_rate, e.g. --excerpts stress=S-E@target:1.5) and report it as such")
    if stats["duplicate_share"] > 0.10:
        out.append(f"WARNING: {stats['duplicate_share']:.1%} of texts duplicate an earlier text (> 10%): spam "
                   "bursts can masquerade as surges; the report must say so")
    return out


def _fmt(x: float) -> str:
    return f"{x:g}"


def cmd_summary(trace: Trace, excerpt_len: float) -> int:
    st = summary_stats(trace)
    print(f"trace {trace.name}: {st['items']} items over {st['duration_s'] / 60:.1f} min "
          f"(source {trace.meta.get('source', '?')}, meta {trace.meta_kind})")
    print(f"mean rate {st['mean_rate']:.3f} items/s; peak 10-second rate {st['peak_10s']:.2f} items/s; "
          f"peak/mean {st['peak_to_mean']:.2f}; duplicate texts {st['duplicate_share']:.1%}")
    dup = duplicate_flags(trace)
    offs = trace.offsets()
    print("\n  5-min bin      items   items/s   x mean   dup share")
    nb = int(trace.duration_s // 300) + 1 if len(offs) else 0
    for b in range(nb):
        m = (offs >= b * 300) & (offs < (b + 1) * 300)
        cnt = int(m.sum())
        rate = cnt / 300.0
        share = float(dup[m].mean()) if cnt else 0.0
        ratio = rate / st["mean_rate"] if st["mean_rate"] and st["mean_rate"] > 0 else float("nan")
        print(f"  {b * 300:>6.0f}-{(b + 1) * 300:<6.0f} {cnt:>7d} {rate:>9.3f} {ratio:>8.2f} {share:>10.1%}")
    gaps = trace.gaps()
    print(f"\ngaps: {len(gaps)}" + "".join(f"\n  {a:.1f}s - {b:.1f}s ({b - a:.1f}s)" for a, b in gaps))
    ex = trace.suggest_excerpts(excerpt_len)
    print(f"\nsuggested {excerpt_len:g}-second excerpts (mean rate):")
    for label, (s, e) in ex.items():
        n = len(trace.excerpt(s, e))
        print(f"  {label:<8} {_fmt(s)}-{_fmt(e)}  {n / excerpt_len:.3f} items/s")
    if ex:
        print("\npaste into slosh.experiment:\n  --excerpts " +
              " ".join(f"{label}={_fmt(s)}-{_fmt(e)}" for label, (s, e) in ex.items()))
    else:
        print("  none: the recording is shorter than one excerpt (or every window overlaps a gap)")
    for w in summary_warnings(st):
        print(w)
    return 0


def cmd_sample(trace: Trace, n: int, seed: int) -> int:
    rng = random.Random(seed)
    for it in sorted(rng.sample(trace.items, min(n, len(trace.items))), key=lambda x: x.id):
        print(f"[{it.id}] " + textwrap.shorten(it.text, 300))
    return 0


def cmd_verify(directory: pathlib.Path, name: str) -> int:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trace = Trace.load(directory, name)
    problems = [str(w.message) for w in caught]
    want = trace.meta.get("file_sha256")
    got = file_sha256(directory / f"{name}.jsonl")
    if not want:
        problems.append("meta has no file_sha256 (capture did not finish cleanly)")
    elif want != got and not any("SHA-256" in p for p in problems):
        problems.append(f"SHA-256 mismatch: meta {want[:12]}..., file {got[:12]}...")
    counts = trace.meta.get("counts") or {}
    pending = int(trace.meta.get("pending") or 0)          # partial meta: events still queued when written
    if counts and counts.get("seen") != counts.get("kept", 0) + sum((counts.get("dropped") or {}).values()) + pending:
        problems.append("meta counts violate seen = kept + sum(dropped)")
    if counts and counts.get("kept") not in (None, len(trace.items)):
        problems.append(f"meta says {counts.get('kept')} items kept but the file has {len(trace.items)}")
    print(f"{name}: {len(trace.items)} items, sha256 {got}")
    for p in problems:
        print("PROBLEM: " + p)
    print("no problems" if not problems else f"{len(problems)} problem(s)")
    return 0 if not problems else 1


def cmd_table(directory: pathlib.Path, names: list[str]) -> int:
    print("trace,source,started_epoch,duration_s,kept,mean_per_s,peak_10s_per_s,peak_to_mean,gaps,gap_s,keep_fraction")
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = Trace.load(directory, name)
        st = summary_stats(t)
        gaps = t.gaps()
        kf = (t.meta.get("sampler") or {}).get("keep_fraction")
        print(f"{name},{t.meta.get('source')},{t.meta.get('started_epoch')},{st['duration_s']:.1f},{st['items']},"
              f"{st['mean_rate']:.4f},{st['peak_10s']:.2f},{st['peak_to_mean']:.2f},{len(gaps)},"
              f"{sum(b - a for a, b in gaps):.1f},{kf}")
    return 0


def main(argv: list[str] | None = None) -> None:
    from .config import add_common_args, load_config, resolve

    ap = argparse.ArgumentParser(description="Inspect recordings of public streams.")
    add_common_args(ap)
    ap.add_argument("--dir", default=None, help="trace folder (default: dataset.trace.dir)")
    # the same options are accepted after the subcommand too (e.g. `summary bsky-eval --config X`)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", action="append", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    common.add_argument("--set", action="append", dest="overrides", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    common.add_argument("--dir", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("summary", help="rates, bins, gaps and suggested excerpts", parents=[common])
    p.add_argument("name")
    p.add_argument("--excerpt-length-s", type=float, default=600.0)
    p = sub.add_parser("sample", help="print random sanitised texts for a check by eye", parents=[common])
    p.add_argument("name")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("verify", help="recompute the SHA-256 and check the file", parents=[common])
    p.add_argument("name")
    p = sub.add_parser("overlap", help="number of normalised texts two traces share", parents=[common])
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("table", help="data table of recordings (CSV) from their meta files", parents=[common])
    p.add_argument("names", nargs="+")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides, check_files=False)
    d = resolve(args.dir or cfg["dataset"]["trace"]["dir"])
    try:
        if args.cmd == "summary":
            code = cmd_summary(Trace.load(d, args.name), args.excerpt_length_s)
        elif args.cmd == "sample":
            code = cmd_sample(Trace.load(d, args.name), args.n, args.seed)
        elif args.cmd == "verify":
            code = cmd_verify(d, args.name)
        elif args.cmd == "overlap":
            n = len(text_overlap(Trace.load(d, args.a), Trace.load(d, args.b)))
            print(f"{args.a} and {args.b} share {n} normalised texts")
            code = 0
        else:
            code = cmd_table(d, args.names)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
