"""Filters, sanitiser, deterministic hash sampler and reconnect de-duplication (R-SRC-1, R-SRC-2).

    pipe = Pipeline(cfg["capture"], cfg["dataset"]["max_chars"], counters)
    text = pipe.accept(raw_event)      # sanitised text if kept, else None

Filters run in the order of R-SAN-3 and every rejection increments exactly one counter:
no_text, lang, lang_missing, reply, too_short, too_few_words, sampled_out, duplicate.
(not_post is decided by the adapters, which see the raw message.) Sampling comes after every
content filter so that the pre-sampling pass rate can be measured with `capture --probe`.
"""
from __future__ import annotations

import collections
from hashlib import blake2b

from .base import Counters, RawEvent
from .sanitise import alphabetic_words, sanitise


def key_hash(key: str) -> int:
    """64-bit hash of a stable event identifier (stable across processes, unlike hash())."""
    return int.from_bytes(blake2b(key.encode("utf-8"), digest_size=8).digest(), "big")


def sample_u(key: str) -> float:
    """The sampler's uniform number in [0, 1) for an event key (R-SAN-4)."""
    return key_hash(key) / 2**64


class Pipeline:
    def __init__(self, cap_cfg: dict, max_chars: int, counters: Counters, sample: bool = True,
                 source: str | None = None):
        self.counters = counters
        self.max_chars = int(max_chars)
        self.source = source or str(cap_cfg.get("source", "bluesky"))
        self.langs = {str(x).lower().split("-")[0] for x in (cap_cfg.get("langs") or [])}
        self.accept_missing_lang = bool(cap_cfg.get("accept_missing_lang", False))
        self.exclude_replies = bool(cap_cfg.get("exclude_replies", False))
        self.min_chars = int(cap_cfg.get("min_chars", 1))
        self.min_words = int(cap_cfg.get("min_words", 0))
        self.sample = sample
        kf = cap_cfg.get("keep_fraction")
        if sample and kf is None:
            raise ValueError("capture.keep_fraction is required to record or publish; "
                             "choose it with: python -m slosh.capture --probe 60 --target-rate 1.5")
        self.keep_fraction = float(kf) if kf is not None else 1.0
        self.window = max(int(cap_cfg.get("dedupe_window", 200000)), 1)
        self._recent: collections.OrderedDict[int, None] = collections.OrderedDict()

    def accept(self, ev: RawEvent) -> str | None:
        c = self.counters
        if not ev.text or not ev.text.strip():
            c.drop("no_text")
            return None
        if ev.lang is None:
            if not self.accept_missing_lang:
                c.drop("lang_missing")
                return None
        elif str(ev.lang).lower().split("-")[0] not in self.langs:
            c.drop("lang")
            return None
        if self.exclude_replies and ev.is_reply:
            c.drop("reply")
            return None
        text = sanitise(ev.text, self.max_chars, self.source)
        if len(text) < self.min_chars:
            c.drop("too_short")
            return None
        if alphabetic_words(text) < self.min_words:
            c.drop("too_few_words")
            return None
        h = key_hash(ev.key)
        if self.sample and h / 2**64 >= self.keep_fraction:
            c.drop("sampled_out")
            return None
        if h in self._recent:
            c.drop("duplicate")
            return None
        self._recent[h] = None
        if len(self._recent) > self.window:
            self._recent.popitem(last=False)
        c.kept += 1
        return text
