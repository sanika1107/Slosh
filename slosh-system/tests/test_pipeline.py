"""Filters, sampler and de-duplication (R-SAN-3, R-SAN-4, R-SRC-1, R-SRC-2, R-DATA-4)."""
from __future__ import annotations

import os
import random
import subprocess
import sys

import pytest

from slosh.sources.base import Counters, RawEvent
from slosh.sources.pipeline import Pipeline, key_hash, sample_u

CAP = {"source": "bluesky", "langs": ["en"], "accept_missing_lang": False, "min_chars": 20, "min_words": 3,
       "exclude_replies": True, "keep_fraction": 1.0, "dedupe_window": 1000}
GOOD = "The local team won the final match tonight"


def make(cap=None, sample=True):
    c = Counters()
    return Pipeline({**CAP, **(cap or {})}, 500, c, sample=sample), c


def ev(text=GOOD, lang="en", key="did:plc:a/1", reply=False):
    return RawEvent(text=text, lang=lang, src_ts=1.0, key=key, is_reply=reply)


@pytest.mark.parametrize("event,cap,reason", [
    (ev(text="   "), None, "no_text"),
    (ev(lang="de"), None, "lang"),
    (ev(lang=None), None, "lang_missing"),
    (ev(reply=True), None, "reply"),
    (ev(text="short one two"), None, "too_short"),
    (ev(text="<url> https://a.b/c 🎉🎉🎉🎉🎉🎉🎉🎉 12345"), None, "too_few_words"),
    (ev(key="k-sampled"), {"keep_fraction": 1e-12}, "sampled_out"),
])
def test_each_reason_fires_alone(event, cap, reason):
    """R-SAN-3: each filter reason fires for a crafted event and only that counter increments."""
    p, c = make(cap)
    c.seen += 1
    assert p.accept(event) is None
    assert dict(c.dropped) == {reason: 1}
    assert c.kept == 0 and c.balanced()


def test_duplicate_reason():
    """R-SRC-2: the second event with the same key is a duplicate."""
    p, c = make()
    c.seen += 2
    assert p.accept(ev()) == GOOD
    assert p.accept(ev()) is None
    assert dict(c.dropped) == {"duplicate": 1} and c.kept == 1 and c.balanced()


def test_filter_order():
    """R-SAN-3: an event failing several filters is counted by the first one in order."""
    p, c = make()
    p.accept(ev(text="  ", lang="de", reply=True))
    p.accept(ev(text="tiny", lang="de", reply=True))
    p.accept(ev(text="tiny", lang="en", reply=True))
    p.accept(ev(text="tiny", lang=None))
    assert c.dropped == {"no_text": 1, "lang": 1, "reply": 1, "lang_missing": 1}


def test_language_primary_subtag_and_missing_accepted():
    """R-BSKY-2 language matching uses the primary subtag; accept_missing_lang keeps untagged posts."""
    p, c = make()
    assert p.accept(ev(lang="en-US", key="a")) == GOOD
    assert p.accept(ev(lang="EN-gb", key="b")) == GOOD
    p2, _ = make({"accept_missing_lang": True})
    assert p2.accept(ev(lang=None, key="c")) == GOOD


def test_invariant_after_10000_random_events():
    """R-DATA-4: seen == kept + sum(dropped) after every call."""
    rng = random.Random(3)
    p, c = make({"keep_fraction": 0.3, "dedupe_window": 50})
    texts = [GOOD, "", "tiny", "<url> <url>", "a b c d e f g h i j k l m n o p", "Another long sentence about science"]
    for i in range(10000):
        c.seen += 1
        p.accept(ev(text=rng.choice(texts), lang=rng.choice(["en", "de", None, "en-AU"]),
                    key=f"k{rng.randrange(3000)}", reply=rng.random() < 0.1))
        assert c.balanced()
    assert c.kept > 0 and c.dropped["duplicate"] > 0 and c.dropped["sampled_out"] > 0


def test_sampler_is_deterministic_across_processes():
    """R-SAN-4: blake2b, not Python's randomised hash()."""
    keys = [f"did:plc:{i:024d}/3k{i}" for i in range(50)]
    here = [sample_u(k) for k in keys]
    code = ("import json,sys; from slosh.sources.pipeline import sample_u; "
            "print(json.dumps([sample_u(k) for k in json.loads(sys.argv[1])]))")
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for seed in ("1", "12345"):
        out = subprocess.run([sys.executable, "-c", code, json.dumps(keys)], capture_output=True, text=True,
                             cwd=root, env={**os.environ, "PYTHONHASHSEED": seed}, check=True)
        assert json.loads(out.stdout) == here
    assert key_hash("x") == int.from_bytes(__import__("hashlib").blake2b(b"x", digest_size=8).digest(), "big")


KEYS = [f"did:plc:{i:024d}/{i:013d}" for i in range(100_000)]   # fixed, distinct, did/rkey-shaped


@pytest.mark.parametrize("fraction", [0.01, 0.1, 0.5])
def test_kept_fraction_matches_target(fraction):
    """R-SAN-4: kept fraction within +-5% relative of the target on 100,000 distinct keys.

    Note: at fraction 0.01 the tolerance (+-50 of 1,000 expected) is about 1.6 binomial standard
    deviations, so the check depends on the fixed key set; see docs/deviations.md."""
    assert len(set(KEYS)) == len(KEYS)
    kept = sum(sample_u(k) < fraction for k in KEYS)
    assert abs(kept / len(KEYS) - fraction) <= 0.05 * fraction


def test_dedupe_window_is_bounded():
    """R-SRC-2: only the last dedupe_window kept keys are remembered."""
    p, c = make({"dedupe_window": 3})
    for k in "abcd":
        assert p.accept(ev(key=k)) == GOOD
    assert len(p._recent) == 3
    assert p.accept(ev(key="a")) == GOOD          # evicted, so no longer a duplicate
    assert p.accept(ev(key="d")) is None          # still remembered
    assert c.dropped["duplicate"] == 1


def test_duplicates_only_after_other_filters():
    """R-SRC-2: an event rejected by an earlier filter does not enter the de-duplication memory."""
    p, c = make()
    assert p.accept(ev(key="z", lang="de")) is None
    assert p.accept(ev(key="z")) == GOOD
    assert c.dropped == {"lang": 1}


def test_probe_mode_needs_no_fraction_and_keeps_everything():
    """R-CAP-7: probing disables sampling."""
    c = Counters()
    p = Pipeline({**CAP, "keep_fraction": None}, 500, c, sample=False)
    assert all(p.accept(ev(key=str(i))) == GOOD for i in range(100))
    with pytest.raises(ValueError, match="--probe"):
        Pipeline({**CAP, "keep_fraction": None}, 500, Counters())
