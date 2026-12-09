"""Trace library and tool (R-TRC-1..4, R-DATA-3)."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from slosh.trace import (Trace, cmd_summary, normalise_text, summary_stats, summary_warnings,
                         text_overlap)
from tests.fakes import write_trace


def load_quiet(d, name):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = Trace.load(d, name)
    return t, [str(x.message) for x in w]


def test_truncated_last_line_skipped_with_warning(tmp_path):
    """R-DATA-3: a truncated final line is skipped with one warning."""
    p = write_trace(tmp_path, "tr", [0, 1, 2], meta="partial")
    with open(p, "a", encoding="utf-8") as fh:
        fh.write('{"id": 3, "ts": 17900')
    t, w = load_quiet(tmp_path, "tr")
    assert sum("truncated" in m for m in w) == 1
    assert [it.id for it in t.items] == [0, 1, 2]


def test_corrupted_middle_line_raises(tmp_path):
    p = write_trace(tmp_path, "bad", [0, 1, 2], meta="none")
    lines = p.read_text().splitlines()
    lines[1] = "{broken"
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="line 2"):
        load_quiet(tmp_path, "bad")


def test_meta_fallbacks(tmp_path):
    """R-TRC-1: .meta.json, else .meta.json.partial, else empty meta with a warning."""
    write_trace(tmp_path, "a", [0, 1], meta="final")
    write_trace(tmp_path, "b", [0, 1], meta="partial")
    write_trace(tmp_path, "c", [0, 1], meta="none")
    ta, wa = load_quiet(tmp_path, "a")
    tb, wb = load_quiet(tmp_path, "b")
    tc, wc = load_quiet(tmp_path, "c")
    assert ta.meta_kind == "final" and not wa
    assert tb.meta_kind == "partial" and tb.meta["name"] == "b" and any("partial" in m for m in wb)
    assert tc.meta_kind == "missing" and tc.meta == {} and any("not found" in m for m in wc)


def test_non_consecutive_ids_warn_and_decreasing_ts_raise(tmp_path):
    """R-TRC-1."""
    p = write_trace(tmp_path, "ids", [0, 1, 2], meta="none")
    recs = [json.loads(x) for x in p.read_text().splitlines()]
    recs[2]["id"] = 7
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    _, w = load_quiet(tmp_path, "ids")
    assert any("consecutive" in m for m in w)
    recs[2]["id"] = 2
    recs[2]["ts"] = recs[1]["ts"] - 0.5               # small step back: tolerated
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    load_quiet(tmp_path, "ids")
    recs[2]["ts"] = recs[1]["ts"] - 1.5               # more than one second back: error
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    with pytest.raises(ValueError, match="decreases"):
        load_quiet(tmp_path, "ids")


def test_hash_mismatch_warns(tmp_path):
    p = write_trace(tmp_path, "h", [0, 1, 2])
    p.write_text(p.read_text().replace("item 1", "item X"))
    _, w = load_quiet(tmp_path, "h")
    assert any("SHA-256" in m for m in w)


def test_excerpt_half_open_and_offsets(tmp_path):
    """R-TRC-1 interface: excerpt(start, end) covers offsets in [start, end)."""
    write_trace(tmp_path, "e", [0, 5, 10, 15, 20])
    t, _ = load_quiet(tmp_path, "e")
    assert [it.id for it in t.excerpt(5, 15)] == [1, 2]
    assert [it.id for it in t.excerpt(5)] == [1, 2, 3, 4]
    assert [it.id for it in t.excerpt(0, 0)] == []
    assert t.offset(t.items[3]) == pytest.approx(15)
    assert t.duration_s == pytest.approx(20)


def test_rate_profile_hand_computed(tmp_path):
    write_trace(tmp_path, "r", [0, 1, 2, 9.9, 10, 25, 29.99, 30])
    t, _ = load_quiet(tmp_path, "r")
    assert np.allclose(t.rate_profile(10), [0.4, 0.1, 0.2, 0.1])
    assert np.allclose(t.rate_profile(10, start_s=10, end_s=30), [0.1, 0.2])
    assert np.allclose(t.rate_profile(5, start_s=0, end_s=10), [0.6, 0.2])


def _crafted(tmp_path, gaps=None):
    """60-minute trace: 1 item/s, except a surge (4/s) in minutes 20-29 and a lull (0.2/s) in 40-49."""
    offs = []
    for sec in range(3600):
        n = 4 if 1200 <= sec < 1800 else (1 if sec % 5 == 0 else 0) if 2400 <= sec < 3000 else 1
        offs += [sec + k / max(n, 1) for k in range(n)]
    write_trace(tmp_path, "c", offs, gaps=gaps)
    return load_quiet(tmp_path, "c")[0]


def test_suggest_excerpts_picks_surge_median_quiet(tmp_path):
    """R-TRC-2: surge = highest, typical = closest to median, quiet = lowest; non-overlapping;
    deterministic with ties to the earlier window."""
    t = _crafted(tmp_path)
    ex = t.suggest_excerpts(600)
    assert ex == t.suggest_excerpts(600)
    assert ex["surge"] == (1200.0, 1800.0)
    assert ex["quiet"] == (2400.0, 3000.0)
    assert ex["typical"] == (0.0, 600.0)              # rate 1/s = median; earliest tie
    spans = sorted(ex.values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_suggest_excerpts_skips_gaps(tmp_path):
    """R-TRC-2, D12: windows overlapping a gap longer than the tolerance are never chosen."""
    t = _crafted(tmp_path, gaps=[(1500, 1510), (2700, 2701)])
    ex = t.suggest_excerpts(600, gap_tolerance_s=3.0)
    for s, e in ex.values():
        assert not (s < 1510 and e > 1500)
    assert ex["quiet"] == (2400.0, 3000.0)            # the 1 s gap is below the tolerance
    assert t.gaps()[0] == pytest.approx((1500, 1510))


def test_text_overlap_ignores_case_and_whitespace(tmp_path):
    write_trace(tmp_path, "x", [0, 1, 2], texts=["Hello  World", "unique one", "Same TEXT"])
    write_trace(tmp_path, "y", [0, 1], texts=["hello world", " same   text "])
    a, _ = load_quiet(tmp_path, "x")
    b, _ = load_quiet(tmp_path, "y")
    assert text_overlap(a, b) == {"hello world", "same text"}
    assert normalise_text("  A\tB\nc ") == "a b c"


def test_summary_warnings(tmp_path, capsys):
    """R-TRC-4: flat recordings and duplicate-heavy recordings are flagged; R-TRC-3 output."""
    write_trace(tmp_path, "flat", [float(i) for i in range(1200)])
    flat, _ = load_quiet(tmp_path, "flat")
    w = summary_warnings(summary_stats(flat))
    assert any("peak-to-mean" in x for x in w) and not any("duplicate" in x for x in w)
    texts = ["the same spam sentence again"] * 300 + [f"distinct sentence {i}" for i in range(900)]
    write_trace(tmp_path, "spam", [float(i) for i in range(1200)], texts=texts)
    spam, _ = load_quiet(tmp_path, "spam")
    assert any("duplicate" in x for x in summary_warnings(summary_stats(spam)))
    surge = _crafted(tmp_path)
    assert summary_warnings(summary_stats(surge)) == []
    cmd_summary(surge, 600)
    out = capsys.readouterr().out
    assert "--excerpts surge=1200-1800 typical=0-600 quiet=2400-3000" in out
    assert "peak 10-second rate" in out and "gaps: 0" in out
