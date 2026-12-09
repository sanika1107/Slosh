"""Reference labelling selection and cache handling (R-REF-1..3, R-DATA-7), and the calibration
rules for trace pools (R-CAL-1). No model is called here; A9/A10 run them on the real stack."""
from __future__ import annotations

import argparse
import json

import pytest

from slosh.calibrate import throughput_sample
from slosh.config import load_config
from slosh.reference import load_reference, parse_excerpt, reference_path, select_items
from tests.fakes import trace_setup


def test_parse_excerpt():
    """R-REF-1: --excerpt START-END."""
    assert parse_excerpt("3600-4200") == (3600.0, 4200.0)
    for bad in ("3600", "a-b", "10-5", "-5-10"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_excerpt(bad)


def test_select_items_with_excerpts_and_limit(tmp_path):
    """R-REF-3: with excerpts, the pool items whose trace offset lies in any excerpt; else pool[:limit]."""
    cfg = load_config([], trace_setup(tmp_path, n_eval=100, eval_offsets=[float(i) for i in range(100)]))
    items, groups = select_items(cfg, "eval", None, [(10.0, 20.0), (50.0, 55.0)])
    assert [it.item_id for it in items] == list(range(10, 20)) + list(range(50, 55))
    assert groups == {(10.0, 20.0): list(range(10, 20)), (50.0, 55.0): list(range(50, 55))}
    items, groups = select_items(cfg, "eval", 7, [])
    assert [it.item_id for it in items] == list(range(7)) and groups == {}


def test_select_warmup_pool(tmp_path):
    """R-REF-1: --pool warmup labels the warm-up recording (leakage-filtered), only for traces."""
    cfg = load_config([], trace_setup(tmp_path, warm_ref=False))
    items, _ = select_items(cfg, "warmup", 50, [])
    assert [it.item_id for it in items] == list(range(50)) and all(it.label == -1 for it in items)
    with pytest.raises(SystemExit, match="eval"):
        select_items(cfg, "warmup", None, [(0.0, 1.0)])
    csv = load_config([], [f"dataset.cache_dir={tmp_path}"])
    with pytest.raises(SystemExit, match="dataset.source=trace"):
        select_items(csv, "warmup", None, [])
    with pytest.raises(SystemExit, match="dataset.source=trace"):
        select_items(csv, "eval", None, [(0.0, 1.0)])


def test_load_reference_tolerates_a_truncated_line(tmp_path):
    """G6: a crash mid-write leaves a partial last line; it is ignored and relabelled later."""
    cfg = load_config([], trace_setup(tmp_path))
    path = reference_path(cfg)
    path.write_text(json.dumps({"item_id": 0, "y": 2, "conf": 0.9, "ok": True}) + "\n"
                    + json.dumps({"item_id": 1, "y": 1, "conf": 0.5, "ok": False}) + "\n" + '{"item_id": 2, "y"')
    assert load_reference(cfg) == {0: 2}


def test_throughput_sample():
    """R-CAL-1: pool[500:] for pools of 600+ items, else the last 100 (or the whole pool)."""
    assert throughput_sample(list(range(1000))) == list(range(500, 1000))
    assert throughput_sample(list(range(599))) == list(range(499, 599))
    assert throughput_sample(list(range(40))) == list(range(40))
