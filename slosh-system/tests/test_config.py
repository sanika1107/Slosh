"""Configuration defaults and validation (R-CFG-1..3, G3)."""
from __future__ import annotations

import pytest
import yaml

from slosh.config import DEFAULT_CONFIG, ROOT, load_config
from tests.fakes import trace_setup, write_trace


def test_defaults_load_with_every_new_key():
    """R-CFG-1: every key of Appendix A has its stated default."""
    cfg = load_config()
    assert cfg["dataset"]["source"] == "csv" and cfg["workload"]["kind"] == "mmpp"
    assert cfg["dataset"]["trace"] == {"dir": "data/traces", "eval": None, "warmup": None, "max_items": None}
    assert cfg["workload"]["recorded"] == {"start_s": 0.0, "end_s": None, "speed": 1.0, "target_mean_rate": None,
                                           "label": None}
    assert cfg["policy"]["peak_rate_hint"] is None
    c = cfg["capture"]
    assert (c["source"], c["name"], c["duration_s"], c["keep_fraction"]) == ("bluesky", None, None, None)
    assert (c["langs"], c["accept_missing_lang"], c["min_chars"], c["min_words"], c["exclude_replies"]) == \
        (["en"], False, 20, 3, False)
    assert "you@example.com" in c["user_agent"]
    assert (c["queue_size"], c["stall_timeout_s"], c["first_event_timeout_s"], c["rewind_s"], c["dedupe_window"]) == \
        (10000, 30, 60, 5.0, 200000)
    assert c["backoff"] == {"initial_s": 1.0, "max_s": 60.0}
    assert c["bluesky"]["hosts"] == ["jetstream1.us-east.bsky.network", "jetstream2.us-east.bsky.network",
                                     "jetstream1.us-west.bsky.network", "jetstream2.us-west.bsky.network"]
    assert c["bluesky"]["collection"] == "app.bsky.feed.post"
    assert c["wikipedia"] == {"url": "https://stream.wikimedia.org/v2/stream/recentchange", "wiki": "enwiki",
                              "namespaces": [0], "include_bots": False, "include_types": ["edit", "new"]}


@pytest.mark.parametrize("sets,match", [
    (["dataset.source=parquet"], "dataset.source must be one of"),
    (["workload.kind=recorded"], "dataset.source=trace"),
    (["dataset.source=trace", "workload.kind=recorded"], "dataset.trace.eval is not set"),
    (["capture.keep_fraction=0"], "keep_fraction must be null or in"),
    (["capture.keep_fraction=1.5"], "--probe"),
    (["capture.min_chars=0"], "min_chars must be an integer >= 1"),
    (["capture.langs=[]"], "accept_missing_lang"),
    (["policy.peak_rate_hint=-2"], "peak_rate_hint must be null or a positive"),
    (["capture.source=mastodon"], "capture.source must be one of"),
    (["capture.user_agent=a: b"], "quote it"),
])
def test_validation_rules(sets, match):
    """R-CFG-2: each rule fires with a message that says how to fix it."""
    with pytest.raises(ValueError, match=match):
        load_config([], sets)


@pytest.mark.parametrize("sets,match", [
    (["workload.recorded.start_s=100", "workload.recorded.end_s=50"], "greater than start_s"),
    (["workload.recorded.speed=0"], "speed must be > 0"),
    (["workload.recorded.speed=2", "workload.recorded.target_mean_rate=1"], "not both"),
    (["workload.kind=flash"], "flash needs labelled classes"),
])
def test_recorded_validation_rules(tmp_path, sets, match):
    """R-CFG-2 for the recorded workload."""
    base = trace_setup(tmp_path) + ["workload.kind=recorded"]
    with pytest.raises(ValueError, match=match):
        load_config([], base + sets)


def test_valid_trace_settings_pass(tmp_path):
    base = trace_setup(tmp_path) + ["workload.kind=recorded"]
    load_config([], base + ["capture.langs=[]", "capture.accept_missing_lang=true", "policy.peak_rate_hint=4.5",
                            "capture.keep_fraction=1", "workload.recorded.target_mean_rate=2"])


def test_unknown_key_still_rejected():
    """G3: the loader still rejects unknown keys."""
    with pytest.raises(KeyError):
        load_config([], ["capture.nonsense=1"])
    with pytest.raises(KeyError):
        load_config([], ["workload.recorded.spead=2"])


def test_live_bluesky_yaml_loads(tmp_path):
    """R-CFG-3: configs/live-bluesky.yaml loads (file checks skipped, and with real files present)."""
    path = ROOT / "configs" / "live-bluesky.yaml"
    cfg = load_config([str(path)], check_files=False)
    assert cfg["dataset"]["task"] == "bluesky_topic" and cfg["workload"]["kind"] == "recorded"
    assert cfg["policy"]["peak_rate_hint"] == 6.0 and cfg["dataset"]["trace"]["eval"] == "bsky-eval"
    with pytest.raises(ValueError, match="bsky-eval.jsonl not found"):
        load_config([str(path)], [f"dataset.trace.dir={tmp_path}"])
    write_trace(tmp_path, "bsky-eval", [0.0, 1.0])
    load_config([str(path)], [f"dataset.trace.dir={tmp_path}"])
    wiki = load_config([str(ROOT / "configs" / "live-wikipedia.yaml")], check_files=False)
    assert wiki["dataset"]["task"] == "wiki_edit_type" and wiki["capture"]["source"] == "wikipedia"


def test_existing_configs_unchanged():
    """G3: the AG News configurations still load as before."""
    for name in ("mac.yaml", "local-test.yaml"):
        cfg = load_config([str(ROOT / "configs" / name)])
        assert cfg["dataset"]["source"] == "csv" and cfg["dataset"]["task"] == "ag_news"
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    assert raw["workload"]["kind"] == "mmpp" and raw["policy"]["name"] == "slosh"
