"""Tasks and pools from recordings (R-TSK-1..7, R-REF-2, R-WLD-7, R-CFG-2)."""
from __future__ import annotations

import json

import pytest

from slosh.config import load_config
from slosh.llm import system_prompt
from slosh.reference import reference_path
from slosh.tasks import (TASKS, load_eval_items, load_human_labels, load_warmup_items, pool_tag, require_trace,
                         trace_warmup_candidates)
from tests.fakes import trace_setup, write_trace


def test_new_tasks_exact_labels_and_letters():
    """R-TSK-2 (I8): exactly these labels, in this order; letters A-E in the system prompt."""
    assert TASKS["bluesky_topic"].labels == ("News and politics", "Sports", "Technology and science",
                                             "Entertainment and culture", "Everyday life and other")
    assert TASKS["wiki_edit_type"].labels == ("Fix or copyedit", "Add or expand content", "Remove or revert content",
                                              "Formatting or maintenance", "Other")
    assert TASKS["bluesky_topic"].unit == "post" and TASKS["wiki_edit_type"].unit == "edit summary"
    p = system_prompt(TASKS["bluesky_topic"])
    for letter, name in zip("ABCDE", TASKS["bluesky_topic"].labels):
        assert f"{letter}. {name}" in p
    assert "F. " not in p


def test_hf_fields_optional_and_existing_tasks_unchanged():
    """R-TSK-1."""
    t = TASKS["bluesky_topic"]
    assert (t.hf_path, t.hf_config, t.text_column, t.label_column) == ("", None, "text", "label")
    assert TASKS["ag_news"].hf_path == "fancyzhx/ag_news" and TASKS["ag_news"].labels[1] == "Sports"


def test_eval_pool_order_cleaning_and_labels(tmp_path):
    """R-TSK-3: id order, clean_text, label -1 without human labels and the consensus label with
    them, items with empty cleaned text dropped, no shuffling, max_items cap."""
    texts = [f"text  number {i} with \\\\ backslash" for i in range(10)]
    texts[3] = "   "
    sets = trace_setup(tmp_path, eval_texts=texts, eval_offsets=[float(i) for i in range(10)])
    cfg = load_config([], sets)
    items = load_eval_items(cfg)
    assert [it.item_id for it in items] == [0, 1, 2, 4, 5, 6, 7, 8, 9]
    assert items[0].text == "text number 0 with backslash"
    assert all(it.label == -1 for it in items)
    with open(tmp_path / "traces" / "evalA.human.jsonl", "w") as fh:
        fh.write(json.dumps({"id": 2, "label": 1, "source": "agreed"}) + "\n")
        fh.write(json.dumps({"id": 5, "label": 4, "source": "adjudicated"}) + "\n")
    items = {it.item_id: it.label for it in load_eval_items(cfg)}
    assert items[2] == 1 and items[5] == 4 and items[0] == -1
    assert load_human_labels(tmp_path / "traces", "evalA") == {2: 1, 5: 4}
    capped = load_eval_items(load_config([], sets + ["dataset.trace.max_items=4"]))
    assert [it.item_id for it in capped] == [0, 1, 2]
    assert not list((tmp_path / "cache").glob("eval_*"))          # no pool cache file for traces


def test_warmup_pool_pseudo_labels_and_leakage(tmp_path):
    """R-TSK-4: reference labels become Item.label; texts also in the evaluation recording are
    removed; at most dataset.warmup_items items in id order."""
    warm_texts = [f"warm sentence number {i}" for i in range(400)]
    eval_texts = [f"eval sentence number {i}" for i in range(400)]
    eval_texts[7] = "WARM sentence   number 3"            # same as warm item 3 after normalisation
    sets = trace_setup(tmp_path, warm_texts=warm_texts, eval_texts=eval_texts)
    cfg = load_config([], sets + ["dataset.warmup_items=350"])
    warm = load_warmup_items(cfg)
    assert len(warm) == 350
    ids = [it.item_id for it in warm]
    assert 3 not in ids and ids == sorted(ids) and ids[:4] == [0, 1, 2, 4]
    assert all(it.label == it.item_id % 5 for it in warm)
    assert 3 not in [it.item_id for it in trace_warmup_candidates(cfg)]


def test_warmup_pool_too_small(tmp_path):
    """R-TSK-4: fewer than 300 labelled warm-up items -> RuntimeError naming the command."""
    sets = trace_setup(tmp_path, n_warm=250)
    with pytest.raises(RuntimeError, match=r"python -m slosh.reference --config <your config> --pool warmup"):
        load_warmup_items(load_config([], sets))
    sets = trace_setup(tmp_path / "b", warm_ref=False)
    with pytest.raises(RuntimeError, match="label the warm-up recording first"):
        load_warmup_items(load_config([], sets))


def test_reference_path_per_trace(tmp_path):
    """R-DATA-7, R-REF-2, R-TSK-7: unchanged for csv; one file per recording for traces."""
    csv = load_config([], [f"dataset.cache_dir={tmp_path}"])
    assert reference_path(csv).name == "reference_ag_news_qwen2-5-3b.jsonl"
    assert pool_tag(csv, "eval") is None
    sets = trace_setup(tmp_path)
    a = load_config([], sets)
    b = load_config([], sets + ["dataset.trace.eval=evalB"], check_files=False)
    assert reference_path(a).name == "reference_bluesky_topic_qwen2-5-3b_evala.jsonl"
    assert reference_path(a, "warmup").name == "reference_bluesky_topic_qwen2-5-3b_warma.jsonl"
    assert reference_path(a) != reference_path(b) != reference_path(csv)
    assert pool_tag(a, "eval") == "evala" and pool_tag(a, "warmup") == "warma"


def test_require_trace_messages(tmp_path):
    """R-TSK-5: actionable messages for an unset name, identical names and a missing file."""
    cfg = load_config([], [f"dataset.trace.dir={tmp_path}", "dataset.source=trace"])
    with pytest.raises(ValueError, match="dataset.trace.eval is not set.*slosh.capture"):
        require_trace(cfg)
    cfg["dataset"]["trace"]["eval"] = cfg["dataset"]["trace"]["warmup"] = "same"
    with pytest.raises(ValueError, match="must be different recordings"):
        require_trace(cfg)
    cfg["dataset"]["trace"]["warmup"] = "other"
    with pytest.raises(ValueError, match=r"same.jsonl not found.*slosh.capture"):
        require_trace(cfg)
    write_trace(tmp_path, "same", [0.0, 1.0])
    require_trace(cfg)
    with pytest.raises(ValueError, match="other.jsonl not found"):
        require_trace(cfg, need_warmup=True)


def test_flash_rejected_for_trace_source(tmp_path):
    """R-WLD-7: flash needs labelled classes."""
    sets = trace_setup(tmp_path)
    with pytest.raises(ValueError, match="flash needs labelled classes; use workload.kind=recorded"):
        load_config([], sets + ["workload.kind=flash"])
    for kind in ("steady", "mmpp", "step"):
        load_config([], sets + [f"workload.kind={kind}"])
