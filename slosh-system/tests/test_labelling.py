"""Human labelling and agreement (R-LAB-1..4, R-AGR-1..4, R-STA-1). All texts are invented."""
from __future__ import annotations

import json
import math

import pytest

from slosh.agreement import run as agreement_run
from slosh.config import load_config
from slosh.label import (Session, annotator_path, ensure_sample, final_labels, presentation_order, read_decisions,
                         sample_path)
from slosh.stats import cohen_kappa, wilson_interval
from slosh.tasks import TASKS
from slosh.trace import Trace
from tests.fakes import write_trace

TASK = TASKS["bluesky_topic"]


def test_cohen_kappa_known_tables():
    """R-STA-1: perfect, chance and the textbook 2x2 example (kappa = 0.4)."""
    assert cohen_kappa([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]) == 1.0
    assert cohen_kappa([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.0)
    a = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa([0, None, 1], [0, 1, None]) == 1.0           # pairs with None are ignored
    assert math.isnan(cohen_kappa([None], [None]))


def test_wilson_interval_known_values():
    """R-STA-1: 8 of 10 -> about 0.490-0.943."""
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == 1.0
    assert all(math.isnan(x) for x in wilson_interval(0, 0))


def _trace(tmp_path, n=60):
    write_trace(tmp_path, "lab", [float(i * 10) for i in range(n)])
    return Trace.load(tmp_path, "lab")


class Script:
    """Feeds keys to the labelling loop and records what it shows."""

    def __init__(self, keys):
        self.keys = list(keys)
        self.out: list[str] = []

    def read(self, prompt):
        self.out.append(prompt)
        if not self.keys:
            raise EOFError
        return self.keys.pop(0)

    def write(self, text):
        self.out.append(text)


def session(tmp_path, trace, who, keys, sample):
    s = Script(keys)
    Session(tmp_path, "lab", who, TASK, sample, {it.id: it.text for it in trace.items}, read=s.read,
            write=s.write).run()
    return s


def test_sample_drawn_once_and_reused(tmp_path):
    """R-LAB-1: drawn from the excerpts on first use, then reused whatever -n/--seed/--excerpt say."""
    t = _trace(tmp_path)
    s1 = ensure_sample(tmp_path, "lab", t, 10, 11, [(100.0, 300.0), (400.0, 500.0)], write=lambda m: None)
    assert len(s1["ids"]) == 10 and all(10 <= i < 30 or 40 <= i < 50 for i in s1["ids"])
    assert json.loads(sample_path(tmp_path, "lab").read_text()) == s1
    notes = []
    s2 = ensure_sample(tmp_path, "lab", t, 50, 99, [], write=notes.append)
    assert s2 == s1 and notes and "ignored" in notes[0]


def test_resume_after_quit_and_last_line_wins(tmp_path):
    """R-LAB-3: decisions are appended at once; restarting resumes at the first unlabelled item."""
    t = _trace(tmp_path)
    sample = ensure_sample(tmp_path, "lab", t, 6, 11, [], write=lambda m: None)
    session(tmp_path, t, "ann1", ["a", "B", "q"], sample)
    f = final_labels(read_decisions(annotator_path(tmp_path, "lab", "ann1")))
    order = presentation_order(sample["ids"], 11, "ann1")
    assert f == {order[0]: 0, order[1]: 1}
    s = session(tmp_path, t, "ann1", ["c", "q"], sample)
    assert any("2 of 6 done" in x for x in s.out) and any("[3/6]" in x for x in s.out)
    f = final_labels(read_decisions(annotator_path(tmp_path, "lab", "ann1")))
    assert f[order[2]] == 2 and len([v for v in f.values() if v is not None]) == 3


def test_undo_and_skip_semantics(tmp_path):
    """R-LAB-2/3: undo appends label null + undone true and re-offers the item; skipped items come
    back at the end; the last line per id wins."""
    t = _trace(tmp_path)
    sample = ensure_sample(tmp_path, "lab", t, 4, 11, [], write=lambda m: None)
    order = presentation_order(sample["ids"], 11, "ann2")
    # label 1st (A), skip 2nd, label 3rd (B), undo (3rd), relabel 3rd (C), label 4th (D), then 2nd again (E)
    session(tmp_path, t, "ann2", ["a", "s", "b", "u", "c", "d", "e"], sample)
    lines = read_decisions(annotator_path(tmp_path, "lab", "ann2"))
    assert {"id": order[2], "label": None, "undone": True}.items() <= lines[3].items()
    assert lines[1]["label"] is None and lines[1]["undone"] is False           # the skip
    f = final_labels(lines)
    assert f == {order[0]: 0, order[1]: 4, order[2]: 2, order[3]: 3}
    assert all(set(x) == {"id", "label", "annotator", "labelled_at", "undone"} for x in lines)


def test_undo_after_skip_returns_to_the_skipped_item(tmp_path):
    """R-LAB-2: a skip is a decision too; u right after s offers the skipped item again."""
    t = _trace(tmp_path)
    sample = ensure_sample(tmp_path, "lab", t, 3, 11, [], write=lambda m: None)
    order = presentation_order(sample["ids"], 11, "ann4")
    session(tmp_path, t, "ann4", ["a", "s", "u", "d", "b", "c"], sample)
    f = final_labels(read_decisions(annotator_path(tmp_path, "lab", "ann4")))
    assert f == {order[0]: 0, order[1]: 3, order[2]: 1}


def test_order_differs_per_annotator_sample_identical(tmp_path):
    """R-LAB-2: same sample, different presentation order per annotator."""
    t = _trace(tmp_path)
    sample = ensure_sample(tmp_path, "lab", t, 30, 11, [], write=lambda m: None)
    a, b = presentation_order(sample["ids"], 11, "amritesh"), presentation_order(sample["ids"], 11, "sanika")
    assert sorted(a) == sorted(b) == sample["ids"] and a != b
    assert a == presentation_order(sample["ids"], 11, "amritesh")


def test_no_model_output_is_shown(tmp_path):
    """R-LAB-2: blind labelling; with a reference cache present nothing of it is printed; content
    warning shown once; guidelines on '?'."""
    t = _trace(tmp_path)
    (tmp_path / "cache").mkdir()
    with open(tmp_path / "cache" / "reference_bluesky_topic_qwen2-5-3b_lab.jsonl", "w") as fh:
        for i in range(60):
            fh.write(json.dumps({"item_id": i, "y": 3, "conf": 0.987654, "ok": True}) + "\n")
    sample = ensure_sample(tmp_path, "lab", t, 3, 11, [], write=lambda m: None)
    s = session(tmp_path, t, "ann3", ["?", "a", "b", "c"], sample)
    text = "\n".join(s.out)
    assert "0.987654" not in text and "0.98" not in text and "reference" not in text.lower()
    assert text.count("CONTENT WARNING") == 1
    assert "Tie rules" in text                                   # the guidelines (docs/labelling_guidelines.md)


def _labels(tmp_path, who, labels: dict[int, int]):
    with open(annotator_path(tmp_path, "lab", who), "w") as fh:
        for i, lab in labels.items():
            fh.write(json.dumps({"id": i, "label": lab, "annotator": who, "labelled_at": 1.0, "undone": False}) + "\n")


def _cfg(tmp_path):
    return load_config([], [f"dataset.trace.dir={tmp_path}", f"dataset.cache_dir={tmp_path / 'cache'}"],
                       check_files=False)


def test_consensus_and_adjudication(tmp_path):
    """R-AGR-1/2: agreed items -> 'agreed'; with adjudication the joint choice -> 'adjudicated';
    the adjudicator sees the competing labels but not who gave them."""
    t = _trace(tmp_path)
    _labels(tmp_path, "amritesh", {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 0})
    _labels(tmp_path, "sanika", {0: 0, 1: 1, 2: 2, 3: 3, 4: 1, 5: 2})
    texts = {it.id: it.text for it in t.items}
    out: list[str] = []
    rep = agreement_run(_cfg(tmp_path), "lab", TASK, False, texts, write=out.append)
    assert rep["items_with_two_or_more_labels"] == 6 and rep["consensus"]["left_out"] == 2
    lines = [json.loads(x) for x in (tmp_path / "lab.human.jsonl").read_text().splitlines()]
    assert [(x["id"], x["source"]) for x in lines] == [(i, "agreed") for i in range(4)]
    keys = iter(["e", "q"])
    shown: list[str] = []
    rep = agreement_run(_cfg(tmp_path), "lab", TASK, True, texts, read=lambda p: next(keys), write=shown.append)
    lines = {x["id"]: x for x in map(json.loads, (tmp_path / "lab.human.jsonl").read_text().splitlines())}
    assert lines[4] == {"id": 4, "label": 4, "source": "adjudicated"}
    assert 5 not in lines and rep["consensus"]["adjudicated"] == 1
    joined = "\n".join(shown)
    assert "B. Sports" in joined and "E. Everyday life and other" in joined
    assert "amritesh" not in joined.split("adjudication")[1] and "sanika" not in joined.split("adjudication")[1]
    # adjudications are kept when the tool runs again
    agreement_run(_cfg(tmp_path), "lab", TASK, False, texts, write=lambda m: None)
    assert json.loads((tmp_path / "lab.human.jsonl").read_text().splitlines()[4])["source"] == "adjudicated"


def test_statistics_report_and_kappa_warning(tmp_path):
    """R-AGR-1, R-AGR-3, R-AGR-4: raw agreement with a Wilson interval, kappa, confusion matrix,
    reference vs consensus, agreement.json without texts, and the kappa < 0.6 warning."""
    t = _trace(tmp_path)
    _labels(tmp_path, "a1", {i: i % 5 for i in range(20)})
    _labels(tmp_path, "a2", {i: (i % 5 if i < 10 else (i + 1) % 5) for i in range(20)})
    cache = tmp_path / "cache"
    cache.mkdir()
    with open(cache / "reference_bluesky_topic_qwen2-5-3b_lab.jsonl", "w") as fh:
        for i in range(20):
            fh.write(json.dumps({"item_id": i, "y": i % 5 if i != 3 else 0, "conf": 0.9, "ok": True}) + "\n")
    out: list[str] = []
    rep = agreement_run(_cfg(tmp_path), "lab", TASK, False, {it.id: it.text for it in t.items}, write=out.append)
    assert rep["raw_agreement"] == pytest.approx(0.5)
    assert rep["raw_agreement_ci95"] == pytest.approx(list(wilson_interval(10, 20)))
    assert rep["kappa"] < 0.6 and rep["kappa_warning"] is True
    assert any("WARNING: kappa" in x and "before evaluation" in x for x in out)
    assert sum(map(sum, rep["confusion_first_two"]["matrix"])) == 20
    r = rep["reference_vs_human"]
    assert r["n"] == 10 and r["agreement"] == pytest.approx(0.9)
    assert r["per_class"]["Sports"]["recall"] == pytest.approx(1.0)
    saved = (tmp_path / "lab.agreement.json").read_text()
    assert json.loads(saved)["kappa_warning"] is True
    assert not any(it.text in saved for it in t.items)                   # counts and rates only
    _labels(tmp_path, "a2", {i: i % 5 for i in range(20)})
    out2: list[str] = []
    agreement_run(_cfg(tmp_path), "lab", TASK, False, {}, write=out2.append)
    assert not any("WARNING" in x for x in out2)


def test_needs_two_annotators(tmp_path):
    _trace(tmp_path)
    _labels(tmp_path, "solo", {0: 1})
    with pytest.raises(ValueError, match="at least two annotators"):
        agreement_run(_cfg(tmp_path), "lab", TASK, False, {})
