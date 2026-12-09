"""Classification tasks, dataset loading and the cached evaluation and warm-up pools.

Pools come from a labelled dataset (dataset.source csv or huggingface: shuffled with
dataset.sample_seed and cached) or from recordings of a public stream (dataset.source trace:
never shuffled, because temporal order is the data). For a trace, an item's label is the human
consensus label if one exists and -1 otherwise; warm-up items carry the reference model's label.
"""
from __future__ import annotations

import csv
import json
import pathlib
import random
import re
from dataclasses import dataclass

from .config import cache_dir, resolve, tag


@dataclass(frozen=True)
class Task:
    name: str
    labels: tuple[str, ...]
    instruction: str
    unit: str
    hf_path: str = ""
    hf_config: str | None = None
    text_column: str = "text"
    label_column: str = "label"
    train_split: str = "train"
    eval_split: str = "test"

    @property
    def n_classes(self) -> int:
        return len(self.labels)


TASKS = {
    "ag_news": Task(
        name="ag_news",
        labels=("World", "Sports", "Business", "Science/Technology"),
        instruction="Classify the news article by its main topic.",
        unit="news article",
        hf_path="fancyzhx/ag_news",
        hf_config=None,
        text_column="text",
        label_column="label",
    ),
    "tweet_sentiment": Task(
        name="tweet_sentiment",
        labels=("negative", "neutral", "positive"),
        instruction="Classify the sentiment expressed in the tweet.",
        unit="tweet",
        hf_path="cardiffnlp/tweet_eval",
        hf_config="sentiment",
        text_column="text",
        label_column="label",
    ),
    "imdb": Task(
        name="imdb",
        labels=("negative", "positive"),
        instruction="Classify the sentiment of the movie review.",
        unit="movie review",
        hf_path="stanfordnlp/imdb",
        hf_config=None,
        text_column="text",
        label_column="label",
    ),
    # Tasks for recordings of public streams. The order of the labels is part of the experiment
    # design: it fixes the option letters and every stored label index, so it must never change
    # after data has been labelled.
    "bluesky_topic": Task(
        name="bluesky_topic",
        labels=("News and politics", "Sports", "Technology and science",
                "Entertainment and culture", "Everyday life and other"),
        instruction="Classify the social-media post by its main topic.",
        unit="post"),
    "wiki_edit_type": Task(
        name="wiki_edit_type",
        labels=("Fix or copyedit", "Add or expand content", "Remove or revert content",
                "Formatting or maintenance", "Other"),
        instruction="Classify the Wikipedia edit summary by the kind of change it describes.",
        unit="edit summary"),
}


@dataclass
class Item:
    item_id: int
    text: str
    label: int


def get_task(cfg: dict) -> Task:
    name = cfg["dataset"]["task"]
    if name not in TASKS:
        raise ValueError(f"dataset.task must be one of {tuple(TASKS)}")
    return TASKS[name]


_SPACES = re.compile(r"\s+")


def clean_text(text: str, max_chars: int) -> str:
    text = text.replace("\\", " ").replace("<br />", " ")
    text = _SPACES.sub(" ", text).strip()
    if len(text) > max_chars:
        cut = text[:max_chars]
        text = cut[: cut.rfind(" ")] if " " in cut else cut
    return text


def _load_csv(task: Task, path, max_chars: int) -> list[Item]:
    items: list[Item] = []
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return items
    header = [h.strip().lower() for h in rows[0]]
    if "text" in header and "label" in header:
        ti, li = header.index("text"), header.index("label")
        for i, row in enumerate(rows[1:]):
            items.append(Item(i, clean_text(row[ti], max_chars), int(row[li])))
    else:
        # AG News distribution format: class index (1-based), title, description
        for i, row in enumerate(rows):
            text = row[1] + ". " + " ".join(row[2:])
            items.append(Item(i, clean_text(text, max_chars), int(row[0]) - 1))
    return items


def _load_split(cfg: dict, task: Task, split: str) -> list[Item]:
    ds = cfg["dataset"]
    if ds["source"] == "csv":
        if not ds["csv_dir"]:
            raise ValueError("dataset.csv_dir is required when dataset.source=csv")
        return _load_csv(task, resolve(ds["csv_dir"]) / f"{split}.csv", ds["max_chars"])
    from datasets import load_dataset  # imported lazily: only needed the first time

    data = load_dataset(task.hf_path, task.hf_config, split=split)
    return [
        Item(i, clean_text(row[task.text_column], ds["max_chars"]), int(row[task.label_column]))
        for i, row in enumerate(data)
    ]


def _pool(cfg: dict, kind: str) -> list[Item]:
    """Return the cached evaluation or warm-up pool, building it on first use."""
    task = get_task(cfg)
    ds = cfg["dataset"]
    size = ds["eval_items"] if kind == "eval" else ds["warmup_items"]
    split = task.eval_split if kind == "eval" else task.train_split
    path = cache_dir(cfg) / f"{kind}_{task.name}_{ds['source']}_n{size}_seed{ds['sample_seed']}.jsonl"
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return [Item(**json.loads(line)) for line in fh]
    items = _load_split(cfg, task, split)
    rng = random.Random(ds["sample_seed"] + (0 if kind == "eval" else 1))
    rng.shuffle(items)
    items = [it for it in items if it.text][:size]
    with open(path, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it.__dict__) + "\n")
    return items


def load_eval_items(cfg: dict) -> list[Item]:
    if cfg["dataset"]["source"] == "trace":
        return _trace_eval_pool(cfg)
    return _pool(cfg, "eval")


def load_warmup_items(cfg: dict) -> list[Item]:
    if cfg["dataset"]["source"] == "trace":
        return _trace_warmup_pool(cfg)
    return _pool(cfg, "warmup")


# --------------------------------------------------------------------------- trace pools
MIN_WARMUP_ITEMS = 300


def trace_dir(cfg: dict) -> pathlib.Path:
    return resolve(cfg["dataset"]["trace"]["dir"])


def require_trace(cfg: dict, need_warmup: bool = False, check_files: bool = True) -> dict[str, pathlib.Path]:
    """Validate dataset.trace (names set, different recordings, files present) with actionable
    messages; returns the paths of the recordings that are named."""
    from .trace import check_name

    tr = cfg["dataset"]["trace"]
    d = trace_dir(cfg)
    if not tr.get("eval"):
        raise ValueError("dataset.trace.eval is not set: name the recording to evaluate on, e.g. --set "
                         "dataset.trace.eval=bsky-eval (record one with: python -m slosh.capture --source bluesky "
                         "--name bsky-eval --duration-s 14400 --keep-fraction <K>)")
    if need_warmup and not tr.get("warmup"):
        raise ValueError("dataset.trace.warmup is not set: name a different, earlier recording that warm-starts "
                         "the proxy, e.g. --set dataset.trace.warmup=bsky-warm")
    if tr.get("warmup") and tr["warmup"] == tr["eval"]:
        raise ValueError(f"dataset.trace.warmup and dataset.trace.eval are both '{tr['eval']}'; the warm-up and "
                         "evaluation recordings must be different recordings (record a separate warm-up trace)")
    paths = {}
    for pool in ("eval", "warmup"):
        name = tr.get(pool)
        if not name:
            continue
        check_name(name)
        path = d / f"{name}.jsonl"
        paths[pool] = path
        if check_files and (pool == "eval" or need_warmup) and not path.exists():
            raise ValueError(f"recording {path} not found (dataset.trace.{pool}={name}); record it with: "
                             f"python -m slosh.capture --source bluesky --name {name} --duration-s <seconds> "
                             f"--keep-fraction <K>, or fix dataset.trace.dir")
    return paths


def pool_tag(cfg: dict, pool: str) -> str | None:
    """None for labelled datasets; for traces the tag of the recording behind the pool."""
    if cfg["dataset"]["source"] != "trace":
        return None
    if pool not in ("eval", "warmup"):
        raise ValueError(f"pool must be 'eval' or 'warmup', got {pool!r}")
    name = cfg["dataset"]["trace"][pool]
    if not name:
        raise ValueError(f"dataset.trace.{pool} is not set")
    return tag(name)


def human_labels_path(directory: pathlib.Path, name: str) -> pathlib.Path:
    return pathlib.Path(directory) / f"{name}.human.jsonl"


def load_human_labels(directory: pathlib.Path, name: str) -> dict[int, int]:
    """Consensus labels of a recording ({id: label}); empty if nobody has labelled it yet."""
    path = human_labels_path(directory, name)
    out: dict[int, int] = {}
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    out[int(r["id"])] = int(r["label"])
    return out


def _load_trace(cfg: dict, pool: str):
    import warnings

    from .trace import Trace

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")        # the trace tool reports these; pools load silently
        return Trace.load(trace_dir(cfg), cfg["dataset"]["trace"][pool])


def _trace_eval_pool(cfg: dict) -> list[Item]:
    require_trace(cfg)
    ds = cfg["dataset"]
    trace = _load_trace(cfg, "eval")
    human = load_human_labels(trace_dir(cfg), ds["trace"]["eval"])
    items = trace.items
    if ds["trace"].get("max_items"):
        items = items[: int(ds["trace"]["max_items"])]
    out = []
    for it in items:
        text = clean_text(it.text, ds["max_chars"])
        if text:
            out.append(Item(it.id, text, human.get(it.id, -1)))
    return out


def trace_warmup_candidates(cfg: dict) -> list[Item]:
    """Warm-up recording items in id order, cleaned, without any text that also occurs in the
    evaluation recording (leakage guard); labels are -1 (the reference model provides them)."""
    from .trace import normalise_text

    require_trace(cfg, need_warmup=True)
    ds = cfg["dataset"]
    banned = {normalise_text(clean_text(it.text, ds["max_chars"])) for it in _load_trace(cfg, "eval").items}
    out = []
    for it in _load_trace(cfg, "warmup").items:
        text = clean_text(it.text, ds["max_chars"])
        if text and normalise_text(text) not in banned:
            out.append(Item(it.id, text, -1))
    return out


def _trace_warmup_pool(cfg: dict) -> list[Item]:
    from .reference import load_reference

    ref = load_reference(cfg, pool="warmup")
    out = []
    for it in trace_warmup_candidates(cfg):
        if it.item_id in ref:
            out.append(Item(it.item_id, it.text, ref[it.item_id]))
            if len(out) >= int(cfg["dataset"]["warmup_items"]):
                break
    if len(out) < MIN_WARMUP_ITEMS:
        raise RuntimeError(
            f"only {len(out)} warm-up items have a reference label (need at least {MIN_WARMUP_ITEMS}); "
            "label the warm-up recording first: python -m slosh.reference --config <your config> --pool warmup")
    return out
