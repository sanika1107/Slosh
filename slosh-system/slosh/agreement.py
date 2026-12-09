"""Annotator agreement, the human consensus, and the reference model against the humans.

    python -m slosh.agreement --trace bsky-eval [--adjudicate]

Reads every <name>.human.<annotator>.jsonl. For items with a final label from at least two
annotators it reports raw agreement with a Wilson 95% interval, Cohen's kappa (mean pairwise kappa
for more than two annotators) and the confusion matrix of the first two annotators. Items on which
all annotators agree go to <name>.human.jsonl as "agreed"; with --adjudicate the annotators settle
each disagreement together (the tool shows the text and the competing labels, not who gave them)
and the result is stored as "adjudicated". Finally the reference model's labels are compared with
the consensus; everything is written to <name>.agreement.json (counts and rates only, no texts).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import sys
import textwrap
import warnings
from typing import Callable

import numpy as np

from .config import add_common_args, load_config, resolve
from .label import final_labels, pick_task, read_decisions
from .llm import LETTERS
from .stats import cohen_kappa, wilson_interval
from .tasks import Task, human_labels_path
from .trace import Trace, check_name

KAPPA_WARN = 0.6


def annotator_files(d: pathlib.Path, name: str) -> dict[str, pathlib.Path]:
    prefix = f"{name}.human."
    out = {}
    for p in sorted(d.glob(f"{name}.human.*.jsonl")):
        who = p.name[len(prefix):-len(".jsonl")]
        if who and "." not in who:
            out[who] = p
    return out


def confusion(a: list[int], b: list[int], C: int) -> list[list[int]]:
    m = np.zeros((C, C), dtype=int)
    for x, y in zip(a, b):
        m[x, y] += 1
    return m.tolist()


def _fmt_matrix(m: list[list[int]], letters: str, rows: str, cols: str) -> str:
    head = f"{rows} \\ {cols}".ljust(22) + "".join(f"{c:>6}" for c in letters)
    lines = [head] + [f"{letters[i]:<22}" + "".join(f"{v:>6}" for v in row) for i, row in enumerate(m)]
    return "\n".join(lines)


def _write_consensus(path: pathlib.Path, consensus: dict[int, tuple[int, str]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for i in sorted(consensus):
            lab, src = consensus[i]
            fh.write(json.dumps({"id": i, "label": lab, "source": src}) + "\n")
    os.replace(tmp, path)


def run(cfg: dict, name: str, task: Task, adjudicate: bool, texts: dict[int, str],
        read: Callable[[str], str] = input, write: Callable[[str], None] = print) -> dict:
    d = resolve(cfg["dataset"]["trace"]["dir"])
    C = task.n_classes
    letters = LETTERS[:C]
    files = annotator_files(d, name)
    if len(files) < 2:
        raise ValueError(f"need label files from at least two annotators ({name}.human.<annotator>.jsonl); found "
                         f"{sorted(files) or 'none'}. Label with: python -m slosh.label --trace {name} "
                         "--annotator <name>")
    finals = {who: {i: lab for i, lab in final_labels(read_decisions(p)).items() if lab is not None}
              for who, p in files.items()}
    names = sorted(finals)
    multi = sorted(i for i in set().union(*finals.values()) if sum(i in finals[w] for w in names) >= 2)
    agree = [i for i in multi if len({finals[w][i] for w in names if i in finals[w]}) == 1]
    lo, hi = wilson_interval(len(agree), len(multi))
    kappas = {}
    for a, b in itertools.combinations(names, 2):
        common = [i for i in multi if i in finals[a] and i in finals[b]]
        kappas[f"{a}~{b}"] = cohen_kappa([finals[a][i] for i in common], [finals[b][i] for i in common])
    kappa = float(np.nanmean(list(kappas.values()))) if kappas else float("nan")
    a, b = names[0], names[1]
    common = [i for i in multi if i in finals[a] and i in finals[b]]
    cm = confusion([finals[a][i] for i in common], [finals[b][i] for i in common], C)
    write(f"annotators: {', '.join(names)}; items labelled by at least two: {len(multi)}")
    write(f"raw agreement {len(agree)}/{len(multi)} = {len(agree) / max(len(multi), 1):.3f} "
          f"(95% Wilson interval {lo:.3f}-{hi:.3f})")
    write(("Cohen's kappa " if len(names) == 2 else "mean pairwise Cohen's kappa ") + f"{kappa:.3f}")
    write(_fmt_matrix(cm, letters, a, b))
    kappa_warning = bool(kappa < KAPPA_WARN)
    if kappa_warning:
        write(f"WARNING: kappa {kappa:.2f} is below {KAPPA_WARN}: the guidelines are probably ambiguous. Revise the "
              "task or the class definitions before evaluation, not after.")

    hpath = human_labels_path(d, name)
    previous = {}
    if hpath.exists():
        for line in hpath.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                previous[int(r["id"])] = (int(r["label"]), r["source"])
    consensus: dict[int, tuple[int, str]] = {i: (finals[names[0]][i] if i in finals[names[0]]
                                                 else next(finals[w][i] for w in names if i in finals[w]), "agreed")
                                             for i in agree}
    disputed = [i for i in multi if i not in agree]
    for i in disputed:
        if i in previous and previous[i][1] == "adjudicated":
            consensus[i] = previous[i]
    todo = [i for i in disputed if i not in consensus]
    if adjudicate and todo:
        write(f"\nadjudication: {len(todo)} disagreement(s); choose the final label together "
              "(any option letter), s to leave an item out, q to stop (progress is saved)")
        for k, i in enumerate(todo, 1):
            options = sorted({finals[w][i] for w in names if i in finals[w]})
            write(f"\n[{k}/{len(todo)}]")
            write(textwrap.fill(texts.get(i, ""), width=88, initial_indent="  ", subsequent_indent="  "))
            write("  competing labels: " + "; ".join(f"{letters[o]}. {task.labels[o]}" for o in options))
            while True:
                try:
                    key = read(f"final label ({'/'.join(letters)}), s leave out, q stop: ").strip()
                except EOFError:
                    key = "q"
                if len(key) == 1 and key.upper() in letters:
                    consensus[i] = (letters.index(key.upper()), "adjudicated")
                    _write_consensus(hpath, consensus)
                    break
                if key.lower() in ("s", "q"):
                    break
                write(f"unknown key {key!r}")
            if key.lower() == "q":
                break
    left_out = sum(1 for i in disputed if i not in consensus)
    _write_consensus(hpath, consensus)
    n_adj = sum(1 for v in consensus.values() if v[1] == "adjudicated")
    write(f"\nconsensus: {len(consensus)} items ({len(agree)} agreed, {n_adj} adjudicated) -> {hpath.name}; "
          f"{left_out} disagreement(s) left out" + ("" if adjudicate else " (use --adjudicate to settle them)"))

    # the reference model against the human consensus (evaluation pool of this recording)
    from .reference import load_reference

    rcfg = json.loads(json.dumps(cfg))
    rcfg["dataset"].update({"source": "trace", "task": task.name})
    rcfg["dataset"]["trace"]["eval"] = name
    ref = load_reference(rcfg, "eval")
    both = sorted(i for i in consensus if i in ref)
    ref_block: dict = {"n": len(both)}
    if both:
        y_h = [consensus[i][0] for i in both]
        y_r = [ref[i] for i in both]
        k_ok = sum(x == y for x, y in zip(y_h, y_r))
        rlo, rhi = wilson_interval(k_ok, len(both))
        per_class = {}
        for c in range(C):
            tp = sum(1 for x, y in zip(y_h, y_r) if x == c and y == c)
            pred = sum(1 for y in y_r if y == c)
            true = sum(1 for x in y_h if x == c)
            per_class[task.labels[c]] = {"precision": tp / pred if pred else None, "recall": tp / true if true else None,
                                         "support": true}
        rcm = confusion(y_h, y_r, C)
        ref_block.update({"agreement": k_ok / len(both), "agreement_ci95": [rlo, rhi], "per_class": per_class,
                          "confusion_human_rows_reference_cols": rcm, "kappa": cohen_kappa(y_h, y_r)})
        write(f"\nreference model vs human consensus: {k_ok}/{len(both)} = {k_ok / len(both):.3f} "
              f"(95% Wilson interval {rlo:.3f}-{rhi:.3f})")
        for lab, v in per_class.items():
            p = "-" if v["precision"] is None else f"{v['precision']:.2f}"
            r = "-" if v["recall"] is None else f"{v['recall']:.2f}"
            write(f"  {lab:<28} precision {p:>5}  recall {r:>5}  (n={v['support']})")
        write(_fmt_matrix(rcm, letters, "human", "reference"))
    else:
        write("\nreference model vs human consensus: no consensus item has a reference label yet (run "
              f"python -m slosh.reference with dataset.trace.eval={name})")
    report = {
        "trace": name, "task": task.name, "labels": list(task.labels), "annotators": names,
        "items_with_two_or_more_labels": len(multi), "raw_agreement": len(agree) / len(multi) if multi else None,
        "raw_agreement_ci95": [lo, hi], "kappa": kappa, "kappa_pairwise": kappas, "kappa_warning": kappa_warning,
        "confusion_first_two": {"rows": a, "cols": b, "matrix": cm},
        "consensus": {"items": len(consensus), "agreed": len(agree), "adjudicated": n_adj, "left_out": left_out},
        "reference_vs_human": ref_block,
    }
    (d / f"{name}.agreement.json").write_text(json.dumps(report, indent=2, default=lambda x: None))
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Annotator agreement, consensus labels, reference vs humans.")
    add_common_args(ap)
    ap.add_argument("--trace", required=True, help="recording name, e.g. bsky-eval")
    ap.add_argument("--adjudicate", action="store_true", help="settle disagreements together, item by item")
    ap.add_argument("--task", default=None, help="task (default: the recording's task_hint)")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.overrides, check_files=False)
        d = resolve(cfg["dataset"]["trace"]["dir"])
        name = check_name(args.trace)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trace = Trace.load(d, name)
        task = pick_task(args.task, trace, cfg)
        run(cfg, name, task, args.adjudicate, {it.id: it.text for it in trace.items})
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
