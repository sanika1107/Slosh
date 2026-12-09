"""The experiment grid of the proposal: policies x workloads x seeds, plus SLOSH ablations.

    python -m slosh.experiment --name main --policies slosh reference_only static_cascade \\
        load_adaptive random_shed proxy_only --workloads steady mmpp flash --seeds 1 2 3
    python -m slosh.experiment --name ablation --variants no_stratify no_virtual_queue fixed_alpha \\
        --workloads mmpp flash --seeds 1 2 3

On recordings of a public stream the workload axis is a list of excerpts (labels and offsets as
printed by `python -m slosh.trace summary`), optionally time-compressed:

    python -m slosh.experiment --config configs/live-bluesky.yaml --name live_main \\
        --policies slosh reference_only static_cascade ocl_style load_adaptive random_shed proxy_only \\
        --excerpts surge=3600-4200 typical=9000-9600 quiet=600-1200 stress=3600-4200@target:1.5 \\
        --seeds 1 2 3 --det-seeds 1

Only `slosh` and `random_shed` use random numbers, so the other policies run with --det-seeds.
Runs that already have a summary.json are skipped, so an interrupted grid can be resumed by
running the same command again. --dry-run prints the planned runs without starting anything.
Results land in runs/<name>/results.csv, results_by_policy.csv, paired_tests.csv and figures/.
"""
from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass

from .config import POLICIES, add_common_args, load_config, resolve

VARIANTS = {
    "full": [],
    "no_stratify": ["policy.stratify=false"],
    "no_virtual_queue": ["policy.use_virtual_queue=false"],
    "fixed_eligibility": ["policy.adapt_eligibility=false"],
    "fixed_alpha": ["policy.adapt_alpha=false"],
    "no_guard": ["policy.deadline_guard=false"],
    "naive_estimator": ["policy.estimator=naive"],
}
RANDOMISED = ("slosh", "random_shed")
_NUM = r"\d+(?:\.\d+)?"
_SPEC = re.compile(rf"^(?P<label>[A-Za-z0-9_][A-Za-z0-9_-]*)=(?P<start>{_NUM})-(?P<end>{_NUM})"
                   rf"(?:@(?:(?P<target>target:)(?P<x>{_NUM})|(?P<speed>{_NUM})))?$")


@dataclass(frozen=True)
class Excerpt:
    label: str
    start: float
    end: float
    speed: float = 1.0
    target: float | None = None

    def overrides(self) -> list[str]:
        return ["workload.kind=recorded", f"workload.recorded.start_s={self.start:g}",
                f"workload.recorded.end_s={self.end:g}", f"workload.recorded.label={self.label}",
                f"workload.recorded.speed={self.speed:g}",
                f"workload.recorded.target_mean_rate={'null' if self.target is None else f'{self.target:g}'}"]


def parse_excerpt_spec(spec: str) -> Excerpt:
    """label=start-end, label=start-end@speed or label=start-end@target:X."""
    m = _SPEC.match(spec.strip())
    if not m:
        raise argparse.ArgumentTypeError(
            f"--excerpts {spec!r}: expected label=START-END, label=START-END@SPEED or label=START-END@target:X "
            "(e.g. surge=3600-4200, fast=3600-4200@2, stress=3600-4200@target:1.5)")
    start, end = float(m["start"]), float(m["end"])
    if end <= start:
        raise argparse.ArgumentTypeError(f"--excerpts {spec!r}: END must be greater than START")
    if m["target"]:
        x = float(m["x"])
        if x <= 0:
            raise argparse.ArgumentTypeError(f"--excerpts {spec!r}: the target rate must be > 0")
        return Excerpt(m["label"], start, end, 1.0, x)
    speed = float(m["speed"]) if m["speed"] else 1.0
    if speed <= 0:
        raise argparse.ArgumentTypeError(f"--excerpts {spec!r}: the speed must be > 0")
    return Excerpt(m["label"], start, end, speed, None)


def plan(policies: list[str], variants: list[str], workloads: list[str], excerpts: list[Excerpt],
         seeds: list[int], det_seeds: list[int]) -> list[tuple[int, str, list[str], str, str, list[str]]]:
    """The planned runs as (seed, workload label, workload overrides, arm label, policy, arm overrides)."""
    arms = [(p, p, []) for p in policies] + [(f"slosh-{v}", "slosh", VARIANTS[v]) for v in variants]
    axis = [(e.label, e.overrides()) for e in excerpts] if excerpts else [(w, [f"workload.kind={w}"]) for w in workloads]
    out = []
    for seed in sorted(set(seeds) | set(det_seeds)):
        for wlabel, wover in axis:
            for alabel, policy, extra in arms:
                if seed in (seeds if policy in RANDOMISED else det_seeds):
                    out.append((seed, wlabel, wover, alabel, policy, extra))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run a grid of SLOSH experiments.")
    add_common_args(ap)
    ap.add_argument("--name", default=None, help="experiment folder under runs/ (default exp_<time>)")
    ap.add_argument("--policies", nargs="+", default=[], choices=POLICIES)
    ap.add_argument("--variants", nargs="+", default=[], choices=list(VARIANTS),
                    help="SLOSH ablation variants (each runs policy=slosh with the listed change)")
    ap.add_argument("--workloads", nargs="+", default=["steady", "mmpp", "flash"])
    ap.add_argument("--excerpts", nargs="+", default=[], type=parse_excerpt_spec, metavar="SPEC",
                    help="recorded excerpts label=START-END[@SPEED|@target:X]; replaces --workloads")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--det-seeds", nargs="+", type=int, default=None,
                    help="seeds for the deterministic policies (all but slosh and random_shed); default --seeds")
    ap.add_argument("--pause", type=float, default=10.0, help="seconds to wait between runs")
    ap.add_argument("--dry-run", action="store_true", help="print the planned runs and exit without running")
    args = ap.parse_args(argv)
    if not args.policies and not args.variants:
        ap.error("give --policies and/or --variants")
    labels = [e.label for e in args.excerpts]
    if len(set(labels)) != len(labels):
        ap.error("--excerpts labels must be unique")
    det_seeds = args.det_seeds if args.det_seeds is not None else args.seeds
    grid = plan(args.policies, args.variants, args.workloads, args.excerpts, args.seeds, det_seeds)
    exp = args.name or time.strftime("exp_%Y%m%d-%H%M%S")

    if args.dry_run:
        print(f"[experiment] {exp}: {len(grid)} planned runs (dry run, nothing is started)")
        if args.excerpts:
            print("[experiment] workload axis: --excerpts " + " ".join(
                f"{e.label}={e.start:g}-{e.end:g}" + (f"@target:{e.target:g}" if e.target is not None else
                                                      (f"@{e.speed:g}" if e.speed != 1.0 else ""))
                for e in args.excerpts) + " (--workloads ignored)")
        for i, (seed, wlabel, _, alabel, policy, _) in enumerate(grid, 1):
            print(f"  {i:3d}  {exp}/{wlabel}_{alabel}_s{seed}   workload={wlabel} policy={policy} seed={seed}")
        return

    from .evaluate import compare
    from .run import run_single

    cfg = load_config(args.config, args.overrides)
    root = resolve(cfg["run"]["out_dir"]) / exp
    print(f"[experiment] {exp}: {len(grid)} runs -> {root}")
    for i, (seed, wlabel, wover, alabel, policy, extra) in enumerate(grid, 1):
        folder = f"{wlabel}_{alabel}_s{seed}"
        name = f"{exp}/{folder}"
        if (root / folder / "summary.json").exists():
            print(f"[experiment] {i}/{len(grid)} {name}: already done, skipping")
            continue
        print(f"[experiment] {i}/{len(grid)} {name}")
        overrides = list(args.overrides) + [f"policy.name={policy}", *wover, f"run.seed={seed}", *extra]
        run_folder = root / folder
        run_folder.mkdir(parents=True, exist_ok=True)
        (run_folder / "variant.txt").write_text(alabel)
        try:
            run_single(args.config, overrides, name=name)
        except Exception as exc:  # noqa: BLE001 - keep the grid going
            print(f"[experiment] run {name} failed: {exc}")
        time.sleep(args.pause)
    compare(root)


if __name__ == "__main__":
    main()
