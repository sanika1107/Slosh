"""Experiment grid on recorded excerpts (R-EXP-1..3)."""
from __future__ import annotations

import argparse

import pytest

from slosh.experiment import Excerpt, main, parse_excerpt_spec, plan

ALL7 = ["slosh", "reference_only", "static_cascade", "ocl_style", "load_adaptive", "random_shed", "proxy_only"]


def test_excerpt_grammar_three_forms():
    """R-EXP-1: label=start-end, label=start-end@speed, label=start-end@target:X."""
    assert parse_excerpt_spec("surge=3600-4200") == Excerpt("surge", 3600.0, 4200.0, 1.0, None)
    assert parse_excerpt_spec("fast=0-600@2.5") == Excerpt("fast", 0.0, 600.0, 2.5, None)
    assert parse_excerpt_spec("stress=3600-4200@target:1.5") == Excerpt("stress", 3600.0, 4200.0, 1.0, 1.5)
    assert parse_excerpt_spec("q_2=10.5-70.25").start == 10.5


@pytest.mark.parametrize("bad", ["surge", "surge=4200-3600", "=0-10", "s=0-10@", "s=0-10@target:", "s=0-10@x",
                                 "s=a-b", "s=0-10@0", "s=0-10@target:0", "bad label=0-10"])
def test_excerpt_grammar_rejects_bad_input(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_excerpt_spec(bad)


def test_excerpt_overrides():
    """R-EXP-1: each run gets workload.kind=recorded and the excerpt keys."""
    assert parse_excerpt_spec("stress=10-20@target:1.5").overrides() == [
        "workload.kind=recorded", "workload.recorded.start_s=10", "workload.recorded.end_s=20",
        "workload.recorded.label=stress", "workload.recorded.speed=1", "workload.recorded.target_mean_rate=1.5"]
    assert "workload.recorded.target_mean_rate=null" in parse_excerpt_spec("s=0-5@2").overrides()


def test_seed_split_between_randomised_and_deterministic_arms():
    """R-EXP-2: slosh and random_shed use --seeds, every other policy --det-seeds."""
    ex = [parse_excerpt_spec("surge=0-600")]
    grid = plan(ALL7, [], ["mmpp"], ex, [1, 2, 3], [1])
    by_policy = {}
    for seed, _, _, _, policy, _ in grid:
        by_policy.setdefault(policy, []).append(seed)
    assert by_policy["slosh"] == [1, 2, 3] and by_policy["random_shed"] == [1, 2, 3]
    for p in ("reference_only", "static_cascade", "ocl_style", "load_adaptive", "proxy_only"):
        assert by_policy[p] == [1]


def test_full_protocol_grid_counts():
    """Section 8.3: main comparison 44 runs, ablations 36 runs."""
    ex4 = [parse_excerpt_spec(s) for s in ("surge=0-600", "typical=600-1200", "quiet=1200-1800",
                                           "stress=0-600@target:1.5")]
    assert len(plan(ALL7, [], [], ex4, [1, 2, 3], [1])) == 44
    variants = ["no_stratify", "no_virtual_queue", "fixed_eligibility", "fixed_alpha", "no_guard", "naive_estimator"]
    ex2 = [ex4[0], ex4[3]]
    assert len(plan([], variants, [], ex2, [1, 2, 3], [1])) == 36


def test_default_det_seeds_keeps_old_grid():
    """Without --excerpts and --det-seeds the grid is the old product of seeds, workloads and arms."""
    grid = plan(["slosh", "reference_only"], ["fixed_alpha"], ["steady", "flash"], [], [1, 2], [1, 2])
    assert [(s, w, a) for s, w, _, a, _, _ in grid] == [
        (s, w, a) for s in (1, 2) for w in ("steady", "flash") for a in ("slosh", "reference_only", "slosh-fixed_alpha")]
    assert grid[0][2] == ["workload.kind=steady"]


def test_dry_run_names_and_workloads_ignored(capsys, tmp_path):
    """R-EXP-1/3: run folders <label>_<arm>_s<seed>; --workloads is ignored when --excerpts is given;
    nothing is started or created."""
    main(["--name", "acc_grid", "--policies", "slosh", "reference_only", "--excerpts", "surge=10-610",
          "stress=10-610@target:1.5", "--workloads", "flash", "--seeds", "1", "2", "--det-seeds", "1", "--dry-run",
          "--set", f"run.out_dir={tmp_path}"])
    out = capsys.readouterr().out
    assert "acc_grid: 6 planned runs (dry run" in out
    for name in ("acc_grid/surge_slosh_s1", "acc_grid/surge_slosh_s2", "acc_grid/surge_reference_only_s1",
                 "acc_grid/stress_slosh_s1", "acc_grid/stress_slosh_s2", "acc_grid/stress_reference_only_s1"):
        assert name in out
    assert "flash" not in out.replace("--workloads ignored", "") and "_s2   workload=surge policy=slosh" in out
    assert not list(tmp_path.iterdir())
