"""Configuration loading: defaults, YAML overrides and --set key=value overrides."""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import re
import time
from typing import Any, Iterable
from urllib.parse import urlsplit

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"

POLICIES = (
    "slosh",
    "reference_only",
    "static_cascade",
    "ocl_style",
    "load_adaptive",
    "random_shed",
    "proxy_only",
)
WORKLOADS = ("steady", "mmpp", "step", "flash", "trace", "recorded")
SOURCES = ("csv", "huggingface", "trace")
CAPTURE_SOURCES = ("bluesky", "wikipedia")


def deep_merge(base: dict, extra: dict | None) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if key not in out:
            raise KeyError(f"unknown config key '{key}'")
        if isinstance(value, dict) and isinstance(out[key], dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_path(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            raise KeyError(f"unknown config section '{key}' in '{dotted}'")
        node = node[key]
    if keys[-1] not in node:
        raise KeyError(f"unknown config key '{dotted}'")
    node[keys[-1]] = value


def load_config(paths: Iterable[str] = (), overrides: Iterable[str] = (), check_files: bool = True) -> dict:
    """Defaults, then YAML files, then --set overrides; validated. check_files=False skips the
    check that the recordings named by dataset.trace exist (used by the tools that create or
    inspect recordings, which do not read the configured pools)."""
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    for path in paths or ():
        extra = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8")) or {}
        cfg = deep_merge(cfg, extra)
    for item in overrides or ():
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got '{item}'")
        key, raw = item.split("=", 1)
        set_path(cfg, key.strip(), yaml.safe_load(raw))
    apply_api_keys(cfg)
    validate(cfg, check_files=check_files)
    return cfg


def _dotenv() -> dict:
    """KEY=value lines of slosh-system/.env (ignored by git), if the file exists."""
    path = ROOT / ".env"
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def apply_api_keys(cfg: dict) -> None:
    """Fill models.<tier>.api_key from OLLAMA_API_KEY (environment, then .env) for tiers served by
    Ollama Cloud, so the key never has to be written into a config file."""
    key = os.environ.get("OLLAMA_API_KEY") or _dotenv().get("OLLAMA_API_KEY")
    for tier in ("tier2", "tier3"):
        t = cfg.get("models", {}).get(tier) or {}
        if not t.get("api_key") and key and is_ollama_cloud(str(t.get("base_url", ""))):
            t["api_key"] = key


def is_ollama_cloud(url: str) -> bool:
    """True only for https://ollama.com or a subdomain of it, so the key is never sent elsewhere
    (e.g. to http://ollama.com.example.net) or over plain HTTP."""
    u = urlsplit(url)
    host = (u.hostname or "").lower()
    return u.scheme == "https" and (host == "ollama.com" or host.endswith(".ollama.com"))


def redacted(cfg: dict) -> dict:
    """A copy of the config that is safe to write to disk or show: API keys replaced."""
    out = copy.deepcopy(cfg)
    for t in (out.get("models") or {}).values():
        if isinstance(t, dict) and t.get("api_key"):
            t["api_key"] = "***"
    return out


def validate(cfg: dict, check_files: bool = True) -> None:
    pol = cfg["policy"]
    if pol["name"] not in POLICIES:
        raise ValueError(f"policy.name must be one of {POLICIES}")
    if cfg["workload"]["kind"] not in WORKLOADS:
        raise ValueError(f"workload.kind must be one of {WORKLOADS}")
    win = cfg["window"]
    if win["deadline_s"] <= win["grace_s"] + win["guard_margin_s"]:
        raise ValueError("window.deadline_s must exceed grace_s + guard_margin_s")
    if not 0 < pol["alpha"] <= 1 or not 0 < pol["pi_min"] <= 1:
        raise ValueError("policy.alpha and policy.pi_min must lie in (0, 1]")
    if sorted(pol["conf_bins"]) != list(pol["conf_bins"]):
        raise ValueError("policy.conf_bins must be increasing")
    hint = pol.get("peak_rate_hint")
    if hint is not None and (not isinstance(hint, (int, float)) or isinstance(hint, bool) or hint <= 0):
        raise ValueError("policy.peak_rate_hint must be null or a positive rate in items/s, "
                         "e.g. --set policy.peak_rate_hint=6.0 (about 2.4 x the ref_capacity from slosh.calibrate)")
    ds, w = cfg["dataset"], cfg["workload"]
    if ds["source"] not in SOURCES:
        raise ValueError(f"dataset.source must be one of {SOURCES}, e.g. --set dataset.source=trace")
    if w["kind"] == "flash" and ds["source"] == "trace":
        raise ValueError("flash needs labelled classes; use workload.kind=recorded "
                         "(--set workload.kind=recorded)")
    if w["kind"] == "recorded":
        if ds["source"] != "trace":
            raise ValueError("workload.kind=recorded replays a recording: add --set dataset.source=trace "
                             "--set dataset.trace.eval=<name> (record one with python -m slosh.capture), "
                             "or use --config configs/live-bluesky.yaml")
        r = w["recorded"]
        start, end, speed, target = r["start_s"], r["end_s"], r["speed"], r["target_mean_rate"]
        if not isinstance(start, (int, float)) or start < 0:
            raise ValueError("workload.recorded.start_s must be a number >= 0 (seconds from the first item)")
        if end is not None and (not isinstance(end, (int, float)) or end <= start):
            raise ValueError(f"workload.recorded.end_s must be null or greater than start_s ({start}), "
                             f"e.g. --set workload.recorded.end_s={float(start) + 600:g}")
        if not isinstance(speed, (int, float)) or speed <= 0:
            raise ValueError("workload.recorded.speed must be > 0 (2.0 replays twice as fast)")
        if target is not None:
            if float(speed) != 1.0:
                raise ValueError("set either workload.recorded.speed or workload.recorded.target_mean_rate, not "
                                 "both: add --set workload.recorded.speed=1.0 or --set "
                                 "workload.recorded.target_mean_rate=null")
            if not isinstance(target, (int, float)) or target <= 0:
                raise ValueError("workload.recorded.target_mean_rate must be null or > 0")
        from .tasks import require_trace  # imported here: tasks imports this module

        require_trace(cfg, check_files=check_files)
    cap = cfg["capture"]
    if cap["source"] not in CAPTURE_SOURCES:
        raise ValueError(f"capture.source must be one of {CAPTURE_SOURCES}, e.g. --source bluesky")
    kf = cap["keep_fraction"]
    if kf is not None and (not isinstance(kf, (int, float)) or isinstance(kf, bool) or not 0 < kf <= 1):
        raise ValueError("capture.keep_fraction must be null or in (0, 1]; choose it with "
                         "python -m slosh.capture --source bluesky --probe 60 --target-rate 1.5")
    if not isinstance(cap["min_chars"], int) or cap["min_chars"] < 1:
        raise ValueError("capture.min_chars must be an integer >= 1, e.g. --set capture.min_chars=20")
    if not isinstance(cap["user_agent"], str):
        raise ValueError("capture.user_agent must be text; on the command line quote it twice because of the "
                         "colon, e.g. --set 'capture.user_agent=\"slosh-research/0.2 (contact: you@uni.example)\"', "
                         "or set it in your YAML config file")
    if not cap["langs"] and not cap["accept_missing_lang"]:
        raise ValueError("capture.langs is empty, so every post would be dropped: e.g. --set capture.langs=[en], "
                         "or --set capture.accept_missing_lang=true")


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", action="append", default=[], help="extra YAML config (repeatable)")
    parser.add_argument("--set", action="append", default=[], dest="overrides", metavar="KEY=VALUE",
                        help="override one config key, e.g. --set policy.name=reference_only (repeatable)")


def resolve(path: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(path)
    return p if p.is_absolute() else ROOT / p


def cache_dir(cfg: dict) -> pathlib.Path:
    d = resolve(cfg["dataset"]["cache_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def tag(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", str(text)).strip("-").lower()


def run_name(cfg: dict) -> str:
    if cfg["run"]["name"]:
        return str(cfg["run"]["name"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"{cfg['workload']['kind']}_{cfg['policy']['name']}_s{cfg['run']['seed']}_{stamp}"


def run_dir(cfg: dict, name: str) -> pathlib.Path:
    d = resolve(cfg["run"]["out_dir"]) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def topic_name(cfg: dict, name: str) -> str:
    return cfg["kafka"]["topic"] or f"slosh-in-{tag(name)}"


def calibration_path(cfg: dict) -> pathlib.Path:
    m = cfg["models"]
    return cache_dir(cfg) / (
        f"calibration_{cfg['dataset']['task']}_{tag(m['tier2']['model'])}_{tag(m['tier3']['model'])}.json"
    )


def load_calibration(cfg: dict) -> dict | None:
    path = calibration_path(cfg)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None
