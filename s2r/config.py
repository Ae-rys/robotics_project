"""Experiment configs: YAML files with ``inherit: other.yaml`` and ``--set a.b=value`` overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "configs" / "experiments"


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists() and (EXP_DIR / path).exists():
        path = EXP_DIR / path
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        base = load_config(path.parent / parent)
        # Switching algorithm replaces the whole `algo` block (hyper-parameters don't transfer).
        if "algo" in cfg and cfg["algo"].get("name", base.get("algo", {}).get("name")) != base.get("algo", {}).get("name"):
            base.pop("algo", None)
        cfg = deep_update(base, cfg)
    return cfg


def apply_profile(cfg: dict, profile: str | None) -> dict:
    """Merge configs/profiles/<profile>.yaml (e.g. gpu) on top of an experiment config."""
    if not profile:
        return cfg
    path = ROOT / "configs" / "profiles" / f"{profile}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No profile {path}")
    with open(path) as f:
        prof = yaml.safe_load(f) or {}
    # `per_algo: {tqc: {...}, rdpg: {...}}` is merged into cfg["algo"] for the matching algorithm only.
    per_algo = prof.pop("per_algo", {}) or {}
    cfg = deep_update(cfg, prof)
    algo_name = cfg.get("algo", {}).get("name")
    sb3_like = per_algo.get("sb3", {}) if algo_name in ("tqc", "sac", "td3", "ddpg") else {}
    cfg["algo"] = deep_update(cfg.get("algo", {}), deep_update(sb3_like, per_algo.get(algo_name, {}) or {}))
    cfg["profile"] = profile
    return cfg


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """``["stages.0.timesteps=2e5", "env.history=8"]`` -> nested update (values parsed as YAML)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[int(p)] if isinstance(node, list) else node.setdefault(p, {})
        if isinstance(node, list):
            node[int(leaf)] = yaml.safe_load(raw)
        else:
            node[leaf] = yaml.safe_load(raw)
    return cfg


def as_number(x: Any) -> Any:
    """YAML parses ``1e6`` as a string; convert numeric-looking strings."""
    if isinstance(x, str):
        try:
            f = float(x)
            return int(f) if f.is_integer() else f
        except ValueError:
            return x
    return x
