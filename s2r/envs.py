"""Environment factories."""

from __future__ import annotations

import copy
from typing import Callable

import gymnasium as gym
import gymnasium_robotics
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from .domains import resolve_domain
from .wrappers import HistoryWrapper, SimToRealWrapper

gym.register_envs(gymnasium_robotics)

DEFAULT_ENV_CFG = dict(id="FetchPush-v4", max_episode_steps=50, history=0, time_feature=True)

# Per-task env defaults, applied between DEFAULT_ENV_CFG and the experiment's `env:` block.
# friction_on_table: puck_friction also scales the table friction (see SimToRealWrapper). Off for Push so
# that existing Push results stay valid; on for Slide, where friction is what the task is about.
# Adding a task (e.g. FetchPickAndPlace-v4) = one entry here + its domains and configs.
TASK_DEFAULTS: dict[str, dict] = {
    "FetchPush-v4": dict(friction_on_table=False),
    "FetchSlide-v4": dict(friction_on_table=True),
    "FetchReach-v4": dict(friction_on_table=False),  # no object: puck parameters are ignored
}


def resolve_env_cfg(env_cfg: dict | None = None) -> dict:
    task = (env_cfg or {}).get("id", DEFAULT_ENV_CFG["id"])
    if task not in TASK_DEFAULTS:
        raise ValueError(f"unsupported task {task!r}; known: {list(TASK_DEFAULTS)} (add it to TASK_DEFAULTS)")
    return {**DEFAULT_ENV_CFG, **TASK_DEFAULTS[task], **(env_cfg or {})}


def make_env(env_cfg: dict | None = None, domain: str | dict | None = None,
             seed: int | None = None, render_mode: str | None = None) -> gym.Env:
    cfg = resolve_env_cfg(env_cfg)
    dom = resolve_domain(domain) if isinstance(domain, str) else dict(domain or {})
    engine = dom.pop("engine", "mujoco")  # domains with `engine: drake` run in Drake (pseudo-"real" world)
    if engine == "drake":
        from .drake_fetch import make_drake_env, wrap_drake

        assert cfg["id"] == "FetchPush-v4", "Drake: FetchPush only"
        env = make_drake_env(int(cfg["max_episode_steps"]), render_mode=render_mode, **dom.pop("drake", {}))
        env = wrap_drake(env, dom, seed)
    elif engine == "mujoco":
        env = gym.make(cfg["id"], max_episode_steps=int(cfg["max_episode_steps"]), render_mode=render_mode)
        env = SimToRealWrapper(env, dom, seed=seed, friction_on_table=bool(cfg["friction_on_table"]))
    else:
        raise ValueError(f"unknown engine {engine!r}")
    if cfg.get("history", 0):
        env = HistoryWrapper(env, int(cfg["history"]))
    if cfg.get("time_feature", False):
        from sb3_contrib.common.wrappers import TimeFeatureWrapper
        # TimeFeatureWrapper mutates env.observation_space in place: give it a private copy.
        env.observation_space = copy.deepcopy(env.observation_space)
        env = TimeFeatureWrapper(env, max_steps=int(cfg["max_episode_steps"]))
    env.reset(seed=seed)
    return env


def _thunk(env_cfg, domain, seed) -> Callable[[], gym.Env]:
    return lambda: make_env(env_cfg, domain, seed)


def make_vec_env(env_cfg: dict | None, domain: str | dict | None, n_envs: int = 1,
                 seed: int = 0, subproc: bool = True) -> VecEnv:
    dom = resolve_domain(domain) if isinstance(domain, str) else dict(domain or {})
    fns = [_thunk(env_cfg, dom, seed + 1000 * i) for i in range(n_envs)]
    vec = SubprocVecEnv(fns) if (subproc and n_envs > 1) else DummyVecEnv(fns)
    vec.seed(seed)
    return vec


def set_domain(vec_env: VecEnv, domain: str | dict) -> None:
    dom = resolve_domain(domain) if isinstance(domain, str) else dict(domain or {})
    vec_env.env_method("set_domain", dom)
