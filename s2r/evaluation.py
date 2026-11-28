"""Evaluation of a policy on one or several domains + a training callback."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .domains import resolve_domain
from .envs import make_env


def run_episodes(model, env, n_episodes: int, seed: int = 12345, deterministic: bool = True) -> dict:
    """Success = puck within threshold of the goal at the *final* step (Peng et al.)."""
    succ, rets, dists = [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)  # same seeds => common random numbers across models
        if hasattr(model, "reset_state"):  # recurrent policies: clear the LSTM memory z_t
            model.reset_state()
        done, ret, info = False, 0.0, {}
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, term, trunc, info = env.step(action)
            ret += float(r)
            done = term or trunc
        succ.append(float(info.get("is_success", 0.0)))
        rets.append(ret)
        dists.append(float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])))
    n = len(succ)
    return dict(success=float(np.mean(succ)), success_se=float(np.std(succ) / np.sqrt(n)),
                ret=float(np.mean(rets)), final_dist=float(np.mean(dists)), n=n)


def evaluate_domains(model, env_cfg: dict, domains: dict[str, str | dict], n_episodes: int,
                     seed: int = 12345, deterministic: bool = True) -> dict[str, dict]:
    out = {}
    for name, dom in domains.items():
        env = make_env(env_cfg, dom, seed=seed)
        out[name] = run_episodes(model, env, n_episodes, seed=seed, deterministic=deterministic)
        env.close()
    return out


class DomainEvaluator:
    """Periodic evaluation on several domains, appended to ``eval.csv`` (works for any model with .predict)."""

    COLUMNS = ["timesteps", "stage", "domain", "success", "success_se", "ret", "final_dist", "wall"]

    def __init__(self, env_cfg: dict, domains: list[str] | dict, n_episodes: int, csv_path: str | Path,
                 seed: int = 12345, verbose: int = 1):
        if isinstance(domains, list):
            domains = {d: d for d in domains}
        self.domains = {k: (resolve_domain(v) if isinstance(v, str) else v) for k, v in domains.items()}
        self.env_cfg, self.n_episodes, self.seed, self.verbose = env_cfg, n_episodes, seed, verbose
        self.csv_path = Path(csv_path)
        self._envs: dict = {}
        self._t0 = time.time()
        self._last: tuple | None = None

    def open(self) -> None:
        if not self._envs:
            self._envs = {k: make_env(self.env_cfg, d, seed=self.seed) for k, d in self.domains.items()}

    def evaluate(self, model, timesteps: int, stage: str = "") -> dict[str, dict]:
        if self._last is not None and self._last[0] == timesteps:  # already evaluated this model state
            return self._last[1]
        self.open()
        new = not self.csv_path.exists()
        out, msg = {}, []
        with open(self.csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(self.COLUMNS)
            for name, env in self._envs.items():
                res = run_episodes(model, env, self.n_episodes, seed=self.seed)
                out[name] = res
                w.writerow([timesteps, stage, name, res["success"], res["success_se"], res["ret"],
                            res["final_dist"], round(time.time() - self._t0, 1)])
                msg.append(f"{name}={res['success']:.2f}")
        if self.verbose:
            print(f"[eval @ {timesteps:>8d}] " + "  ".join(msg), flush=True)
        self._last = (timesteps, out)
        return out

    def close(self) -> None:
        for env in self._envs.values():
            env.close()
        self._envs = {}


class MultiDomainEvalCallback(BaseCallback):
    """SB3 callback: every ``eval_freq`` env steps, run a DomainEvaluator; also log to tensorboard."""

    def __init__(self, env_cfg: dict, domains: list[str] | dict, eval_freq: int, n_episodes: int,
                 csv_path: str | Path, seed: int = 12345, verbose: int = 1):
        super().__init__(verbose)
        self.evaluator = DomainEvaluator(env_cfg, domains, n_episodes, csv_path, seed, verbose)
        self.eval_freq = eval_freq
        self._next = 0
        self.stage = ""

    def _on_training_start(self) -> None:
        self._next = self.num_timesteps  # evaluate right away (also at the start of each stage)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self._next = self.num_timesteps + self.eval_freq
            self.evaluate()
        return True

    def evaluate(self) -> None:
        res = self.evaluator.evaluate(self.model, self.num_timesteps, self.stage)
        for name, r in res.items():
            self.logger.record(f"eval/{name}/success", r["success"])
            self.logger.record(f"eval/{name}/final_dist", r["final_dist"])

    def _on_training_end(self) -> None:
        self.evaluate()
        self.evaluator.close()
