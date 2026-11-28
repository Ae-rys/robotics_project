#!/usr/bin/env python
"""Train an off-policy agent + HER on FetchPush with (optional) dynamics randomization.

Examples
--------
    python scripts/train.py --config ff_rand.yaml --seed 0
    python scripts/train.py --config ff_rand.yaml --seed 0 --profile gpu   # Kaggle / GPU
    python scripts/train.py --config lstm_rand.yaml --seed 0 --profile gpu # recurrent agent (RDPG)
    python scripts/train.py --config ff_rand.yaml --seed 1 --set stages.0.timesteps=2e5 eval.freq=10000
    python scripts/train.py --config ideal2rand.yaml --seed 0 \
        --init-from runs/ff_norand/seed0/model.zip       # Josifovski-style fine-tuning

A run writes to ``<out_dir>/<name>/seed<seed>/``:
    config.yaml       resolved config
    eval.csv          periodic success rate on every eval domain (learning curves)
    progress.csv, events.*   SB3 logger (tensorboard)
    model.zip|.pt     final policy, SB3 zip or RDPG torch file (+ model_stage<i> after each stage)
    final_eval.csv    final evaluation with more episodes
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sb3_contrib import TQC  # noqa: E402
from stable_baselines3 import DDPG, SAC, TD3, HerReplayBuffer  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.noise import NormalActionNoise  # noqa: E402

from s2r.config import ROOT, apply_overrides, apply_profile, as_number, load_config  # noqa: E402
from s2r.envs import make_vec_env, set_domain  # noqa: E402
from s2r.evaluation import MultiDomainEvalCallback, evaluate_domains  # noqa: E402

ALGOS = {"tqc": TQC, "sac": SAC, "td3": TD3, "ddpg": DDPG}


def build_model(cfg: dict, env, seed: int, device: str):
    a = dict(cfg["algo"])
    name = a.pop("name")
    cls = ALGOS[name]
    her = a.pop("her", {}) or {}
    policy_kwargs = dict(net_arch=list(a.pop("net_arch", [256, 256, 256])))
    if name == "tqc":
        policy_kwargs["n_critics"] = int(a.pop("n_critics", 2))
    noise_std = a.pop("action_noise", None)
    kwargs = {k: as_number(v) for k, v in a.items()}
    if noise_std and name in ("td3", "ddpg"):
        n = env.action_space.shape[0]
        kwargs["action_noise"] = NormalActionNoise(np.zeros(n), float(noise_std) * np.ones(n))
    if "train_freq" in kwargs and isinstance(kwargs["train_freq"], list):
        kwargs["train_freq"] = tuple(kwargs["train_freq"])
    return cls("MultiInputPolicy", env, replay_buffer_class=HerReplayBuffer, replay_buffer_kwargs=her,
               policy_kwargs=policy_kwargs, seed=seed, device=device, verbose=0, **kwargs)


def train_sb3(cfg: dict, run_dir: Path, seed: int, device: str):
    stages = cfg["stages"]
    env = make_vec_env(cfg["env"], stages[0]["domain"], n_envs=int(cfg.get("n_envs", 1)), seed=seed,
                       subproc=bool(cfg.get("subproc", True)))

    if cfg.get("init_from"):
        cls = ALGOS[cfg["algo"]["name"]]
        model = cls.load(cfg["init_from"], env=env, device=device,
                         custom_objects={"learning_rate": as_number(cfg["algo"].get("learning_rate", 1e-3))})
        print(f"Loaded initial weights from {cfg['init_from']}")
    else:
        model = build_model(cfg, env, seed, device)
    model.set_logger(configure(str(run_dir), ["stdout", "csv", "tensorboard"] if cfg.get("verbose_log") else ["csv", "tensorboard"]))

    ev = cfg["eval"]
    cb = MultiDomainEvalCallback(cfg["env"], ev["domains"], eval_freq=int(as_number(ev["freq"])),
                                 n_episodes=int(ev["n_episodes"]), csv_path=run_dir / "eval.csv",
                                 seed=int(ev.get("seed", 12345)))

    t0 = time.time()
    for i, st in enumerate(stages):
        steps = int(as_number(st["timesteps"]))
        print(f"== stage {i}: domain={st['domain']}  timesteps={steps}")
        set_domain(env, st["domain"])
        cb.stage = f"{i}:{st['domain'] if isinstance(st['domain'], str) else 'custom'}"
        model.learn(steps, callback=cb, reset_num_timesteps=False, log_interval=10,
                    progress_bar=bool(cfg.get("progress_bar", False)))
        if len(stages) > 1:
            model.save(run_dir / f"model_stage{i}.zip")
    model.save(run_dir / "model.zip")
    if cfg.get("save_replay_buffer", False):
        model.save_replay_buffer(run_dir / "replay_buffer.pkl")
    print(f"Training done in {(time.time() - t0) / 60:.1f} min")
    env.close()
    return model, t0



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML in configs/experiments/ (or a path)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--name", default=None, help="override run name")
    p.add_argument("--init-from", default=None, help="model.zip (SB3) or model.pt (rdpg) to start from (fine-tuning)")
    p.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. algo.batch_size=256")
    p.add_argument("--profile", default=None, help="configs/profiles/<name>.yaml, e.g. gpu")
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=2, help="torch CPU threads per run")
    args = p.parse_args()

    cfg = apply_overrides(apply_profile(load_config(args.config), args.profile), args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.name:
        cfg["name"] = args.name
    if args.init_from:
        cfg["init_from"] = args.init_from
    seed = int(cfg.get("seed", 0))
    torch.set_num_threads(args.threads)

    run_dir = ROOT / cfg.get("out_dir", "runs") / cfg["name"] / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "eval.csv").exists():
        (run_dir / "eval.csv").unlink()
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Run dir: {run_dir}  (device={args.device}, cuda available={torch.cuda.is_available()})")

    if cfg["algo"]["name"] == "rdpg":  # recurrent agent (LSTM), own training loop
        from s2r.rdpg import train_rdpg

        t0 = time.time()
        model = train_rdpg(cfg, run_dir, device=args.device, init_from=cfg.get("init_from"))
    else:
        model, t0 = train_sb3(cfg, run_dir, seed, args.device)

    fe = cfg.get("final_eval", {})
    if fe.get("n_episodes", 0):
        doms = fe.get("domains", cfg["eval"]["domains"])
        res = evaluate_domains(model, cfg["env"], {d: d for d in doms}, int(fe["n_episodes"]),
                               seed=int(fe.get("seed", 777)))
        df = pd.DataFrame([dict(domain=k, **v) for k, v in res.items()])
        df.to_csv(run_dir / "final_eval.csv", index=False)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
