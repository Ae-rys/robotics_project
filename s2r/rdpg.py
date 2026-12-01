"""Recurrent Deterministic Policy Gradient + HER + omniscient critic (Peng et al. 2018, Sec. IV-D/E/F).

Policy      pi(a_t | s_t, z_t, g)          z_t = LSTM memory of (s_t, a_{t-1}), i.e. of the history h_t
Critic      Q(s_t, a_t, y_t, g, mu)        y_t = its own LSTM memory; mu = true dynamics (omniscient,
                                           training only, never given to the policy)

Architecture (Peng Fig. 4), for both networks:
    recurrent branch:   [s_t, a_{t-1}] -> FC(emb) -> ReLU -> LSTM(hid)
    feedforward branch: [s_t, g] (+ a_t, mu for the critic) -> FC(ff) -> ReLU
    head:               concat -> FC(128) -> ReLU -> FC(128) -> ReLU -> tanh (actor) | linear (critic)
The goal only enters the feedforward branch. This is what makes per-timestep HER relabelling valid
for a recurrent model: the memory z_t does not depend on g, so relabelling the goal does not change it.

Training works on whole episodes. Every update samples B stored episodes, relabels goals with the
HER 'future' strategy (prob. k), and unrolls the LSTMs from a zero state over the full episode with
the actions actually executed (BPTT over T steps). Options add TD3-style tricks (twin critics, target
policy smoothing, delayed actor), the HER-paper target clipping to [-1/(1-gamma), 0], the action
L2 penalty and input normalization, all on by default. Turn them all off (configs/experiments/
lstm_rand_plain.yaml) for Peng's plain RDPG. ``recurrent: false`` gives a memoryless agent with the same algorithm, for a fair LSTM vs
FF comparison.

Optional extras (branch ``optim``, all off by default; off = bit-identical to the original code):
* ``aux_mu_coef > 0``: auxiliary system-identification loss. A head on the actor's LSTM output predicts the
  normalized dynamics vector mu at every step, L_aux = mean_t ||f(z_t) - norm(mu)||^2, added to the actor
  loss with weight aux_mu_coef. Recurrent agents only.
* ``layer_norm`` / ``actor_layer_norm``: LayerNorm after every hidden Linear of the critic / actor
  (feedforward branch and head), for stable critics at high update-to-data ratios.
* Automatic Domain Randomization (``adr:`` block of the experiment config): see s2r/adr.py.
"""

from __future__ import annotations

import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import as_number
from .domains import mu_to_vector, resolve_domain, scale_domain

DEFAULTS = dict(
    recurrent=True,            # False = feedforward policy/critic (same algorithm)
    omniscient_critic=True,    # give mu to the critic (Peng); False = critic without mu
    recurrent_critic=True,     # Peng: LSTM critic. False = feedforward critic Q(s, g, a, mu) with an LSTM actor
                               # (asymmetric actor-critic; mu makes the critic's input ~Markov)
    emb=128, hid=128, ff=128, head=[128, 128],   # Peng: 128 everywhere
    learning_rate=5e-4,        # Peng: Adam 5e-4 for both networks
    critic_lr=None,            # default: same as learning_rate
    gamma=0.98,                # HER paper (Peng does not report it)
    tau=0.05,                  # Polyak averaging of the target networks
    batch_episodes=32,         # Peng: 128 episodes per batch (GPU profile)
    updates_per_collect=10,    # gradient updates after each batch of n_envs collected episodes
    buffer_size=1e6,           # in transitions
    n_sampled_goal=4,          # HER: k = 1 - 1/(1+4) = 0.8 (Peng: k = 0.8)
    learning_starts=2000,      # transitions collected before the first update
    action_noise=0.2,          # Gaussian exploration noise (std, in normalized action units)
    random_eps=0.3,            # prob. of a uniformly random action (HER baselines)
    action_l2=1.0,             # penalty on actor output (HER baselines)
    clip_target=True,          # clip TD targets to [-1/(1-gamma), 0] (sparse -1/0 rewards)
    twin_critic=True,          # TD3: min of two critics
    policy_delay=2,            # TD3: actor/target update every k critic updates
    target_noise=0.2, target_noise_clip=0.5,     # TD3 target policy smoothing (0 to disable)
    grad_clip=10.0,            # global grad-norm clipping (LSTM safety). null to disable
    normalize=True,            # running mean/std normalization of obs, goals and mu (HER baselines)
    obs_clip=5.0,              # normalized inputs are clipped to [-5, 5] (unused if normalize=False)
    # ---- optional extras (off by default)
    aux_mu_coef=0.0,           # >0: auxiliary loss, actor LSTM output predicts the normalized mu (recurrent only)
    aux_mu_hidden=[],          # hidden layers of the mu-prediction head ([] = linear head)
    layer_norm=False,          # LayerNorm after each hidden Linear of the critics (ff branch + head)
    actor_layer_norm=False,    # same for the actor
)


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #
class RunningNorm:
    """Running mean/std per feature (HER-baselines style), applied as torch ops on the device."""

    def __init__(self, size: int, device, eps: float = 1e-2, clip: float = 5.0, enabled: bool = True):
        self.size, self.eps, self.clip, self.device, self.enabled = size, eps, clip, device, enabled
        self.sum, self.sumsq, self.count = np.zeros(size), np.zeros(size), 0
        self.mean = torch.zeros(size, device=device)
        self.std = torch.ones(size, device=device)

    def update(self, x: np.ndarray) -> None:
        if self.size == 0:
            return
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.size)
        self.sum += x.sum(0)
        self.sumsq += (x ** 2).sum(0)
        self.count += len(x)
        mean = self.sum / self.count
        std = np.sqrt(np.maximum(self.eps ** 2, self.sumsq / self.count - mean ** 2))
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=self.device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:  # statistics are still tracked (harmless), but inputs pass through raw
            return x
        return self.standardize(x)

    def standardize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalized and clipped, even when ``enabled`` is False (e.g. regression targets)."""
        return torch.clamp((x - self.mean) / self.std, -self.clip, self.clip)

    def state_dict(self) -> dict:
        return dict(sum=self.sum, sumsq=self.sumsq, count=self.count)

    def load_state_dict(self, d: dict) -> None:
        self.sum, self.sumsq, self.count = d["sum"], d["sumsq"], d["count"]
        if self.count:
            self.update(np.zeros((0, self.size)))  # recompute mean/std tensors


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
def mlp(inp: int, hidden: list[int], out: int, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), *([nn.LayerNorm(h)] if layer_norm else []), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def ff_branch(inp: int, out: int, layer_norm: bool = False) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, out), *([nn.LayerNorm(out)] if layer_norm else []), nn.ReLU())


class RecurrentBranch(nn.Module):
    """[s_t, a_{t-1}] -> FC -> ReLU -> LSTM.  With recurrent=False it outputs nothing (dim 0)."""

    def __init__(self, in_dim: int, emb: int, hid: int, recurrent: bool):
        super().__init__()
        self.recurrent = recurrent
        self.out_dim = hid if recurrent else 0
        if recurrent:
            self.emb = nn.Linear(in_dim, emb)
            self.lstm = nn.LSTM(emb, hid, batch_first=True)

    def forward(self, x: torch.Tensor, hc=None):
        if not self.recurrent:
            return x.new_zeros(*x.shape[:-1], 0), None
        out, hc = self.lstm(F.relu(self.emb(x)), hc)
        return out, hc


class Actor(nn.Module):
    def __init__(self, s_dim, g_dim, a_dim, emb, hid, ff, head, recurrent, layer_norm=False,
                 aux_mu_dim=0, aux_hidden=()):
        super().__init__()
        self.rec = RecurrentBranch(s_dim + a_dim, emb, hid, recurrent)
        self.ff = ff_branch(s_dim + g_dim, ff, layer_norm)
        self.head = mlp(self.rec.out_dim + ff, head, a_dim, layer_norm)
        if aux_mu_dim:  # system identification head: z_t -> predicted normalized mu (created last: same init otherwise)
            self.aux = mlp(self.rec.out_dim, list(aux_hidden), aux_mu_dim)

    def act(self, rec, s, g):
        return torch.tanh(self.head(torch.cat([rec, self.ff(torch.cat([s, g], -1))], -1)))

    def forward(self, s, a_prev, g, hc=None):
        rec, hc = self.rec(torch.cat([s, a_prev], -1), hc)
        return self.act(rec, s, g), hc


class Critic(nn.Module):
    def __init__(self, s_dim, g_dim, a_dim, mu_dim, emb, hid, ff, head, recurrent, layer_norm=False):
        super().__init__()
        self.rec = RecurrentBranch(s_dim + a_dim, emb, hid, recurrent)
        self.ff = ff_branch(s_dim + g_dim + a_dim + mu_dim, ff, layer_norm)
        self.head = mlp(self.rec.out_dim + ff, head, 1, layer_norm)

    def q(self, rec, s, g, a, mu):
        mu = mu.unsqueeze(1).expand(-1, s.shape[1], -1)  # (B, mu) -> (B, T, mu): constant per episode
        return self.head(torch.cat([rec, self.ff(torch.cat([s, g, a, mu], -1))], -1)).squeeze(-1)


# --------------------------------------------------------------------------- #
# Episode replay buffer with HER
# --------------------------------------------------------------------------- #
class EpisodeBuffer:
    def __init__(self, n_episodes: int, T: int, o_dim: int, g_dim: int, a_dim: int, mu_dim: int, seed: int = 0):
        self.N, self.T = n_episodes, T
        self.o = np.zeros((n_episodes, T + 1, o_dim), np.float32)
        self.ag = np.zeros((n_episodes, T + 1, g_dim), np.float32)
        self.g = np.zeros((n_episodes, g_dim), np.float32)
        self.a = np.zeros((n_episodes, T, a_dim), np.float32)
        self.mu = np.zeros((n_episodes, mu_dim), np.float32)
        self.ptr, self.size = 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, o, ag, g, a, mu) -> None:
        for i in range(len(o)):
            j = self.ptr
            self.o[j], self.ag[j], self.g[j], self.a[j], self.mu[j] = o[i], ag[i], g[i], a[i], mu[i]
            self.ptr = (self.ptr + 1) % self.N
            self.size = min(self.size + 1, self.N)

    def sample(self, B: int, her_k: float, reward_fn) -> dict:
        idx = self.rng.integers(0, self.size, B)
        T = self.T
        ag = self.ag[idx]                                       # (B, T+1, g)
        t = np.arange(T)[None, :]                               # (1, T)
        # HER 'future': for step t, replace the goal by the achieved goal at a uniform t' in [t+1, T]
        future_t = t + 1 + np.floor(self.rng.random((B, T)) * (T - t)).astype(int)
        relabel = self.rng.random((B, T)) < her_k
        g_future = np.take_along_axis(ag, future_t[..., None], axis=1)
        g = np.where(relabel[..., None], g_future, self.g[idx][:, None, :])  # (B, T, g)
        r = reward_fn(ag[:, 1:], g)                             # reward of transition t: ag_{t+1} vs g_t
        return dict(o=self.o[idx], g=g.astype(np.float32), a=self.a[idx], r=r.astype(np.float32),
                    mu=self.mu[idx])


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
class RDPG:
    def __init__(self, o_dim: int, g_dim: int, a_dim: int, mu_dim: int, T: int, distance_threshold: float,
                 cfg: dict | None = None, device: str = "auto", seed: int = 0):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.cfg = {**DEFAULTS, **{k: as_number(v) for k, v in (cfg or {}).items() if k in DEFAULTS}}
        c = self.cfg
        torch.manual_seed(seed)
        self.dims = dict(o_dim=o_dim, g_dim=g_dim, a_dim=a_dim, mu_dim=mu_dim, T=T,
                         distance_threshold=distance_threshold)
        self.T, self.a_dim, self.thr = T, a_dim, distance_threshold
        mu_in = mu_dim if c["omniscient_critic"] else 0
        net = dict(emb=int(c["emb"]), hid=int(c["hid"]), ff=int(c["ff"]), head=list(c["head"]),
                   recurrent=bool(c["recurrent"]))
        self.aux_coef = float(c["aux_mu_coef"] or 0.0)
        if self.aux_coef > 0 and not net["recurrent"]:
            raise ValueError("aux_mu_coef > 0 needs recurrent: true (the mu head reads the LSTM memory z_t)")
        self.actor = Actor(o_dim, g_dim, a_dim, **net, layer_norm=bool(c["actor_layer_norm"]),
                           aux_mu_dim=mu_dim if self.aux_coef > 0 else 0,
                           aux_hidden=[int(h) for h in (c["aux_mu_hidden"] or [])]).to(self.device)
        n_q = 2 if c["twin_critic"] else 1
        net_q = {**net, "recurrent": bool(c["recurrent"]) and bool(c["recurrent_critic"])}
        self.critics = nn.ModuleList([Critic(o_dim, g_dim, a_dim, mu_in, **net_q, layer_norm=bool(c["layer_norm"]))
                                      for _ in range(n_q)]).to(self.device)
        self.actor_t = copy.deepcopy(self.actor).requires_grad_(False)
        self.critics_t = copy.deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(c["learning_rate"]))
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=float(c["critic_lr"] or c["learning_rate"]))
        norm = dict(clip=float(c["obs_clip"]), enabled=bool(c["normalize"]))
        self.o_norm = RunningNorm(o_dim, self.device, **norm)
        self.g_norm = RunningNorm(g_dim, self.device, **norm)
        self.mu_norm = RunningNorm(mu_dim, self.device, **norm)
        self.n_updates = 0
        self.rng = np.random.default_rng(seed)
        self.reset_state()

    # ---------------------------------------------------------------- acting
    def _t(self, x) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def step_batch(self, obs: np.ndarray, goal: np.ndarray, a_prev: np.ndarray, hc=None, explore: bool = False):
        """One control step for a batch of envs. Returns (actions, new LSTM state)."""
        s = self.o_norm(self._t(obs)).unsqueeze(1)
        g = self.g_norm(self._t(goal)).unsqueeze(1)
        a, hc = self.actor(s, self._t(a_prev).unsqueeze(1), g, hc)
        a = a.squeeze(1).cpu().numpy()
        if explore:
            c = self.cfg
            a = np.clip(a + c["action_noise"] * self.rng.standard_normal(a.shape), -1, 1)
            rand = self.rng.random(len(a)) < c["random_eps"]
            a[rand] = self.rng.uniform(-1, 1, (rand.sum(), self.a_dim))
        return a.astype(np.float32), hc

    def reset_state(self) -> None:
        """Clear the recurrent memory z_t (call at every episode start)."""
        self._hc, self._a_prev = None, np.zeros((1, self.a_dim), np.float32)

    def predict(self, obs: dict, deterministic: bool = True):
        """SB3-like single-env API used by the evaluation code. Keeps z_t between calls."""
        a, self._hc = self.step_batch(obs["observation"][None], obs["desired_goal"][None], self._a_prev,
                                      self._hc, explore=not deterministic)
        self._a_prev = a
        return a[0], None

    # -------------------------------------------------------------- learning
    def reward_fn(self, ag: np.ndarray, g: np.ndarray) -> np.ndarray:
        """FetchPush sparse reward: 0 if ||ag - g|| < threshold, else -1."""
        return -(np.linalg.norm(ag - g, axis=-1) > self.thr).astype(np.float32)

    def update_normalizers(self, o, ag, g, mu) -> None:
        self.o_norm.update(o)
        self.g_norm.update(np.concatenate([ag.reshape(-1, ag.shape[-1]), g.reshape(-1, g.shape[-1])]))
        self.mu_norm.update(mu)

    def _clip_grads(self, params) -> None:
        if self.cfg["grad_clip"]:
            nn.utils.clip_grad_norm_(params, float(self.cfg["grad_clip"]))

    def update(self, batch: dict) -> dict:
        c, T = self.cfg, self.T
        s = self.o_norm(self._t(batch["o"]))                    # (B, T+1, o)
        g = self.g_norm(self._t(batch["g"]))                    # (B, T, g)
        a = self._t(batch["a"])                                 # (B, T, a)
        r = self._t(batch["r"])                                 # (B, T)
        mu_raw = self._t(batch["mu"])
        mu = self.mu_norm(mu_raw)                               # (B, mu)
        if not c["omniscient_critic"]:
            mu = mu[:, :0]
        a_prev = torch.cat([torch.zeros_like(a[:, :1]), a], 1)  # (B, T+1, a): a_{t-1}, zero at t=0
        x_full = torch.cat([s, a_prev], -1)                     # recurrent input over T+1 steps

        # ---- critic: y_t = r_t + gamma * Q'(s_{t+1}, pi'(s_{t+1}), g_t, mu), memories from the real history
        with torch.no_grad():
            rec_ta, _ = self.actor_t.rec(x_full)
            a_next = self.actor_t.act(rec_ta[:, 1:], s[:, 1:], g)
            if c["target_noise"]:
                noise = (torch.randn_like(a_next) * c["target_noise"]).clamp(-c["target_noise_clip"], c["target_noise_clip"])
                a_next = (a_next + noise).clamp(-1, 1)
            q_next = torch.stack([qt.q(qt.rec(x_full)[0][:, 1:], s[:, 1:], g, a_next, mu)
                                  for qt in self.critics_t]).min(0).values
            y = r + c["gamma"] * q_next                         # no terminal states: episodes are truncated
            if c["clip_target"]:
                y = y.clamp(-1.0 / (1.0 - c["gamma"]), 0.0)

        x = x_full[:, :T]
        recs = [q.rec(x)[0] for q in self.critics]
        qs = [q.q(rec, s[:, :T], g, a, mu) for q, rec in zip(self.critics, recs)]
        critic_loss = sum(F.mse_loss(qv, y) for qv in qs)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self._clip_grads(self.critics.parameters())
        self.critic_opt.step()
        self.n_updates += 1
        info = dict(critic_loss=critic_loss.item() / len(qs), q_mean=qs[0].mean().item())

        # ---- actor: maximize Q(s_t, pi(s_t, z_t, g), y_t, g, mu)
        if self.n_updates % int(c["policy_delay"]) == 0:
            rec_a, _ = self.actor.rec(x)
            pi = self.actor.act(rec_a, s[:, :T], g)
            q_pi = self.critics[0].q(recs[0].detach(), s[:, :T], g, pi, mu)
            actor_loss = -q_pi.mean() + c["action_l2"] * (pi ** 2).mean()
            loss = actor_loss
            if self.aux_coef > 0:  # system identification: z_t must encode the dynamics mu
                target = self.mu_norm.standardize(mu_raw).unsqueeze(1).expand(-1, T, -1)
                aux_loss = F.mse_loss(self.actor.aux(rec_a), target)
                loss = actor_loss + self.aux_coef * aux_loss
                info["aux_mu_loss"] = aux_loss.item()
            self.actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            self._clip_grads(self.actor.parameters())
            self.actor_opt.step()
            with torch.no_grad():
                for net, tgt in ((self.actor, self.actor_t), (self.critics, self.critics_t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1 - c["tau"]).add_(c["tau"] * p)
            info["actor_loss"] = actor_loss.item()
        return info

    # ------------------------------------------------------------ save/load
    def save(self, path: str | Path) -> None:
        torch.save(dict(dims=self.dims, cfg=self.cfg, n_updates=self.n_updates,
                        actor=self.actor.state_dict(), critics=self.critics.state_dict(),
                        actor_t=self.actor_t.state_dict(), critics_t=self.critics_t.state_dict(),
                        actor_opt=self.actor_opt.state_dict(), critic_opt=self.critic_opt.state_dict(),
                        o_norm=self.o_norm.state_dict(), g_norm=self.g_norm.state_dict(),
                        mu_norm=self.mu_norm.state_dict()), path)

    @classmethod
    def load(cls, path: str | Path, device: str = "auto", cfg_override: dict | None = None) -> "RDPG":
        d = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(**d["dims"], cfg={**d["cfg"], **(cfg_override or {})}, device=device)
        for k in ("actor", "critics", "actor_t", "critics_t", "actor_opt", "critic_opt"):
            getattr(agent, k).load_state_dict(d[k])
        for k in ("o_norm", "g_norm", "mu_norm"):
            getattr(agent, k).load_state_dict(d[k])
        agent.n_updates = d["n_updates"]
        return agent


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def collect_episodes(agent: RDPG, env, obs: dict, T: int, explore: bool = True):
    """Run one episode in each of the n vec-envs, in lockstep (all FetchPush episodes last exactly T steps).

    ``obs`` is the current (just reset) vec observation. Returns the episode arrays and the next obs.
    """
    n = env.num_envs
    mus = np.stack([mu_to_vector(m) for m in env.env_method("get_mu")])
    O = np.zeros((n, T + 1, obs["observation"].shape[-1]), np.float32)
    AG = np.zeros((n, T + 1, obs["achieved_goal"].shape[-1]), np.float32)
    A = np.zeros((n, T, agent.a_dim), np.float32)
    G = obs["desired_goal"].copy()
    O[:, 0], AG[:, 0] = obs["observation"], obs["achieved_goal"]
    hc, a_prev = None, np.zeros((n, agent.a_dim), np.float32)
    for t in range(T):
        a, hc = agent.step_batch(obs["observation"], obs["desired_goal"], a_prev, hc, explore=explore)
        obs, _, dones, infos = env.step(a)
        if t < T - 1:
            assert not dones.any(), "episodes must all last exactly max_episode_steps"
            O[:, t + 1], AG[:, t + 1] = obs["observation"], obs["achieved_goal"]
        else:
            assert dones.all(), "episodes must all last exactly max_episode_steps"
            for i, info in enumerate(infos):
                O[i, T] = info["terminal_observation"]["observation"]
                AG[i, T] = info["terminal_observation"]["achieved_goal"]
        A[:, t] = a_prev = a
    success = np.array([float(info.get("is_success", 0.0)) for info in infos])
    return (O, AG, G, A, mus, success), obs


def train_rdpg(cfg: dict, run_dir: Path, device: str = "auto", init_from: str | None = None) -> RDPG:
    from .domains import resolve_domain
    from .envs import make_env, make_vec_env, set_domain
    from .evaluation import DomainEvaluator

    seed = int(cfg.get("seed", 0))
    stages, ev = cfg["stages"], cfg["eval"]
    T = int(cfg["env"].get("max_episode_steps", 50))
    env = make_vec_env(cfg["env"], stages[0]["domain"], n_envs=int(cfg.get("n_envs", 1)), seed=seed,
                       subproc=bool(cfg.get("subproc", True)))
    probe = make_env(cfg["env"], None, seed=seed)
    thr = float(probe.unwrapped.distance_threshold)
    mu_dim = len(mu_to_vector(probe.get_wrapper_attr("get_mu")()))
    probe.close()
    o_dim = env.observation_space["observation"].shape[0]
    g_dim = env.observation_space["desired_goal"].shape[0]
    a_dim = env.action_space.shape[0]

    algo = {k: v for k, v in cfg["algo"].items() if k != "name"}
    unknown = set(algo) - set(DEFAULTS)
    if unknown:
        print(f"[rdpg] ignoring config keys not used by RDPG: {sorted(unknown)}")
    if init_from:
        agent = RDPG.load(init_from, device=device, cfg_override=algo)
        print(f"Loaded initial weights from {init_from}")
    else:
        agent = RDPG(o_dim, g_dim, a_dim, mu_dim, T, thr, algo, device=device, seed=seed)
    c = agent.cfg
    print(f"[rdpg] device={agent.device} recurrent={c['recurrent']} recurrent_critic={c['recurrent_critic']} omniscient={c['omniscient_critic']} "
          f"actor params={sum(p.numel() for p in agent.actor.parameters()):,}")
    buf = EpisodeBuffer(max(1, int(c["buffer_size"]) // T), T, o_dim, g_dim, a_dim, mu_dim, seed=seed)
    her_k = 1.0 - 1.0 / (1.0 + float(c["n_sampled_goal"]))

    evaluator = DomainEvaluator(cfg["env"], ev["domains"], int(ev["n_episodes"]), run_dir / "eval.csv",
                                seed=int(ev.get("seed", 12345)))
    eval_freq = int(as_number(ev["freq"]))
    loss_keys = ["critic_loss", "actor_loss", "q_mean"] + (["aux_mu_loss"] if agent.aux_coef > 0 else [])
    prog_f = open(run_dir / "progress.csv", "w", newline="")
    prog = csv.DictWriter(prog_f, fieldnames=["timesteps", "episodes", "updates", "fps", "rollout_success",
                                              *loss_keys, "stage", "rand_scale"])
    prog.writeheader()
    # Automatic Domain Randomization (s2r/adr.py): optional, the stage domain gives the bounds.
    adr_cfg = dict(cfg.get("adr") or {})
    use_adr = bool(adr_cfg.pop("enabled", False))
    adr_f = adr_w = None

    total, n_eps, t0 = 0, 0, time.time()
    for i, st in enumerate(stages):
        steps = int(as_number(st["timesteps"]))
        stage = f"{i}:{st['domain'] if isinstance(st['domain'], str) else 'custom'}"
        print(f"== stage {i}: domain={st['domain']}  timesteps={steps}")
        # Optional linear randomization curriculum: `ramp: [a0, a1]` scales the domain from a0 to a1 over
        # `ramp_steps` (default: the whole stage), see domains.scale_domain. 0 = nominal, 1 = full domain.
        full = resolve_domain(st["domain"]) if isinstance(st["domain"], str) else dict(st["domain"] or {})
        ramp = st.get("ramp")
        if ramp is not None and use_adr:
            raise ValueError("a stage cannot use both a randomization ramp and ADR (two curricula on the same ranges)")
        ramp_steps = int(as_number(st.get("ramp_steps", steps)))
        ramp_every = int(as_number(st.get("ramp_every", 10000)))
        stage_start = total

        def scale_at(t):
            if ramp is None:
                return 1.0
            a0, a1 = float(ramp[0]), float(ramp[1])
            return a0 + (a1 - a0) * min(1.0, (t - stage_start) / max(1, ramp_steps))

        scale = scale_at(total)
        set_domain(env, scale_domain(full, scale))
        next_ramp = total + ramp_every
        if ramp is not None:
            print(f"   randomization ramp {ramp[0]} -> {ramp[1]} over {ramp_steps} steps (update every {ramp_every})")
        obs = env.reset()  # so that the new domain applies from the first episode
        if use_adr:
            from .adr import ADR

            bounds = resolve_domain(st["domain"]) if isinstance(st["domain"], str) else dict(st["domain"])
            adr = ADR(bounds, seed=seed + 7919 * (i + 1), **adr_cfg)
            print(f"[adr] boundaries: {adr.boundaries}")
            if adr_w is None:
                adr_f = open(run_dir / "adr.csv", "w", newline="")
                adr_w = csv.DictWriter(adr_f, fieldnames=["timesteps", "episodes", "stage", "event", "width",
                                                          *adr.columns()], extrasaction="ignore")
                adr_w.writeheader()
            adr_w.writerow(dict(timesteps=total, episodes=n_eps, stage=stage, event="start", **adr.snapshot()))
        evaluator.evaluate(agent, total, stage)
        next_eval, stage_end = total + eval_freq, total + steps
        recent, logs = [], []
        while total < stage_end:
            if use_adr:
                # One domain per env (boundary or not). set_domain applies at the next reset, and the vec env
                # already auto-reset at the end of the previous episode, so reset again explicitly.
                assignment = adr.assign(env.num_envs)
                for j, (dom, _) in enumerate(assignment):
                    env.env_method("set_domain", dom, indices=[j])
                obs = env.reset()
            (o, ag, g, a, mus, succ), obs = collect_episodes(agent, env, obs, T, explore=True)
            buf.add(o, ag, g, a, mus)
            agent.update_normalizers(o, ag, g, mus)
            total += len(o) * T
            n_eps += len(o)
            recent = (recent + list(succ))[-100:]
            if use_adr:
                events = [e for (_, b), sc in zip(assignment, succ) if (e := adr.update(b, sc))]
                if events:
                    adr_w.writerow(dict(timesteps=total, episodes=n_eps, stage=stage, event="; ".join(events),
                                        **adr.snapshot()))
                    adr_f.flush()
            if total >= int(c["learning_starts"]):
                for _ in range(int(c["updates_per_collect"])):
                    logs.append(agent.update(buf.sample(int(c["batch_episodes"]), her_k, agent.reward_fn)))
            if n_eps % (10 * len(o)) == 0 and logs:
                row = dict(timesteps=total, episodes=n_eps, updates=agent.n_updates,
                           fps=round(total / (time.time() - t0)), rollout_success=round(np.mean(recent), 3),
                           stage=stage, rand_scale=round(scale, 4))
                for k in loss_keys:
                    vals = [d[k] for d in logs if k in d]
                    row[k] = round(float(np.mean(vals)), 4) if vals else ""
                prog.writerow(row)
                prog_f.flush()
                logs = []
            if ramp is not None and total >= next_ramp:  # takes effect at each env's next episode reset
                next_ramp = total + ramp_every
                scale = scale_at(total)
                set_domain(env, scale_domain(full, scale))
            if total >= next_eval:
                next_eval = total + eval_freq
                evaluator.evaluate(agent, total, stage)
                agent.save(run_dir / "model.pt")  # rolling checkpoint (no RNG use): a run killed by a time limit stays usable
        evaluator.evaluate(agent, total, stage)
        if len(stages) > 1:
            agent.save(run_dir / f"model_stage{i}.pt")
    agent.save(run_dir / "model.pt")
    print(f"Training done in {(time.time() - t0) / 60:.1f} min ({total / (time.time() - t0):.0f} steps/s)")
    evaluator.close()
    prog_f.close()
    if adr_f is not None:
        adr_w.writerow(dict(timesteps=total, episodes=n_eps, stage=stage, event="end", **adr.snapshot()))
        adr_f.close()
    env.close()
    return agent
