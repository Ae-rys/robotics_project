"""Checks for the optional extras of branch `optim` (ADR, aux mu loss, LayerNorm). No env, runs in seconds.

    python tests/test_optim.py        (or: pytest tests/test_optim.py)
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from s2r.adr import ADR  # noqa: E402
from s2r.domains import mu_to_vector, resolve_domain, sample_domain  # noqa: E402
from s2r.rdpg import RDPG, EpisodeBuffer  # noqa: E402

DIMS = dict(o_dim=26, g_dim=3, a_dim=4, mu_dim=25, T=10, distance_threshold=0.05)


# ------------------------------------------------------------------------------------------------- ADR
def _feed(adr: ADR, b, success: float, n: int):
    return [e for _ in range(n) if (e := adr.update(b, success))]


def test_adr_start_and_boundaries():
    adr = ADR(resolve_domain("peng_all"), buffer_size=10)
    dom = adr.domain()
    # starts at the nominal point
    assert dom["puck_friction"] == 1.0 and dom["link_mass"] == 1.0 and dom["table_height"] == 0.0
    assert dom["obs_noise"] == 0.0 and dom["action_timestep_lambda"] == 1000.0  # lambda: easiest end
    assert dom["puck_damping"] == 0.01
    b = set(adr.boundaries)
    assert ("puck_friction", "low") in b and ("puck_friction", "high") in b
    assert ("puck_damping", "low") not in b and ("puck_damping", "high") in b      # nominal = lower bound
    assert ("table_height", "high") not in b and ("table_height", "low") in b      # nominal = upper bound
    assert ("action_timestep_lambda", "high") not in b and ("action_timestep_lambda", "low") in b
    assert [x for x in b if x[0] == "obs_noise"] == [("obs_noise", "high")]
    assert len(b) == 14 and adr.width() == 0.0
    # every assigned domain is a valid domain spec
    rng = np.random.default_rng(0)
    for d, _ in adr.assign(50):
        sample_domain(d, rng)


def test_adr_expand_shrink_and_bounds():
    adr = ADR(resolve_domain("peng_all"), buffer_size=10, t_low=0.3, t_high=0.7, step_frac=0.1)
    hi = ("puck_friction", "high")
    step = 0.1 * (math.log(5.0) - math.log(0.1))
    # 9 results: no decision yet; the 10th (mean 1.0) expands once
    assert _feed(adr, hi, 1.0, 9) == []
    assert len(_feed(adr, hi, 1.0, 1)) == 1
    assert math.isclose(adr.params["puck_friction"].hi, step)
    d = adr.domain()["puck_friction"]
    assert d["log"] and math.isclose(d["low"], 1.0) and math.isclose(d["high"], math.exp(step))
    # in-between performance: no change
    assert _feed(adr, hi, 0.5, 10) == []
    # keep succeeding: saturates at the bound log(5)
    _feed(adr, hi, 1.0, 1000)
    assert math.isclose(adr.params["puck_friction"].hi, math.log(5.0))
    assert math.isclose(adr.domain(hi)["puck_friction"], 5.0)
    # failing: shrinks back, never past the nominal value
    ev = _feed(adr, hi, 0.0, 10)
    assert len(ev) == 1 and "high-" in ev[0]
    assert math.isclose(adr.params["puck_friction"].hi, math.log(5.0) - step)
    _feed(adr, hi, 0.0, 1000)
    assert adr.params["puck_friction"].hi == 0.0 and adr.domain()["puck_friction"] == 1.0
    # low side, linear parameter (table height)
    th = ("table_height", "low")
    _feed(adr, th, 1.0, 20)
    assert math.isclose(adr.domain(th)["table_height"], -0.004)
    assert adr.domain()["table_height"]["log"] is False
    # lambda: low side moves from 1000 toward 125 in steps of 87.5
    lam = ("action_timestep_lambda", "low")
    _feed(adr, lam, 1.0, 10)
    assert math.isclose(adr.domain(lam)["action_timestep_lambda"], 1000 - 87.5)
    # obs_noise level: 0 -> 0.005 -> ... -> 0.05 (fixed value for all episodes)
    on = ("obs_noise", "high")
    _feed(adr, on, 1.0, 10)
    assert math.isclose(adr.domain()["obs_noise"], 0.005)
    _feed(adr, on, 1.0, 10000)
    assert math.isclose(adr.domain()["obs_noise"], 0.05) and math.isclose(adr.domain(on)["obs_noise"], 0.05)


def test_adr_simulated_policy():
    """Simulated agent whose success drops when puck friction > 2: ADR should settle near 2."""
    adr = ADR({"puck_friction": {"low": 0.1, "high": 5.0, "log": True}}, buffer_size=20, step_frac=0.05, seed=1)
    rng = np.random.default_rng(0)
    for _ in range(20000):
        (dom, b), = adr.assign(1)
        mu = sample_domain(dom, rng)
        p = 0.9 if mu["puck_friction"] <= 2.0 else 0.1
        adr.update(b, float(rng.random() < p))
    lo, hi = adr.params["puck_friction"].to_x(adr.params["puck_friction"].lo), adr.params["puck_friction"].to_x(adr.params["puck_friction"].hi)
    assert math.isclose(lo, 0.1), lo
    assert 1.6 < hi < 2.6, hi
    print(f"  simulated policy (fails above friction 2): ADR range [{lo:.2f}, {hi:.2f}]")


# ------------------------------------------------------------------------------------------------- agent
def _batch(agent: RDPG, B=4, seed=0):
    rng = np.random.default_rng(seed)
    T, d = agent.T, agent.dims
    buf = EpisodeBuffer(16, T, d["o_dim"], d["g_dim"], d["a_dim"], d["mu_dim"], seed=seed)
    o = rng.normal(size=(8, T + 1, d["o_dim"])).astype(np.float32)
    ag = rng.normal(scale=0.05, size=(8, T + 1, d["g_dim"])).astype(np.float32)
    g = rng.normal(scale=0.05, size=(8, d["g_dim"])).astype(np.float32)
    a = rng.uniform(-1, 1, size=(8, T, d["a_dim"])).astype(np.float32)
    mu = np.stack([mu_to_vector(sample_domain(resolve_domain("peng_all"), rng)) for _ in range(8)])
    buf.add(o, ag, g, a, mu)
    agent.update_normalizers(o, ag, g, mu)
    return buf.sample(B, 0.8, agent.reward_fn), o, g, a


def _step_vs_sequence(agent: RDPG, o, g, a):
    """Online step-by-step actions == sequence forward (what training uses)."""
    s = agent.o_norm(agent._t(o[:1, :agent.T]))
    gg = agent.g_norm(agent._t(np.repeat(g[:1, None], agent.T, 1)))
    a_prev = torch.cat([torch.zeros_like(agent._t(a[:1, :1])), agent._t(a[:1, :-1])], 1)
    with torch.no_grad():
        seq, _ = agent.actor(s, a_prev, gg)
    agent.reset_state()
    hc, ap = None, np.zeros((1, agent.a_dim), np.float32)
    for t in range(agent.T):
        act, hc = agent.step_batch(o[:1, t], g[:1], ap, hc)
        assert np.allclose(act, seq[0, t].numpy(), atol=1e-5)
        ap = a[:1, t]


def _roundtrip(cfg: dict):
    agent = RDPG(**DIMS, cfg=cfg, device="cpu", seed=0)
    batch, o, g, a = _batch(agent)
    infos = [agent.update(batch) for _ in range(4)]
    _step_vs_sequence(agent, o, g, a)
    with tempfile.TemporaryDirectory() as tmp:
        agent.save(Path(tmp) / "model.pt")
        loaded = RDPG.load(Path(tmp) / "model.pt", device="cpu")
    for p, q in zip(agent.actor.parameters(), loaded.actor.parameters()):
        assert torch.equal(p, q)
    obs = dict(observation=o[0, 0], desired_goal=g[0])
    agent.reset_state(); loaded.reset_state()
    assert np.allclose(agent.predict(obs)[0], loaded.predict(obs)[0])
    return agent, infos


def test_default_agent_unchanged_structure():
    agent, infos = _roundtrip({})
    keys = set(agent.actor.state_dict())
    assert not any(k.startswith("aux") for k in keys)
    assert "head.2.weight" in keys and "ff.0.weight" in keys and len(agent.actor.ff) == 2  # original layout
    assert "aux_mu_loss" not in infos[1]


def test_old_model_loads():
    """A model.pt saved without the new keys in cfg (main branch) loads with the extras off."""
    agent = RDPG(**DIMS, cfg={}, device="cpu", seed=0)
    with tempfile.TemporaryDirectory() as tmp:
        agent.save(Path(tmp) / "model.pt")
        d = torch.load(Path(tmp) / "model.pt", weights_only=False)
        for k in ("aux_mu_coef", "aux_mu_hidden", "layer_norm", "actor_layer_norm"):
            d["cfg"].pop(k)
        torch.save(d, Path(tmp) / "model.pt")
        loaded = RDPG.load(Path(tmp) / "model.pt", device="cpu")
    assert loaded.aux_coef == 0 and not loaded.cfg["layer_norm"]


def test_aux_mu():
    agent, infos = _roundtrip({"aux_mu_coef": 0.1, "aux_mu_hidden": [32]})
    assert "aux_mu_loss" in infos[1] and np.isfinite(infos[1]["aux_mu_loss"])  # policy_delay=2: odd updates
    try:
        RDPG(**DIMS, cfg={"aux_mu_coef": 0.1, "recurrent": False}, device="cpu")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_layer_norm():
    agent, _ = _roundtrip({"layer_norm": True, "actor_layer_norm": True})
    assert isinstance(agent.critics[0].ff[1], torch.nn.LayerNorm)
    assert isinstance(agent.actor.head[1], torch.nn.LayerNorm)
    agent, _ = _roundtrip({"layer_norm": True})
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in agent.actor.modules())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
