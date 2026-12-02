"""Gymnasium wrappers implementing dynamics randomization for the MuJoCo Fetch tasks
(FetchPush / FetchSlide / FetchReach; FetchPickAndPlace should work too, untested).

``SimToRealWrapper``  - samples ``mu`` from a domain at every reset and writes it into
                        the MuJoCo model; also handles per-step random action timestep,
                        observation noise and action delay.
``HistoryWrapper``    - appends the last k (observation, action) pairs to the observation
                        (Peng et al.'s "FF + Hist" baseline).
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import mujoco
import numpy as np

from .domains import ARM_JOINTS, ARM_LINKS, PARAMS, sample_domain


class SimToRealWrapper(gym.Wrapper):
    """Dynamics randomization (Peng et al. 2018, Table I) on top of a gymnasium-robotics Fetch task.

    ``puck_friction`` multiplies the task's nominal sliding friction of the object geom (1.0 in Push,
    0.1 in Slide). MuJoCo combines two geoms' frictions with ``max``, so with the object alone a value
    below the table's friction has no effect on the object-table contact. ``friction_on_table=True``
    applies the same multiplier to the table geom(s), so that the contact friction really is
    ``nominal * puck_friction`` (default for FetchSlide; off for FetchPush to keep its original
    results, see CLAUDE.md "Tasks"). Object parameters are ignored when the task has no object (Reach).

    Parameters that are constant during an episode (masses, damping, friction, table height,
    controller gain, action delay, lambda) are drawn at ``reset``. The action timestep
    ``dt = dt0 + Exp(lambda)`` is redrawn at every ``step``, as is the observation noise.
    """

    def __init__(self, env: gym.Env, domain: dict | None = None, seed: int | None = None,
                 friction_on_table: bool = False):
        super().__init__(env)
        u = env.unwrapped
        if not hasattr(u, "model") or not hasattr(u, "_mujoco_step"):
            raise TypeError("SimToRealWrapper needs a gymnasium-robotics MuJoCo Fetch env (e.g. FetchPush-v4)")
        self.friction_on_table = bool(friction_on_table)
        self._u, self._m, self._d = u, u.model, u.data
        m = self._m
        name2id = lambda obj, n: mujoco.mj_name2id(m, obj, n)  # noqa: E731

        self._link_ids = np.array([name2id(mujoco.mjtObj.mjOBJ_BODY, n) for n in ARM_LINKS])
        self._joint_dofs = np.array([m.jnt_dofadr[name2id(mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS])
        self._obj_body = name2id(mujoco.mjtObj.mjOBJ_BODY, "object0")
        self._obj_geom = name2id(mujoco.mjtObj.mjOBJ_GEOM, "object0")
        obj_jnt = name2id(mujoco.mjtObj.mjOBJ_JOINT, "object0:joint")
        # FetchReach has no object: puck parameters are then ignored.
        self._has_obj = self._obj_body >= 0
        if self._has_obj:
            self._obj_dofs = np.arange(m.jnt_dofadr[obj_jnt], m.jnt_dofadr[obj_jnt] + 6)
            self._obj_qpos_z = m.jnt_qposadr[obj_jnt] + 2
        self._table_body = name2id(mujoco.mjtObj.mjOBJ_BODY, "table0")
        # Push names no table geom, Slide calls it "table0": select the table geoms by body.
        self._table_geoms = np.flatnonzero(m.geom_bodyid == self._table_body)
        self._finger_geoms = np.array([i for i in range(m.ngeom)
                                       if "finger" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "")], int)
        assert m.neq == 1, "expected exactly one equality constraint (the mocap weld)"
        assert min(self._link_ids.min(), self._table_body) >= 0 and len(self._table_geoms) > 0
        assert not self._has_obj or min(self._obj_geom, obj_jnt) >= 0

        # Nominal copies, restored before every new sample.
        self._nom = dict(
            body_mass=m.body_mass.copy(),
            body_inertia=m.body_inertia.copy(),
            dof_damping=m.dof_damping.copy(),
            geom_friction=m.geom_friction.copy(),
            body_pos=m.body_pos.copy(),
            eq_solref=m.eq_solref.copy(),
            geom_solref=m.geom_solref.copy(),
            geom_solimp=m.geom_solimp.copy(),
            opt_cone=int(m.opt.cone),
            body_ipos=m.body_ipos.copy(),
            body_sameframe=m.body_sameframe.copy(),
            body_simple=m.body_simple.copy(),
        )
        self._nominal_nsub = int(u.n_substeps)
        self._sim_dt = float(m.opt.timestep)
        self._nsub = self._nominal_nsub

        # Route the physics step through us so the number of substeps can vary per step
        # while u.n_substeps (used to scale observed velocities) stays nominal.
        u._mujoco_step = self._physics_step

        self.domain: dict = dict(domain or {})
        self.rng = np.random.default_rng(seed)
        self.mu = sample_domain({}, self.rng)
        self._action_queue: deque = deque()

        # Running mean/var (Welford) of the observation features, for relative obs noise.
        n = env.observation_space["observation"].shape[0]
        self._obs_count, self._obs_mean, self._obs_m2 = 0, np.zeros(n), np.zeros(n)

    # ------------------------------------------------------------------ API
    def set_domain(self, domain: dict) -> None:
        """Change the randomization domain; takes effect at the next reset (curriculum)."""
        self.domain = dict(domain or {})

    def get_mu(self) -> dict:
        return self.mu

    def get_last_nsub(self) -> int:
        return self._nsub

    # ------------------------------------------------------------ internals
    def _apply_mu(self) -> None:
        m, nom, mu = self._m, self._nom, self.mu
        m.body_mass[:] = nom["body_mass"]
        m.body_inertia[:] = nom["body_inertia"]
        m.dof_damping[:] = nom["dof_damping"]
        m.geom_friction[:] = nom["geom_friction"]
        m.body_pos[:] = nom["body_pos"]
        m.eq_solref[:] = nom["eq_solref"]
        m.geom_solref[:] = nom["geom_solref"]
        m.geom_solimp[:] = nom["geom_solimp"]
        m.opt.cone = nom["opt_cone"]
        m.body_ipos[:] = nom["body_ipos"]
        m.body_sameframe[:] = nom["body_sameframe"]
        m.body_simple[:] = nom["body_simple"]

        lm = np.asarray(mu["link_mass"])
        m.body_mass[self._link_ids] *= lm
        m.body_inertia[self._link_ids] *= lm[:, None]
        m.dof_damping[self._joint_dofs] *= np.asarray(mu["joint_damping"])
        if self._has_obj:
            m.body_mass[self._obj_body] *= mu["puck_mass"]
            m.body_inertia[self._obj_body] *= mu["puck_mass"]
            m.geom_friction[self._obj_geom, 0] *= mu["puck_friction"]  # = absolute in Push (nominal 1)
            if self.friction_on_table:
                m.geom_friction[self._table_geoms, 0] *= mu["puck_friction"]
            m.dof_damping[self._obj_dofs] = mu["puck_damping"]
            if mu["puck_com_height"] != 0.0:
                m.body_ipos[self._obj_body, 2] += mu["puck_com_height"]
                # MuJoCo skips body_ipos for bodies flagged as "same frame"/"simple": clear the flags.
                m.body_sameframe[self._obj_body] = 0
                m.body_simple[self._obj_body] = 0
        # Contact model (branch drake-gap). Every branch is skipped at the nominal value, so the model is untouched.
        h = float(mu["contact_hardness"])
        if h != 0.0:
            cg = np.r_[[self._obj_geom] if self._has_obj else [], self._table_geoms].astype(int)
            tc0 = nom["geom_solref"][cg, 0]
            m.geom_solref[cg, 0] = np.maximum(tc0 * (2 * self._sim_dt / tc0) ** h, 2 * self._sim_dt)
            m.geom_solimp[cg, 0] = nom["geom_solimp"][cg, 0] + h * (0.99 - nom["geom_solimp"][cg, 0])
            m.geom_solimp[cg, 1] = nom["geom_solimp"][cg, 1] + h * (0.999 - nom["geom_solimp"][cg, 1])
        if int(mu["friction_cone"]) == 1:
            m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        if float(mu["finger_friction"]) != 1.0:
            m.geom_friction[self._finger_geoms, 0] *= float(mu["finger_friction"])
        m.body_pos[self._table_body, 2] += mu["table_height"]
        # Weld stiffness ~ 1/timeconst^2  =>  gain g scales timeconst by 1/sqrt(g).
        # MuJoCo needs timeconst >= 2*timestep for stability.
        tc = nom["eq_solref"][0, 0] / np.sqrt(mu["controller_gain"])
        m.eq_solref[0, 0] = max(tc, 2 * self._sim_dt)
        mujoco.mj_setConst(m, self._d)

    def _physics_step(self, action) -> None:
        lam = self.mu["action_timestep_lambda"]
        if lam is None:
            self._nsub = self._nominal_nsub
        else:
            dt = self._nominal_nsub * self._sim_dt + self.rng.exponential(1.0 / lam)
            x = dt / self._sim_dt  # stochastic rounding keeps E[nsub * sim_dt] = E[dt]
            self._nsub = int(np.floor(x) + (self.rng.random() < x - np.floor(x)))
        mujoco.mj_step(self._m, self._d, nstep=self._nsub)

    def _shift_table(self, obs: dict) -> dict:
        dh = self.mu["table_height"]
        if dh == 0.0 or not self._has_obj:
            return obs
        self._d.qpos[self._obj_qpos_z] += dh
        self._u.goal[2] += dh
        mujoco.mj_forward(self._m, self._d)
        return self._u._get_obs()

    def _update_obs_stats(self, x: np.ndarray) -> None:
        self._obs_count += 1
        delta = x - self._obs_mean
        self._obs_mean += delta / self._obs_count
        self._obs_m2 += delta * (x - self._obs_mean)

    def _noisy(self, obs: dict) -> dict:
        self._update_obs_stats(obs["observation"])
        sigma = self.mu["obs_noise"]
        if sigma > 0 and self._obs_count > 1:
            std = np.sqrt(self._obs_m2 / (self._obs_count - 1))
            obs = dict(obs)
            obs["observation"] = obs["observation"] + self.rng.normal(0.0, 1.0, std.shape) * sigma * std
            obs["observation"] = obs["observation"].astype(np.float64)
        # Goals stay clean: the reward (and HER relabelling) is privileged sim information.
        return obs

    # ------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.mu = sample_domain(self.domain, self.rng)
        self._apply_mu()
        obs, info = self.env.reset(seed=seed, options=options)
        obs = self._shift_table(obs)
        zero = np.zeros(self.action_space.shape, dtype=self.action_space.dtype)
        self._action_queue = deque([zero] * int(self.mu["action_delay"]))
        return self._noisy(obs), info

    def step(self, action):
        if self.mu["action_delay"] > 0:
            self._action_queue.append(np.asarray(action))
            action = self._action_queue.popleft()
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._noisy(obs), reward, terminated, truncated, info


class HistoryWrapper(gym.Wrapper):
    """Append the k previous (observation, action) pairs to ``obs['observation']``."""

    def __init__(self, env: gym.Env, k: int = 8):
        super().__init__(env)
        self.k = k
        o_space = env.observation_space["observation"]
        self._od, self._ad = o_space.shape[0], env.action_space.shape[0]
        n = self._od + k * (self._od + self._ad)
        spaces = dict(env.observation_space.spaces)
        spaces["observation"] = gym.spaces.Box(-np.inf, np.inf, (n,), dtype=np.float64)
        self.observation_space = gym.spaces.Dict(spaces)
        self._hist: deque = deque(maxlen=k)

    def _augment(self, obs: dict) -> dict:
        obs = dict(obs)
        past = [np.concatenate(p) for p in self._hist]
        pad = [np.zeros(self._od + self._ad)] * (self.k - len(past))
        obs["observation"] = np.concatenate([obs["observation"], *reversed(past), *pad])
        return obs

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._hist.clear()
        self._last_obs = obs["observation"]
        return self._augment(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self._hist.append((self._last_obs, np.asarray(action, dtype=np.float64)))
        self._last_obs = obs["observation"]
        return self._augment(obs), r, term, trunc, info
