"""FetchPush scene in Drake: a second physics engine used as the pseudo-"real world".

Prototype stage (step 1): build the same scene as gymnasium-robotics FetchPush-v4 from its own MJCF files,
with the 7 arm joints actuated by joint-level PD controllers and a Cartesian (differential IK) layer on
top. The policy-facing interface mirrors FetchPush: every 0.04 s, target = current grip position + 0.05 * a[:3],
gripper pointing down, gripper blocked.

Differences from the MuJoCo env, on purpose:
  - no mocap weld: the hand is driven through joint PD + IK, as on a real arm;
  - base, torso, head and fingers are welded at the pose MuJoCo has after reset (MuJoCo only freezes them
    through huge damping);
  - Drake's contact model (SAP solver, point or hydroelastic contact) replaces MuJoCo's soft contacts.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from gymnasium_robotics.utils import rotations

ASSETS = Path(gymnasium_robotics.__file__).parent / "envs" / "assets"
ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "upperarm_roll_joint", "elbow_flex_joint",
              "forearm_roll_joint", "wrist_flex_joint", "wrist_roll_joint"]
# MuJoCo FetchPush state right after reset (read from the env): base slides, torso lift, arm joints.
MJ_BASE_POS = (0.405 + 0.2869, 0.48 + 0.2641, 0.0)
MJ_TORSO_LIFT = 0.0013
MJ_ARM_Q0 = np.array([0.0124, -0.5894, -0.0054, 1.4531, 0.0021, 0.6991, 0.0076])
MJ_ARMATURE = {"robot0:forearm_roll_joint": 2.7538}  # others: default class value 1.0
GRIP_SITE = np.array([0.02, 0.0, 0.0])  # robot0:grip site, in the gripper_link frame
# Fingers extend 0.0385 m below gripper_link, which sits 0.02 m above the grip site; table top at z = 0.4.
# In MuJoCo's reset pose the fingers penetrate the table by ~5 mm and the soft weld lets the gripper rise to
# ~0.42. With Drake's stiff contact this would jam the hand, so the target height is floored (a table-safety
# limit, as on a real arm controller).
TABLE_TOP = 0.4
GRIP_Z_MIN = TABLE_TOP + 0.0385 - 0.02 + 0.002  # = 0.4205: 2 mm clearance, the height MuJoCo hovers at (0.420-0.421)
CONTROL_DT = 0.04  # 20 substeps x 0.002 s, as FetchPush
MAX_DELTA = 0.05   # FetchPush: pos_ctrl *= 0.05


CACHE = Path(__file__).resolve().parent.parent / ".cache" / "drake_fetch"


def _read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Binary or ASCII STL -> (vertices, triangles) with duplicate vertices merged."""
    raw = path.read_bytes()
    n = int.from_bytes(raw[80:84], "little") if len(raw) >= 84 else 0
    if len(raw) == 84 + 50 * n:  # binary
        rec = np.frombuffer(raw[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
        tri = rec["v"].reshape(-1, 3).astype(np.float64)
    else:  # ASCII
        tri = np.array([list(map(float, ln.split()[1:4])) for ln in raw.decode(errors="ignore").splitlines()
                        if ln.strip().startswith("vertex")])
    verts, inv = np.unique(np.round(tri, 7), axis=0, return_inverse=True)
    return verts, inv.reshape(-1, 3)


def stl_to_obj(stl: Path, obj: Path) -> Path:
    if not obj.exists() or obj.stat().st_mtime < stl.stat().st_mtime:
        v, f = _read_stl(stl)
        obj.parent.mkdir(parents=True, exist_ok=True)
        with open(obj, "w") as fh:
            fh.write("".join(f"v {a:.7g} {b:.7g} {c:.7g}\n" for a, b, c in v))
            fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f))
    return obj


def flat_mjcf(out_path: str | Path | None = None) -> Path:
    """Write a single-file MJCF of FetchPush that Drake's parser accepts (includes inlined, mocap/weld removed,
    non-arm joints frozen at the MuJoCo reset pose)."""
    push = ET.parse(ASSETS / "fetch" / "push.xml").getroot()
    push.set("model", "fetch_push")
    compiler = push.find("compiler")
    compiler.attrib.pop("meshdir", None)
    compiler.attrib.pop("texturedir", None)

    world = push.find("worldbody")
    for inc in list(world.findall("include")):  # robot.xml -> bodies inside worldbody
        idx = list(world).index(inc)
        world.remove(inc)
        for k, child in enumerate(ET.parse(ASSETS / "fetch" / inc.get("file")).getroot()):
            world.insert(idx + k, child)
    for inc in list(push.findall("include")):    # shared.xml -> top-level sections
        push.remove(inc)
        for child in ET.parse(ASSETS / "fetch" / inc.get("file")).getroot():
            push.insert(1, child)

    for tag in ("equality", "actuator"):
        for el in push.findall(tag):
            push.remove(el)
    for asset in push.findall("asset"):  # textures / skybox: rendering only
        for t in asset.findall("texture"):
            asset.remove(t)
        for mat in asset.findall("material"):
            mat.attrib.pop("texture", None)
        for mesh in asset.findall("mesh"):  # Drake's MJCF parser only reads .obj
            stl = ASSETS / "stls" / "fetch" / mesh.get("file")
            mesh.set("file", str(stl_to_obj(stl, CACHE / "meshes" / (stl.stem + ".obj"))))
    for el in push.iter():
        el.attrib.pop("material", None)  # keep rgba only

    def strip_sites(el):
        for c in list(el):
            if c.tag == "site":
                el.remove(c)
            else:
                strip_sites(c)
    strip_sites(world)

    for body in list(world.findall("body")):
        if body.get("mocap") == "true":
            world.remove(body)
        if body.get("name") == "floor0":
            world.remove(body)

    # Massless camera frames (Drake rejects zero-mass bodies); they are reference frames only.
    for parent in world.iter("body"):
        for child in list(parent.findall("body")):
            if child.get("name", "").startswith("robot0:head_camera"):
                parent.remove(child)

    # Freeze non-arm joints.
    for body in world.iter("body"):
        for j in list(body.findall("joint")):
            name = j.get("name", "")
            if name.startswith("robot0:slide"):
                body.remove(j)
            elif name == "robot0:torso_lift_joint":
                x, y, z = map(float, body.get("pos").split())
                body.set("pos", f"{x} {y} {z + MJ_TORSO_LIFT}")
                body.remove(j)
            elif name in ("robot0:head_pan_joint", "robot0:head_tilt_joint",
                          "robot0:r_gripper_finger_joint", "robot0:l_gripper_finger_joint"):
                body.remove(j)  # head tilt: qpos == ref, i.e. the XML pose; fingers ~0
        if body.get("name") == "robot0:base_link":
            body.set("pos", " ".join(map(str, MJ_BASE_POS)))

    out_path = Path(out_path) if out_path else CACHE / "fetch_push_flat.xml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a private temp file, then rename (atomic): parallel evaluation workers rebuild this file at the
    # same time, and a plain write let one worker parse it while another had just truncated it (empty document).
    tmp = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    ET.ElementTree(push).write(tmp)
    os.replace(tmp, out_path)
    return out_path


class DrakeFetchSim:
    """Fetch arm + table + box in Drake, driven like FetchPush (Cartesian deltas every 0.04 s).

    Low level: each arm joint has an actuator with an implicit PD controller (tracked by the SAP solver)
    plus a gravity-compensation feedforward. High level: damped least-squares IK turns the Cartesian target
    (grip position + 0.05 * a, gripper pointing down) into joint targets, with a null-space pull toward the
    reset posture for the redundant 7th DOF.
    """

    DEFAULT_KP, DEFAULT_KD = 1e4, 300.0  # tuned so that free-space tracking matches the MuJoCo weld

    def __init__(self, time_step: float = 0.002, kp: float = DEFAULT_KP, kd: float = DEFAULT_KD,
                 contact_model: str = "hydroelastic_with_fallback", ik_iters: int = 3, ik_damping: float = 1e-3,
                 posture_gain: float = 0.1, armature: bool = True, hydro_modulus: float = 1e7):
        import logging

        from pydrake.all import (AddMultibodyPlant, DiagramBuilder, MultibodyPlantConfig, Parser,
                                 PdControllerGains, Simulator)

        logging.getLogger("drake").setLevel(logging.ERROR)  # MJCF parser: many "unsupported attribute" notes
        self.kp, self.kd = kp, kd
        b = DiagramBuilder()
        cfg = MultibodyPlantConfig(time_step=time_step, discrete_contact_approximation="sap",
                                   contact_model=contact_model)
        self.plant, self.scene_graph = AddMultibodyPlant(cfg, b)
        plant = self.plant
        (self.model,) = Parser(plant).AddModels(str(flat_mjcf()))
        if contact_model != "point":
            self._add_hydroelastic(hydro_modulus)
        self.joints = [plant.GetJointByName("robot0:" + n) for n in ARM_JOINTS]
        for j in self.joints:
            act = plant.AddJointActuator(j.name() + "_act", j)
            act.set_controller_gains(PdControllerGains(p=kp, d=kd))
            if armature:  # MuJoCo joint armature = reflected motor inertia (Drake's MJCF parser drops it)
                act.set_default_rotor_inertia(MJ_ARMATURE.get(j.name(), 1.0))
                act.set_default_gear_ratio(1.0)
        plant.Finalize()
        self.diagram = b.Build()
        self.sim = Simulator(self.diagram)
        self.ctx = self.sim.get_mutable_context()
        self.pctx = plant.GetMyMutableContextFromRoot(self.ctx)
        self.ik_ctx = plant.CreateDefaultContext()  # scratch context for kinematics
        self.q_idx = np.array([j.position_start() for j in self.joints])
        self.v_idx = np.array([j.velocity_start() for j in self.joints])
        self.grip_frame = plant.GetBodyByName("robot0:gripper_link").body_frame()
        self.box = plant.GetBodyByName("object0")
        self.ik_iters, self.ik_damping, self.posture_gain = ik_iters, ik_damping, posture_gain
        self.R_down = None
        self.n_act = len(self.joints)
        self.table_dz = 0.0

    def _add_hydroelastic(self, modulus: float) -> None:
        """Compliant box, rigid table and fingers (pressure-field contact: a flat face resting on the table gets a
        contact patch, not the single point that makes box-on-box point contact rock). Other pairs fall back
        to point contact (contact_model='hydroelastic_with_fallback')."""
        from pydrake.all import (AddCompliantHydroelasticProperties, AddRigidHydroelasticProperties,
                                 ProximityProperties, RoleAssign)

        p, sg = self.plant, self.scene_graph
        insp = sg.model_inspector()
        bodies = {"object0": "compliant", "table0": "rigid",
                  "robot0:r_gripper_finger_link": "rigid", "robot0:l_gripper_finger_link": "rigid"}
        for name, kind in bodies.items():
            for gid in p.GetCollisionGeometriesForBody(p.GetBodyByName(name)):
                props = ProximityProperties(insp.GetProximityProperties(gid))
                if kind == "compliant":
                    AddCompliantHydroelasticProperties(resolution_hint=0.01, hydroelastic_modulus=modulus,
                                                       properties=props)
                else:
                    AddRigidHydroelasticProperties(resolution_hint=0.01, properties=props)
                sg.AssignRole(p.get_source_id(), gid, props, RoleAssign.kReplace)

    # ---------------------------------------------------------------- kinematics
    def _grip_pose(self, ctx, q_arm=None):
        if q_arm is not None:
            q = self.plant.GetPositions(ctx).copy()
            q[self.q_idx] = q_arm
            self.plant.SetPositions(ctx, q)
        X = self.plant.CalcRelativeTransform(ctx, self.plant.world_frame(), self.grip_frame)
        return X.rotation(), X.translation() + X.rotation().matrix() @ GRIP_SITE

    def grip_pos(self) -> np.ndarray:
        return self._grip_pose(self.pctx)[1]

    def box_pose(self):
        X = self.plant.EvalBodyPoseInWorld(self.pctx, self.box)
        return X.translation(), X.rotation()

    def _ik(self, p_target: np.ndarray, q_start: np.ndarray) -> np.ndarray:
        from pydrake.all import JacobianWrtVariable

        ctx, q = self.ik_ctx, q_start.copy()
        self.plant.SetPositions(ctx, self.plant.GetPositions(self.pctx))
        for _ in range(self.ik_iters):
            R, p = self._grip_pose(ctx, q)
            e_rot = (R.inverse().multiply(self.R_down)).ToAngleAxis()
            e = np.concatenate([R.matrix() @ (e_rot.axis() * e_rot.angle()), p_target - p])
            J = self.plant.CalcJacobianSpatialVelocity(ctx, JacobianWrtVariable.kV, self.grip_frame, GRIP_SITE,
                                                       self.plant.world_frame(), self.plant.world_frame())
            J = J[:, self.v_idx]
            JJt = J @ J.T + self.ik_damping * np.eye(6)
            J_pinv = J.T @ np.linalg.solve(JJt, np.eye(6))
            dq = J_pinv @ e + (np.eye(self.n_act) - J_pinv @ J) @ (self.posture_gain * (MJ_ARM_Q0 - q))
            q = q + dq
        return q

    # ---------------------------------------------------------------- control
    def _set_commands(self, q_des: np.ndarray) -> None:
        plant = self.plant
        plant.get_desired_state_input_port(self.model).FixValue(
            self.pctx, np.concatenate([q_des, np.zeros(self.n_act)]))
        tau_g = plant.CalcGravityGeneralizedForces(self.pctx)
        plant.get_actuation_input_port(self.model).FixValue(self.pctx, -tau_g[self.v_idx])

    def reset(self, box_xy=None, q_arm=MJ_ARM_Q0, settle: float = 0.2) -> None:
        from pydrake.all import RigidTransform

        self.ctx.SetTime(0.0)
        plant = self.plant
        q = plant.GetPositions(self.pctx).copy()
        q[self.q_idx] = q_arm
        plant.SetPositions(self.pctx, q)
        plant.SetVelocities(self.pctx, np.zeros(plant.num_velocities()))
        if box_xy is not None:
            plant.SetFreeBodyPose(self.pctx, self.box, RigidTransform([box_xy[0], box_xy[1], 0.425]))
        self.R_down, p0 = self._grip_pose(self.pctx)
        p0[2] = max(p0[2], GRIP_Z_MIN + self.table_dz)  # start with the fingers just above the table
        q_arm = self._ik(p0, np.asarray(q_arm, dtype=float))
        q = plant.GetPositions(self.pctx).copy()
        q[self.q_idx] = q_arm
        plant.SetPositions(self.pctx, q)
        self.q_des = q_arm.copy()
        self._set_commands(self.q_des)
        self.sim.Initialize()  # required after resetting the time
        if settle > 0:
            self.sim.AdvanceTo(settle)

    def step(self, action: np.ndarray, dt: float = CONTROL_DT) -> None:
        """One FetchPush control step: target = grip + 0.05 * a[:3], held for dt (0.04 s nominal)."""
        a = np.clip(np.asarray(action, dtype=float)[:3], -1.0, 1.0)
        q_now = self.plant.GetPositions(self.pctx)[self.q_idx]
        p_target = self.grip_pos() + MAX_DELTA * a
        p_target[2] = max(p_target[2], GRIP_Z_MIN + self.table_dz)
        self.q_des = self._ik(p_target, q_now)
        self._set_commands(self.q_des)
        self.sim.AdvanceTo(self.ctx.get_time() + dt)

    # ---------------------------------------------------------------- dynamics parameters
    def _nominal(self) -> dict:
        if not hasattr(self, "_nom"):
            from s2r.domains import ARM_LINKS

            p, sg = self.plant, self.scene_graph
            insp = sg.model_inspector()
            links = [p.GetBodyByName(n) for n in ARM_LINKS]
            fric = {}
            for body in (self.box, p.GetBodyByName("table0")):
                for gid in p.GetCollisionGeometriesForBody(body):
                    fric[gid] = insp.GetProximityProperties(gid).GetProperty("material", "coulomb_friction")
            self._nom = dict(links=links, link_mass=np.array([b.default_mass() for b in links]),
                             box_mass=self.box.default_mass(),
                             damping=[j.default_damping_vector().copy() for j in self.joints], friction=fric)
        return self._nom

    def set_dynamics(self, mu: dict) -> None:
        """Apply a dynamics sample ``mu`` (s2r.domains.PARAMS) to this context, starting from nominal.

        Supported here: link_mass, joint_damping, puck_mass, puck_friction. controller_gain is a construction
        argument (PD gains are not context parameters): DrakeFetchPushEnv rebuilds the sim. The per-step
        parameters (action_timestep_lambda, obs_noise, action_delay) are handled by the env/wrapper.
        puck_friction sets the friction of both the box and the table, so that the box-table pair has exactly
        that coefficient (Drake combines mu = 2 m1 m2 / (m1 + m2), MuJoCo takes the max).
        """
        from pydrake.all import CoulombFriction, ProximityProperties, RoleAssign

        nom, p, ctx = self._nominal(), self.plant, self.pctx
        if mu.get("table_height", 0.0) != 0.0:
            raise NotImplementedError("table_height is not supported in the Drake env")
        if abs(mu.get("puck_damping", 0.01) - 0.01) > 1e-12:
            raise NotImplementedError("puck_damping: Drake has no free-joint damping")
        lm = np.broadcast_to(np.asarray(mu.get("link_mass", 1.0), dtype=float), (len(nom["links"]),))
        for body, m0, k in zip(nom["links"], nom["link_mass"], lm):
            body.SetMass(ctx, m0 * k)  # the unit inertia is kept, so the rotational inertia scales too
        self.box.SetMass(ctx, nom["box_mass"] * float(mu.get("puck_mass", 1.0)))
        jd = np.broadcast_to(np.asarray(mu.get("joint_damping", 1.0), dtype=float), (len(self.joints),))
        for j, d0, k in zip(self.joints, nom["damping"], jd):
            j.SetDampingVector(ctx, d0 * k)
        f = float(mu.get("puck_friction", 1.0))
        sg_ctx = self.scene_graph.GetMyMutableContextFromRoot(self.ctx)
        insp = self.scene_graph.model_inspector()
        for gid, c0 in nom["friction"].items():
            props = ProximityProperties(insp.GetProximityProperties(gid))
            props.UpdateProperty("material", "coulomb_friction",
                                 CoulombFriction(f * c0.static_friction(), f * c0.dynamic_friction()))
            self.scene_graph.AssignRole(sg_ctx, p.get_source_id(), gid, props, RoleAssign.kReplace)

    # ---------------------------------------------------------------- state for observations
    def grip_velocity(self) -> np.ndarray:
        V = self.plant.EvalBodySpatialVelocityInWorld(self.pctx, self.grip_frame.body())
        R = self.plant.EvalBodyPoseInWorld(self.pctx, self.grip_frame.body()).rotation().matrix()
        return V.translational() + np.cross(V.rotational(), R @ GRIP_SITE)

    def box_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        V = self.plant.EvalBodySpatialVelocityInWorld(self.pctx, self.box)
        return V.translational().copy(), V.rotational().copy()


# FetchPush-v4 constants (read from the MuJoCo env after reset; independent of the seed).
MJ_INITIAL_GRIPPER_XPOS = np.array([1.34554063, 0.74902434, 0.41361671])
MJ_HEIGHT_OFFSET = 0.4246997490299934  # box (object0 site) z at rest
OBJ_RANGE = TARGET_RANGE = 0.15
DISTANCE_THRESHOLD = 0.05


class DrakeFetchPushEnv(gym.Env):
    """Gymnasium GoalEnv with FetchPush-v4's interface, simulated by Drake (see DrakeFetchSim).

    Same observation (25-D, same order and scaling), same goal / initial-box sampling (same RNG calls, so a
    given seed gives the same box start and goal as in MuJoCo), same sparse reward and success test.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(self, render_mode: str | None = None, **sim_kwargs):
        assert render_mode in (None, "rgb_array")
        self.render_mode, self._mirror = render_mode, None
        self.sim_kwargs = sim_kwargs
        self.sim = DrakeFetchSim(**sim_kwargs)
        self.gain = 1.0
        box = lambda n: gym.spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float64)  # noqa: E731
        self.observation_space = gym.spaces.Dict(dict(desired_goal=box(3), achieved_goal=box(3),
                                                      observation=box(25)))
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.distance_threshold = DISTANCE_THRESHOLD
        self.initial_gripper_xpos = MJ_INITIAL_GRIPPER_XPOS.copy()
        self.height_offset = MJ_HEIGHT_OFFSET
        self.goal = np.zeros(3)
        self.mu: dict = {}
        self.dt_rng = np.random.default_rng(0)

    # -- dynamics (called by DrakeSimToRealWrapper before reset)
    def set_dynamics(self, mu: dict, rng: np.random.Generator) -> None:
        self.mu, self.dt_rng = mu, rng
        g = float(mu.get("controller_gain", 1.0))
        if g != self.gain:  # stiffer/softer joint servos, same damping ratio
            kw = dict(self.sim_kwargs)
            kp, kd = kw.pop("kp", DrakeFetchSim.DEFAULT_KP), kw.pop("kd", DrakeFetchSim.DEFAULT_KD)
            self.sim, self.gain = DrakeFetchSim(kp=kp * g, kd=kd * np.sqrt(g), **kw), g
        self.sim.set_dynamics(mu)

    # -- GoalEnv API
    def compute_reward(self, achieved_goal, goal, info):
        d = np.linalg.norm(np.asarray(achieved_goal) - np.asarray(goal), axis=-1)
        return -(d > self.distance_threshold).astype(np.float32)

    def _get_obs(self):
        s, dt = self.sim, CONTROL_DT  # FetchPush scales velocities by the *nominal* control dt
        grip_pos = s.grip_pos()
        grip_velp = s.grip_velocity() * dt
        object_pos, R = s.box_pose()
        object_rot = rotations.mat2euler(R.matrix())
        v, w = s.box_velocity()
        object_velp, object_velr = v * dt - grip_velp, w * dt
        gripper_state = gripper_vel = np.zeros(2)  # fingers blocked (welded)
        obs = np.concatenate([grip_pos, object_pos, object_pos - grip_pos, gripper_state, object_rot,
                              object_velp, object_velr, grip_velp, gripper_vel])
        return dict(observation=obs.astype(np.float64), achieved_goal=np.array(object_pos, dtype=np.float64),
                    desired_goal=self.goal.copy())

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Same RNG calls, in the same order, as MujocoFetchEnv._reset_sim then _sample_goal.
        g0 = self.initial_gripper_xpos
        xy = g0[:2]
        while np.linalg.norm(xy - g0[:2]) < 0.1:
            xy = g0[:2] + self.np_random.uniform(-OBJ_RANGE, OBJ_RANGE, size=2)
        goal = g0[:3] + self.np_random.uniform(-TARGET_RANGE, TARGET_RANGE, size=3)
        goal[2] = self.height_offset
        self.goal = goal
        self.sim.reset(box_xy=xy, settle=0.1)
        return self._get_obs(), {}

    def step(self, action):
        lam = self.mu.get("action_timestep_lambda")
        dt = CONTROL_DT + (self.dt_rng.exponential(1.0 / lam) if lam else 0.0)
        self.sim.step(np.asarray(action, dtype=float), dt=dt)
        obs = self._get_obs()
        d = np.linalg.norm(obs["achieved_goal"] - self.goal)
        info = {"is_success": float(d < self.distance_threshold)}
        reward = float(self.compute_reward(obs["achieved_goal"], self.goal, info))
        return obs, reward, False, False, info

    # -- rendering: the Drake state is drawn by a MuJoCo FetchPush "mirror" (same meshes and camera as the
    #    MuJoCo env, so side-by-side videos are directly comparable). The mirror is never stepped.
    def _get_mirror(self):
        if self._mirror is None:
            self._mirror = gym.make("FetchPush-v4", render_mode="rgb_array").unwrapped
            self._mirror.reset(seed=0)  # base / torso / head at the reset pose
        return self._mirror

    @property
    def mujoco_renderer(self):
        return self._get_mirror().mujoco_renderer

    def render(self):
        import mujoco
        from gymnasium_robotics.utils import mujoco_utils

        m = self._get_mirror()
        q = self.sim.plant.GetPositions(self.sim.pctx)[self.sim.q_idx]
        for name, v in zip(ARM_JOINTS, q):
            mujoco_utils.set_joint_qpos(m.model, m.data, "robot0:" + name, v)
        p, R = self.sim.box_pose()
        mujoco_utils.set_joint_qpos(m.model, m.data, "object0:joint", np.concatenate([p, R.ToQuaternion().wxyz()]))
        m.goal = self.goal.copy()
        mujoco.mj_forward(m.model, m.data)
        return m.render()


def make_drake_env(max_episode_steps: int = 50, render_mode: str | None = None, **sim_kwargs) -> gym.Env:
    """Drake FetchPush env, wrapped in a TimeLimit like gym.make('FetchPush-v4')."""
    return gym.wrappers.TimeLimit(DrakeFetchPushEnv(render_mode=render_mode, **sim_kwargs),
                                  max_episode_steps=max_episode_steps)


def _wrapper_class():
    from collections import deque

    from .domains import sample_domain
    from .wrappers import SimToRealWrapper

    class DrakeSimToRealWrapper(SimToRealWrapper):
        """SimToRealWrapper for the Drake env: same domain sampling, observation noise and action delay;
        the physical parameters go through ``DrakeFetchPushEnv.set_dynamics``."""

        def __init__(self, env: gym.Env, domain: dict | None = None, seed: int | None = None):
            gym.Wrapper.__init__(self, env)
            self._u = env.unwrapped
            assert isinstance(self._u, DrakeFetchPushEnv)
            self.domain = dict(domain or {})
            self.rng = np.random.default_rng(seed)
            self.mu = sample_domain({}, self.rng)
            self._action_queue = deque()
            self._nsub = None
            n = env.observation_space["observation"].shape[0]
            self._obs_count, self._obs_mean, self._obs_m2 = 0, np.zeros(n), np.zeros(n)

        def _apply_mu(self) -> None:
            self._u.set_dynamics(self.mu, self.rng)

        def _shift_table(self, obs: dict) -> dict:
            return obs

    return DrakeSimToRealWrapper


def wrap_drake(env: gym.Env, domain: dict | None, seed: int | None) -> gym.Env:
    return _wrapper_class()(env, domain, seed)
