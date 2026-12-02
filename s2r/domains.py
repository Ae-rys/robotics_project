"""Dynamics parameters, domain specs and sampling.

A *domain* is a dict ``{param_name: spec}`` where ``spec`` is one of

* a number            -> parameter fixed to that value (used for pseudo-"real" targets)
* ``{low, high, log}`` -> sampled at every episode reset (``log: true`` = log-uniform)
* ``null`` / missing  -> nominal value of the task (no randomization)

The empty domain ``{}`` is therefore the ideal / nominal simulator.

Sampling a domain gives ``mu``: a dict with one entry for *every* parameter in
``PARAMS`` (nominal values filled in), so ``mu`` always has the same structure.
This is the "dynamics parameter vector" of Peng et al. (2018).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Bodies / joints of the Fetch arm that get per-link randomization (Peng: "mass of
# each link", "damping of each joint"). Head, torso and base are left untouched.
ARM_LINKS = [
    "robot0:shoulder_pan_link",
    "robot0:shoulder_lift_link",
    "robot0:upperarm_roll_link",
    "robot0:elbow_flex_link",
    "robot0:forearm_roll_link",
    "robot0:wrist_flex_link",
    "robot0:wrist_roll_link",
    "robot0:gripper_link",
    "robot0:r_gripper_finger_link",
    "robot0:l_gripper_finger_link",
]
ARM_JOINTS = [
    "robot0:shoulder_pan_joint",
    "robot0:shoulder_lift_joint",
    "robot0:upperarm_roll_joint",
    "robot0:elbow_flex_joint",
    "robot0:forearm_roll_joint",
    "robot0:wrist_flex_joint",
    "robot0:wrist_roll_joint",
]

# name -> (nominal value, size, dtype, description)
# size > 1 means one independent sample per element (per link / per joint).
PARAMS: dict[str, dict[str, Any]] = {
    "link_mass": dict(nominal=1.0, size=len(ARM_LINKS), dtype=float,
                      doc="multiplier on mass+inertia of each arm link (Peng: [0.25, 4])"),
    "joint_damping": dict(nominal=1.0, size=len(ARM_JOINTS), dtype=float,
                          doc="multiplier on damping of each arm joint (Peng: [0.2, 20])"),
    "puck_mass": dict(nominal=1.0, size=1, dtype=float,
                      doc="multiplier on the puck (object0) mass, nominal 2 kg"),
    "puck_friction": dict(nominal=1.0, size=1, dtype=float,
                          doc="multiplier on the task's nominal sliding friction of the puck geom: 1.0 in "
                              "FetchPush (so = absolute value there), 0.1 in FetchSlide (Peng: [0.1, 5]). "
                              "See SimToRealWrapper (friction_on_table) for MuJoCo's max() combination"),
    "puck_damping": dict(nominal=0.01, size=1, dtype=float,
                         doc="absolute damping of the puck free joint, N s/m (Peng: [0.01, 0.2])"),
    "table_height": dict(nominal=0.0, size=1, dtype=float,
                         doc="offset (m) of the table+puck+goal height. Only <= 0 is safe: the "
                             "FetchPush gripper starts at table level (Peng: +-0.02)"),
    "controller_gain": dict(nominal=1.0, size=1, dtype=float,
                            doc="multiplier on the stiffness of the mocap weld that drives the "
                                "end-effector (FetchPush analogue of Peng's position-controller gains)"),
    "action_timestep_lambda": dict(nominal=None, size=1, dtype=float,
                                   doc="rate (1/s) of the exponential extra delay: dt = 0.04 + Exp(lambda), "
                                       "resampled each step. None = fixed dt (Peng: [125, 1000])"),
    "obs_noise": dict(nominal=0.0, size=1, dtype=float,
                      doc="gaussian obs noise std, as a fraction of the running std of each feature (Peng: 0.05)"),
    "action_delay": dict(nominal=0, size=1, dtype=int,
                         doc="actions are applied this many control steps late (not in Peng; "
                             "used as an *unmodelled* reality-gap effect in the pseudo-real targets)"),
    # Contact parameters (branch drake-gap): what changes between MuJoCo and Drake. Appended last so that the
    # first 25 entries of mu_to_vector keep their meaning. Ignored by the Drake env (its contact is fixed).
    "contact_hardness": dict(nominal=0.0, size=1, dtype=float,
                             doc="0 = FetchPush's soft box/table contact (solref 0.02, solimp 0.9/0.95), 1 = hard "
                                 "(solref 0.004 = 2 sim dt, solimp 0.99/0.999), log-interpolated. Hard contact makes "
                                 "the box tip over as in Drake's hydroelastic contact"),
    "friction_cone": dict(nominal=0, size=1, dtype=int,
                          doc="MuJoCo friction cone: 0 = pyramidal (FetchPush), 1 = elliptic (closer to Drake's "
                              "Coulomb model)"),
    "finger_friction": dict(nominal=1.0, size=1, dtype=float,
                            doc="multiplier on the sliding friction of the two finger geoms (finger-box contact)"),
    "puck_com_height": dict(nominal=0.0, size=1, dtype=float,
                            doc="offset (m) of the box centre of mass along z (box half-size 0.025). Higher = the "
                                "box tips over more easily when pushed, as it does in Drake"),
}


def _is_range(spec: Any) -> bool:
    return isinstance(spec, dict) and "low" in spec and "high" in spec


def _sample_one(spec: Any, nominal: Any, size: int, dtype, rng: np.random.Generator):
    if spec is None:
        val = nominal if nominal is None else np.full(size, nominal, dtype=dtype)
    elif _is_range(spec):
        lo, hi = float(spec["low"]), float(spec["high"])
        if dtype is int:
            val = rng.integers(int(lo), int(hi) + 1, size=size)
        elif spec.get("log", False):
            val = np.exp(rng.uniform(np.log(lo), np.log(hi), size=size))
        else:
            val = rng.uniform(lo, hi, size=size)
    else:  # fixed value (scalar broadcast to all elements, or explicit list)
        val = np.broadcast_to(np.asarray(spec, dtype=dtype), (size,)).copy()
    if val is not None and size == 1:
        val = dtype(val[0])
    return val


def sample_domain(domain: dict, rng: np.random.Generator) -> dict:
    """Draw one set of dynamics parameters ``mu`` from a domain spec."""
    unknown = set(domain) - set(PARAMS)
    if unknown:
        raise KeyError(f"Unknown dynamics parameter(s) {unknown}. Known: {list(PARAMS)}")
    return {
        name: _sample_one(domain.get(name), p["nominal"], p["size"], p["dtype"], rng)
        for name, p in PARAMS.items()
    }


def scale_domain(domain: dict, alpha: float) -> dict:
    """Shrink a domain toward the nominal simulator: ``alpha = 0`` -> nominal, ``alpha = 1`` -> ``domain``.

    Used for a linear randomization curriculum. Each bound ``b`` of a range, and each fixed value, becomes
    ``nom + alpha (b - nom)``, in log space for ``log: true`` ranges (so [0.1, 5] around 1 becomes
    [0.1^a, 5^a]). Parameters whose nominal is ``None`` are rates of a random effect
    (``action_timestep_lambda``: mean extra delay 1/lambda): their values are divided by ``alpha``, which
    scales the mean delay by ``alpha``, and they are dropped at ``alpha = 0``. Non-numeric keys (``engine``,
    ``drake``) are kept as they are.
    """
    alpha = float(np.clip(alpha, 0.0, 1.0))
    out = {}
    for name, spec in domain.items():
        if name not in PARAMS:
            out[name] = copy.deepcopy(spec)
            continue
        nom = PARAMS[name]["nominal"]
        if alpha >= 1.0:
            out[name] = copy.deepcopy(spec)
            continue
        if nom is None:  # rate of a random effect: lambda / alpha
            if alpha > 0.0:
                out[name] = ({**spec, "low": float(spec["low"]) / alpha, "high": float(spec["high"]) / alpha}
                             if _is_range(spec) else float(spec) / alpha)
            continue
        if _is_range(spec):
            log = bool(spec.get("log", False))

            def lerp(b):
                return float(np.exp((1 - alpha) * np.log(nom) + alpha * np.log(b))) if log \
                    else float(nom + alpha * (b - nom))

            lo, hi = lerp(float(spec["low"])), lerp(float(spec["high"]))
            if PARAMS[name]["dtype"] is int:
                lo, hi = int(round(lo)), int(round(hi))
            out[name] = {**spec, "low": lo, "high": hi}
        else:
            val = np.asarray(spec, dtype=float)
            val = nom + alpha * (val - nom)
            out[name] = int(round(float(val))) if PARAMS[name]["dtype"] is int else val.tolist()
    return out


def mu_to_vector(mu: dict) -> np.ndarray:
    """Flatten ``mu`` into a fixed-size float vector (e.g. for an omniscient critic)."""
    parts = []
    for name, p in PARAMS.items():
        v = mu[name]
        if v is None:
            v = 0.0
        parts.append(np.atleast_1d(np.asarray(v, dtype=np.float32)))
    return np.concatenate(parts)


def is_randomized(domain: dict) -> bool:
    return any(_is_range(v) for v in domain.values())


# --------------------------------------------------------------------------- #
# Named domains (configs/domains.yaml)
# --------------------------------------------------------------------------- #
DEFAULT_DOMAINS_FILE = Path(__file__).resolve().parent.parent / "configs" / "domains.yaml"


def load_domains(path: str | Path = DEFAULT_DOMAINS_FILE) -> dict[str, dict]:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return {name: resolve_domain(name, raw) for name in raw}


def resolve_domain(spec: str | dict, library: dict | None = None, _depth: int = 0) -> dict:
    """Turn a domain name or inline dict into a flat ``{param: spec}`` dict.

    Supports inheritance: ``{base: other_domain, set: {param: spec_or_null}}``.
    A ``null`` in ``set`` removes the randomization of that parameter (nominal value).
    """
    if _depth > 20:
        raise RecursionError("domain inheritance too deep (cycle?)")
    if library is None:
        with open(DEFAULT_DOMAINS_FILE) as f:
            library = yaml.safe_load(f) or {}
    if isinstance(spec, str):
        if spec not in library:
            raise KeyError(f"Unknown domain '{spec}'. Available: {list(library)}")
        spec = library[spec]
    spec = copy.deepcopy(spec or {})
    if "base" in spec or "set" in spec:
        out = resolve_domain(spec.get("base", {}), library, _depth + 1) if spec.get("base") else {}
        for k, v in (spec.get("set") or {}).items():
            if v is None:
                out.pop(k, None)
            else:
                out[k] = v
        return out
    return {k: v for k, v in spec.items() if v is not None}
