"""Automatic Domain Randomization (OpenAI et al. 2019, "Solving Rubik's Cube with a Robot Hand", Sec. 5).

Every randomized parameter i of a *bounds* domain (e.g. ``peng_all``) gets a current interval
[phi_i^L, phi_i^H]. It starts at a single point, the nominal value, and can never leave the bounds range.
Training episodes sample mu from the current intervals. With probability ``p_boundary`` an episode is a
*boundary* episode instead: one boundary b = (i, side) is drawn uniformly, parameter i is fixed to
phi_i^side and the others are sampled as usual. Its final success goes into the buffer D_b. When D_b holds
``buffer_size`` results, with p = mean(D_b):

    p >= t_high  ->  phi_i^side moves one step outward (wider range, clipped to the bounds)
    p <= t_low   ->  phi_i^side moves one step inward  (narrower range, never past the start value)

and D_b is cleared. Steps are a fraction ``step_frac`` of the bounds width, measured in log space for
log-uniform parameters (multiplicative steps) and in linear space otherwise.

FetchPush-specific choices:
* Per-link / per-joint parameters (link_mass, joint_damping) share one interval. A boundary episode sets
  every element to the boundary value.
* A side whose start value is already on the bound (puck_damping low side, table_height high side) is not
  adapted.
* ``action_timestep_lambda`` has nominal None (fixed dt, i.e. lambda = infinity). Its start is therefore
  the *largest* lambda of the bounds (1000/s, mean extra delay 1 ms), and only the low side (longer delays)
  is adapted. The interval stays linear in lambda, as in Peng (lambda ~ U[125, 1000]).
* A parameter that the bounds domain fixes to a value v != nominal (``obs_noise: 0.05``) becomes a *level*:
  every episode uses the current level phi, which starts at the nominal value (0) and moves toward v.
  Boundary episodes for it use phi as well (its buffer measures performance at the current level).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .domains import PARAMS, _is_range


@dataclass
class _Param:
    name: str
    kind: str              # "range" (sampled in [lo, hi]) | "level" (fixed to the moving side)
    log: bool
    b_lo: float            # bounds, in u-space (log(x) if log else x)
    b_hi: float
    start: float
    lo: float
    hi: float
    step: float
    start_x: float = 0.0   # start value in x-space (returned exactly, no exp(log(x)) round-off)
    sides: list = field(default_factory=list)   # adapted sides: subset of ["low", "high"]

    def to_x(self, u: float) -> float:
        if u == self.start:
            return self.start_x
        return float(math.exp(u)) if self.log else float(u)

    def value(self, side: str) -> float:
        return self.to_x(self.lo if side == "low" else self.hi)


class ADR:
    def __init__(self, bounds: dict, p_boundary: float = 0.5, buffer_size: int = 20, t_low: float = 0.3,
                 t_high: float = 0.7, step_frac: float = 0.1, init_frac: float = 0.0, start: dict | None = None,
                 seed: int = 0, **unused):
        if unused:
            print(f"[adr] ignoring unknown keys {sorted(unused)}")
        assert t_low < t_high, (t_low, t_high)
        self.p_boundary, self.m = float(p_boundary), int(buffer_size)
        self.t_low, self.t_high = float(t_low), float(t_high)
        self.rng = np.random.default_rng(seed)
        self.passthrough: dict = {}       # entries of the bounds domain that are not adapted
        self.params: dict[str, _Param] = {}
        start = start or {}
        for name, spec in bounds.items():
            nom = PARAMS[name]["nominal"]
            if _is_range(spec) and PARAMS[name]["dtype"] is float:
                log = bool(spec.get("log", False))
                lo_x, hi_x = float(spec["low"]), float(spec["high"])
                s_x = float(start.get(name, hi_x if nom is None else min(max(nom, lo_x), hi_x)))
                kind = "range"
            elif isinstance(spec, (int, float)) and PARAMS[name]["dtype"] is float and nom is not None \
                    and float(spec) != float(nom):
                log, kind = False, "level"
                lo_x, hi_x = min(float(nom), float(spec)), max(float(nom), float(spec))
                s_x = float(nom)
            else:  # int ranges, per-element lists, fixed values equal to nominal: left as they are
                self.passthrough[name] = spec
                continue
            f = math.log if log else float
            b_lo, b_hi, s = f(lo_x), f(hi_x), f(s_x)
            half = float(init_frac) * (b_hi - b_lo) / 2
            p = _Param(name, kind, log, b_lo, b_hi, s, max(b_lo, s - half), min(b_hi, s + half),
                       float(step_frac) * (b_hi - b_lo), s_x)
            p.sides = [sd for sd, ok in (("low", s > b_lo), ("high", s < b_hi)) if ok]
            if kind == "level":
                assert len(p.sides) == 1 and half == 0.0
            self.params[name] = p
        self.boundaries = [(p.name, sd) for p in self.params.values() for sd in p.sides]
        self.buffers = {b: [] for b in self.boundaries}

    # ----------------------------------------------------------------- domains
    def _level_value(self, p: _Param) -> float:
        return p.value(p.sides[0])

    def domain(self, boundary: tuple | None = None) -> dict:
        """Current training domain; with ``boundary=(name, side)`` that parameter is fixed at its boundary."""
        dom = dict(self.passthrough)
        for p in self.params.values():
            if p.kind == "level":
                dom[p.name] = self._level_value(p)
            elif p.hi - p.lo < 1e-12:
                dom[p.name] = p.to_x(p.lo)
            else:
                dom[p.name] = dict(low=p.to_x(p.lo), high=p.to_x(p.hi), log=p.log)
        if boundary is not None:
            name, side = boundary
            p = self.params[name]
            dom[name] = self._level_value(p) if p.kind == "level" else p.value(side)
        return dom

    def assign(self, n: int) -> list[tuple[dict, tuple | None]]:
        """One (domain, boundary or None) per env for the next episodes."""
        out = []
        for _ in range(n):
            b = None
            if self.boundaries and self.rng.random() < self.p_boundary:
                b = self.boundaries[self.rng.integers(len(self.boundaries))]
            out.append((self.domain(b), b))
        return out

    # ----------------------------------------------------------------- updates
    def update(self, boundary: tuple | None, success: float) -> str | None:
        """Record the success of one episode. Returns a description if a boundary moved."""
        if boundary is None:
            return None
        buf = self.buffers[boundary]
        buf.append(float(success))
        if len(buf) < self.m:
            return None
        perf = float(np.mean(buf))
        buf.clear()
        name, side = boundary
        p = self.params[name]
        if perf >= self.t_high:
            sign = +1.0     # expand
        elif perf <= self.t_low:
            sign = -1.0     # shrink
        else:
            return None
        old = (p.lo, p.hi)
        if side == "low":
            p.lo = min(max(p.lo - sign * p.step, p.b_lo), p.start)
        else:
            p.hi = max(min(p.hi + sign * p.step, p.b_hi), p.start)
        if (p.lo, p.hi) == old:
            return None
        return f"{name}:{side}{'+' if sign > 0 else '-'} (p={perf:.2f})"

    # ----------------------------------------------------------------- logging
    def width(self) -> float:
        """Mean fraction of the bounds width covered by the current intervals (0 = nominal, 1 = full DR)."""
        w = [(p.hi - p.lo) / (p.b_hi - p.b_lo) for p in self.params.values()]
        return float(np.mean(w)) if w else 0.0

    def columns(self) -> list[str]:
        return [f"{n}_{s}" for n in self.params for s in ("low", "high")]

    def snapshot(self) -> dict:
        row = dict(width=round(self.width(), 4))
        for n, p in self.params.items():
            row[f"{n}_low"], row[f"{n}_high"] = round(p.to_x(p.lo), 6), round(p.to_x(p.hi), 6)
        return row
