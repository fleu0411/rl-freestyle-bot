"""Strict wall-takeoff sequence detector and empty wall-jump penalty."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
from rlgym.rocket_league import common_values

from .helpers import is_on_arena_surface, is_on_wall, safe_norm


DEFAULTS = {
    "window_seconds": 1.0,
    "jump_after_touch_seconds": 0.5,
    "follow_seconds": 0.4,
    "follow_distance_uu": 400.0,
    "cooldown_seconds": 1.5,
    "empty_jump_distance_uu": 800.0,
    "empty_jump_grace_seconds": 0.6,
    "empty_jump_min_height_uu": 350.0,
}


@dataclass
class _WallState:
    prev_wall: bool = False
    normal: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    wall_limit: float = 0.0
    last_wall_z: float = 0.0
    candidate: Optional[dict] = None
    bonus: Optional[dict] = None
    empty: Optional[dict] = None
    last_paid: int = -999
    last_penalty: int = -999


def wall_normal(car: Any) -> np.ndarray:
    """Horizontal unit normal pointing from the wall into the field."""
    up = np.asarray(car.physics.up, dtype=np.float32)
    n = np.zeros(3, dtype=np.float32)
    if abs(float(up[0])) >= abs(float(up[1])):
        n[0] = -1.0 if float(car.physics.position[0]) > 0 else 1.0
    else:
        n[1] = -1.0 if float(car.physics.position[1]) > 0 else 1.0
    return n


def _jumped(car: Any) -> bool:
    return bool(car.has_jumped or car.is_jumping)


class WallTakeoffDetector:
    def __init__(self, step_dt: float = 8 / 120, cfg: Optional[Dict[str, Any]] = None):
        self.dt = step_dt
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.step_count = 0
        self.cars: Dict[Any, _WallState] = {}
        self.prev_ball = np.zeros(3, dtype=np.float32)

    def reset(self, state: Any) -> None:
        self.step_count = 0
        self.prev_ball = np.array(state.ball.position, dtype=np.float32)
        self.cars = {}
        for aid, car in state.cars.items():
            s = _WallState()
            if is_on_wall(car):
                self._remember_wall(s, car)
            self.cars[aid] = s

    @staticmethod
    def _remember_wall(s: _WallState, car: Any) -> None:
        s.prev_wall = True
        s.normal = wall_normal(car)
        s.wall_limit = float(common_values.SIDE_WALL_X if s.normal[0] != 0 else common_values.BACK_WALL_Y)
        s.last_wall_z = float(car.physics.position[2])

    def _t(self, steps: int) -> float:
        return steps * self.dt

    def compute(self, state: Any, mults: Dict[Any, float]) -> Tuple[Dict[Any, Dict[str, float]], Dict[Any, Dict[str, int]]]:
        self.step_count += 1
        now = self.step_count
        c = self.cfg
        ball = np.asarray(state.ball.position, dtype=np.float32)
        bvel = np.asarray(state.ball.linear_velocity, dtype=np.float32)
        out, events = {}, {}
        eps = 1e-6

        for aid, car in state.cars.items():
            s = self.cars.setdefault(aid, _WallState())
            r = {"wall_takeoff": 0.0, "wall_takeoff_air_touch": 0.0, "empty_wall_jump": 0.0}
            e = {"wall_takeoff": 0, "wall_takeoff_air_touch": 0, "empty_wall_jump": 0}
            out[aid], events[aid] = r, e

            if car.is_demoed:
                self.cars[aid] = _WallState(last_paid=s.last_paid, last_penalty=s.last_penalty)
                continue

            on_wall = is_on_wall(car)
            surface = is_on_arena_surface(car) or on_wall
            airborne = not surface
            pos = np.asarray(car.physics.position, dtype=np.float32)
            vel = np.asarray(car.physics.linear_velocity, dtype=np.float32)
            dist = safe_norm(ball - pos)
            touched = int(car.ball_touches or 0) > 0
            opponent_touch = any(
                int(o.ball_touches or 0) > 0
                for oid, o in state.cars.items()
                if oid != aid and o.team_num != car.team_num
            )
            departed = s.prev_wall and airborne
            if on_wall:
                self._remember_wall(s, car)

            n = s.normal
            wall_dist = s.wall_limit + float(np.dot(ball, n))
            prev_wall_dist = s.wall_limit + float(np.dot(self.prev_ball, n))
            away = float(np.dot(bvel, n))
            car_away = float(np.dot(vel, n))
            jumped_off = departed and _jumped(car) and car_away > 80.0

            # ---- Empty wall jump: only an actual jump off a high wall ----
            if s.empty is not None:
                q = s.empty
                if touched or surface:
                    # Touching the ball forgives the jump; reaching any surface ends it.
                    s.empty = None
                elif self._t(now - q["start"]) + eps >= c["empty_jump_grace_seconds"]:
                    if (
                        dist > c["empty_jump_distance_uu"]
                        and float(pos[2]) > c["empty_jump_min_height_uu"]
                        and _jumped(car)
                        and self._t(now - s.last_penalty) + eps >= c["cooldown_seconds"]
                    ):
                        r["empty_wall_jump"] = 1.0  # multiplied by negative config weight
                        e["empty_wall_jump"] = 1
                        s.last_penalty = now
                    s.empty = None
            elif (
                jumped_off
                and not touched
                and dist > c["empty_jump_distance_uu"]
                and s.last_wall_z >= c["empty_jump_min_height_uu"]
                and float(vel[2]) > -250.0
            ):
                s.empty = {"start": now}

            # ---- Follow-up air touch after a paid takeoff ----
            if s.bonus is not None:
                q = s.bonus
                if opponent_touch or surface or now - q["paid"] > max(1, round(1.0 / self.dt)):
                    s.bonus = None
                elif touched and airborne and dist < 260 and float(ball[2]) > 220:
                    r["wall_takeoff_air_touch"] = float(mults.get(aid, 1.0))
                    e["wall_takeoff_air_touch"] = 1
                    s.bonus = None

            # ---- Start a candidate only on this car's own touch at its wall ----
            cooled = self._t(now - s.last_paid) + eps >= c["cooldown_seconds"]
            near_ball_wall = prev_wall_dist <= 320.0 or wall_dist <= 250.0
            touch_at_wall = (
                touched
                and (on_wall or jumped_off)
                and float(pos[2]) >= 140.0
                and float(ball[2]) >= 220.0
                and near_ball_wall
                and dist < 300.0
                and not opponent_touch
            )
            if s.candidate is None and cooled and touch_at_wall:
                s.candidate = {
                    "touch": now,
                    "jump": None,
                    "left_wall": False,
                    "follow": 0,
                    "air_touch": False,
                    "jump_touch": bool(jumped_off),
                }

            q = s.candidate
            if q is not None:
                cancel = opponent_touch or self._t(now - q["touch"]) > c["window_seconds"] + eps
                if on_wall and q["jump"] is not None:
                    cancel = True
                if surface and not on_wall:
                    cancel = True
                if float(ball[2]) < 180.0:
                    cancel = True

                if not cancel:
                    if q["jump"] is None:
                        if jumped_off and self._t(now - q["touch"]) <= c["jump_after_touch_seconds"] + eps:
                            q["jump"] = now
                        elif airborne:
                            # Drifted off the wall without jumping.
                            cancel = True
                        elif self._t(now - q["touch"]) > c["jump_after_touch_seconds"] + eps:
                            cancel = True

                    if not cancel:
                        separated = wall_dist >= 125.0 or wall_dist - prev_wall_dist >= 12.0
                        moving_out = away >= 200.0 or (float(bvel[2]) >= 250.0 and away >= 80.0)
                        if separated and moving_out and wall_dist >= 110.0:
                            q["left_wall"] = True

                        if q["jump"] is not None:
                            car_wall_dist = s.wall_limit + float(np.dot(pos, n))
                            if dist > c["follow_distance_uu"]:
                                cancel = True
                            elif airborne:
                                # Count intervals after leaving the wall.
                                if now > q["jump"]:
                                    q["follow"] += 1
                                if touched and now > q["touch"] and dist < 260.0:
                                    q["air_touch"] = True
                                if (
                                    q["left_wall"]
                                    and car_wall_dist >= 70.0
                                    and self._t(q["follow"]) + eps >= c["follow_seconds"]
                                ):
                                    m = float(mults.get(aid, 1.0))
                                    r["wall_takeoff"] = m
                                    e["wall_takeoff"] = 1
                                    s.last_paid = now
                                    if q["air_touch"]:
                                        r["wall_takeoff_air_touch"] = m
                                        e["wall_takeoff_air_touch"] = 1
                                    else:
                                        s.bonus = {"paid": now}
                                    s.candidate = None

                if cancel:
                    s.candidate = None

            s.prev_wall = on_wall

        self.prev_ball = np.array(ball, dtype=np.float32)
        return out, events
