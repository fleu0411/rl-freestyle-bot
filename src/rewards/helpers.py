"""Geometry, physics, and space-awareness helpers for RLGym v2 rewards."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import Car, GameState

BLUE_GOAL_POS = np.array([0.0, -common_values.BACK_NET_Y, 0.0], dtype=np.float32)
ORANGE_GOAL_POS = np.array([0.0, common_values.BACK_NET_Y, 0.0], dtype=np.float32)


def safe_norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def safe_unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return np.zeros_like(v, dtype=np.float32)
    return (v / n).astype(np.float32)


def attack_goal_pos(car: Car) -> np.ndarray:
    """Position of the net this car is trying to score on."""
    return ORANGE_GOAL_POS if car.team_num == common_values.BLUE_TEAM else BLUE_GOAL_POS


def own_goal_pos(car: Car) -> np.ndarray:
    """Position of this car's own net."""
    return BLUE_GOAL_POS if car.team_num == common_values.BLUE_TEAM else ORANGE_GOAL_POS


def is_on_wall(car: Car) -> bool:
    """True when the car is driving on a side wall or back wall (not floor or ceiling)."""
    if not car.on_ground:
        return False
    pos = car.physics.position
    up = car.physics.up
    if pos[2] < 140.0 or pos[2] > common_values.CEILING_Z - 180.0:
        return False
    near_side = abs(float(pos[0])) > common_values.SIDE_WALL_X - 250.0
    near_back = abs(float(pos[1])) > common_values.BACK_WALL_Y - 250.0
    vertical_surface = abs(float(up[2])) < 0.55
    return (near_side or near_back) and vertical_surface


def is_near_wall(pos: np.ndarray, margin: float = 650.0) -> bool:
    """True when a position is close to a side wall or back wall."""
    return (
        abs(float(pos[0])) > common_values.SIDE_WALL_X - margin
        or abs(float(pos[1])) > common_values.BACK_WALL_Y - margin
    )


def nearest_opponent_distance(agent_id: Any, state: GameState) -> float:
    """
    Distance from the ball (or car if closer) to the nearest non-demoed opponent.
    Returns a large distance (6000 uu) in freeplay / 1v0 mode.
    """
    car = state.cars[agent_id]
    ball_pos = state.ball.position
    car_pos = car.physics.position

    min_dist = 6000.0
    for other_id, other_car in state.cars.items():
        if other_id == agent_id or other_car.team_num == car.team_num:
            continue
        if other_car.is_demoed:
            continue
        d_ball = safe_norm(other_car.physics.position - ball_pos)
        d_car = safe_norm(other_car.physics.position - car_pos)
        min_dist = min(min_dist, d_ball, d_car)
    return min_dist


def compute_space_multipliers(
    agent_id: Any,
    state: GameState,
    space_cfg: Dict[str, Any],
) -> Tuple[float, float, float]:
    """
    Compute space-awareness multipliers:
      - space_factor in [0.0, 1.0]: 0.0 = heavy opponent pressure, 1.0 = wide open space
      - freestyle_mult: scales freestyle mechanics rewards up when you have space
      - pressure_mult: scales safe clears/shots/shadow defense up when opponent is close
    """
    if not space_cfg.get("enabled", True):
        return 1.0, 1.0, 1.0

    pressure_dist = float(space_cfg.get("pressure_dist_uu", 1100.0))
    free_dist = float(space_cfg.get("free_space_dist_uu", 2600.0))
    min_fs = float(space_cfg.get("min_freestyle_mult", 0.25))
    max_fs = float(space_cfg.get("max_freestyle_mult", 1.50))
    pressure_safe = float(space_cfg.get("pressure_safe_mult", 1.60))

    opp_dist = nearest_opponent_distance(agent_id, state)
    span = max(1.0, free_dist - pressure_dist)
    space_factor = float(np.clip((opp_dist - pressure_dist) / span, 0.0, 1.0))

    freestyle_mult = min_fs + (max_fs - min_fs) * space_factor
    pressure_mult = 1.0 + (pressure_safe - 1.0) * (1.0 - space_factor)
    return space_factor, freestyle_mult, pressure_mult


def is_on_arena_surface(car: Car) -> bool:
    """
    True when the car has wheels on an actual arena surface (floor, wall, or ceiling).
    Crucial for RLGym v2 because car.on_ground is sum(wheels_with_contact) >= 3,
    which is also momentarily True during a mid-air 4-wheel ball flip reset!
    """
    if not car.on_ground:
        return False
    pos = car.physics.position
    on_floor = float(pos[2]) < 120.0
    on_ceiling = float(pos[2]) > common_values.CEILING_Z - 180.0
    on_side_wall = abs(float(pos[0])) > common_values.SIDE_WALL_X - 180.0
    on_back_wall = abs(float(pos[1])) > common_values.BACK_WALL_Y - 180.0
    return on_floor or on_ceiling or on_side_wall or on_back_wall
