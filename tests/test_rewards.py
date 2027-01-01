"""Unit tests for Freestyle, Movement, General SSL, Space Awareness, Zero-Sum, and Annealing rewards."""
from __future__ import annotations

import math
import numpy as np
import pytest
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import Car, GameConfig, GameState, PhysicsObject

from src.config import load_config
from src.rewards.combined import FreestyleRewardSystem
from src.rewards.helpers import compute_space_multipliers


def _euler_to_quat(pitch: float, yaw: float, roll: float) -> np.ndarray:
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float32,
    )


def _make_car(
    team: int = 0,
    pos=(0.0, -1000.0, 17.0),
    vel=(0.0, 0.0, 0.0),
    pitch: float = 0.0,
    yaw: float = math.pi / 2,
    roll: float = 0.0,
    on_ground: bool = True,
    boost: float = 50.0,
    ball_touches: int = 0,
    is_flipping: bool = False,
    has_flipped: bool = False,
    has_jumped: bool = False,
    wheels_contact=(True, True, True, True),
) -> Car:
    c = Car()
    c.team_num = team
    c.hitbox_type = common_values.OCTANE
    c.boost_amount = float(boost)
    c.on_ground = on_ground
    c.wheels_with_contact = tuple(wheels_contact)
    c.ball_touches = ball_touches
    c.demo_respawn_timer = 0.0
    c.bump_victim_id = None
    c.air_time_since_jump = 0.0
    c.jump_time = 0.0
    c.flip_time = 0.0
    c.has_jumped = has_jumped
    c.has_double_jumped = False
    c.has_flipped = has_flipped
    c.is_jumping = False
    c.is_holding_jump = False
    c.is_flipping = is_flipping
    c.handbrake = 0.0
    c.supersonic_time = 0.1 if float(np.linalg.norm(vel)) >= 2200.0 else 0.0
    c.flip_torque = np.array([0.0, -1.0, 0.0], dtype=np.float32) if is_flipping else np.zeros(3, dtype=np.float32)
    c.autoflip_timer = 0.0
    c.autoflip_direction = 0.0
    c.boost_active_time = 0.0
    c.supersonic_time = 0.0

    p = PhysicsObject()
    p.position = np.array(pos, dtype=np.float32)
    p.linear_velocity = np.array(vel, dtype=np.float32)
    p.angular_velocity = np.zeros(3, dtype=np.float32)
    p.quaternion = _euler_to_quat(pitch, yaw, roll)
    c.physics = p
    return c


def _make_state(blue_car: Car, orange_car: Car, ball_pos=(0.0, 0.0, 93.15), ball_vel=(0.0, 0.0, 0.0), goal_scored=False) -> GameState:
    gs = GameState()
    gs.tick_count = 1
    gs.goal_scored = goal_scored
    gs.config = GameConfig()
    gs.boost_pad_timers = np.zeros(len(common_values.BOOST_LOCATIONS), dtype=np.float32)
    b = PhysicsObject()
    b.position = np.array(ball_pos, dtype=np.float32)
    b.linear_velocity = np.array(ball_vel, dtype=np.float32)
    b.angular_velocity = np.zeros(3, dtype=np.float32)
    b.quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    gs.ball = b
    gs.cars = {0: blue_car, 1: orange_car}
    return gs


def test_space_awareness_scaling():
    cfg = load_config()
    space_cfg = cfg["space_awareness"]

    # Opponent very close (high pressure)
    st_close = _make_state(
        _make_car(0, pos=(0, 0, 500)),
        _make_car(1, pos=(0, 400, 500)),
        ball_pos=(0, 100, 550),
    )
    sf_close, fs_close, p_close = compute_space_multipliers(0, st_close, space_cfg)

    # Opponent very far (wide open space)
    st_far = _make_state(
        _make_car(0, pos=(0, 0, 500)),
        _make_car(1, pos=(0, 4000, 17)),
        ball_pos=(0, 100, 550),
    )
    sf_far, fs_far, p_far = compute_space_multipliers(0, st_far, space_cfg)

    assert sf_close == pytest.approx(0.0)
    assert sf_far == pytest.approx(1.0)
    assert fs_far > fs_close * 4.0
    assert p_close > p_far


def test_flip_reset_multi_reset_and_flip_after_reset():
    cfg = load_config()
    rf = FreestyleRewardSystem(cfg)
    agents = [0, 1]
    shared = {}

    # Initial airborne state WITHOUT flip (has_flipped=True => has_flip=False)
    blue = _make_car(0, pos=(0, 500, 900), vel=(0, 400, 100), on_ground=False, has_jumped=True, has_flipped=True, wheels_contact=(False, False, False, False))
    orange = _make_car(1, pos=(0, 4200, 17))
    st0 = _make_state(blue, orange, ball_pos=(0, 560, 1050), ball_vel=(0, 400, 150))
    rf.reset(agents, st0, shared)

    # Step 1: 4 wheels touch ball & regain flip (has_flipped=False => can_flip/has_flip=True)
    blue1 = _make_car(0, pos=(0, 520, 920), vel=(0, 400, 100), on_ground=False, has_jumped=False, has_flipped=False, ball_touches=1, wheels_contact=(True, True, True, True))
    st1 = _make_state(blue1, orange, ball_pos=(0, 560, 1040), ball_vel=(0, 400, 150))
    rf.get_rewards(agents, st1, {0: False, 1: False}, {0: False, 1: False}, shared)
    assert shared["reward_breakdown"][0].get("flip_reset", 0.0) > 0.0
    assert shared["freestyle_events"]["flip_reset"] == 1

    # Step 2: Use the reset flip to hit the ball hard!
    blue2 = _make_car(0, pos=(0, 560, 950), vel=(0, 600, 200), on_ground=False, is_flipping=True, has_flipped=True, ball_touches=1, wheels_contact=(False, False, False, False))
    st2 = _make_state(blue2, orange, ball_pos=(0, 600, 1080), ball_vel=(0, 1200, 450))
    rf.get_rewards(agents, st2, {0: False, 1: False}, {0: False, 1: False}, shared)
    assert shared["reward_breakdown"][0].get("flip_after_reset", 0.0) > 0.0

    # Wait 8 steps in air without flip, then get a SECOND reset in same airborne possession -> multi_reset_bonus!
    for _ in range(8):
        b_wait = _make_car(0, pos=(0, 700, 1000), vel=(0, 400, 50), on_ground=False, has_jumped=True, has_flipped=True, wheels_contact=(False, False, False, False))
        st_w = _make_state(b_wait, orange, ball_pos=(0, 760, 1150), ball_vel=(0, 400, 50))
        rf.get_rewards(agents, st_w, {0: False, 1: False}, {0: False, 1: False}, shared)

    blue_r2 = _make_car(0, pos=(0, 740, 1040), vel=(0, 400, 100), on_ground=False, has_jumped=False, has_flipped=False, ball_touches=1, wheels_contact=(True, True, True, True))
    st_r2 = _make_state(blue_r2, orange, ball_pos=(0, 760, 1150), ball_vel=(0, 400, 100))
    rf.get_rewards(agents, st_r2, {0: False, 1: False}, {0: False, 1: False}, shared)
    assert shared["reward_breakdown"][0].get("multi_reset_bonus", 0.0) > 0.0
    assert shared["freestyle_events"]["multi_reset"] == 1


def test_musty_maktuf_and_arsenal_detection():
    cfg = load_config()
    rf = FreestyleRewardSystem(cfg)
    agents = [0, 1]
    shared = {}
    orange = _make_car(1, pos=(0, 4200, 17))

    # Maktuf reset: inverted (roll=pi -> up.z = -1) regaining flip with upward ball pop
    b0 = _make_car(0, pos=(0, 500, 900), on_ground=False, has_jumped=True, has_flipped=True, roll=math.pi, wheels_contact=(False,) * 4)
    rf.reset(agents, _make_state(b0, orange, ball_pos=(0, 540, 1040), ball_vel=(0, 300, 100)), shared)

    b1 = _make_car(0, pos=(0, 520, 920), on_ground=False, has_jumped=False, has_flipped=False, roll=math.pi, ball_touches=1, wheels_contact=(True,) * 4)
    rf.get_rewards(agents, _make_state(b1, orange, ball_pos=(0, 540, 1040), ball_vel=(0, 400, 350)), {0: False, 1: False}, {0: False, 1: False}, shared)
    assert shared["reward_breakdown"][0].get("maktuf_reset", 0.0) > 0.0

    # Musty flick: airborne backflip below ball imparting huge forward velocity
    b_musty = _make_car(0, pos=(0, 600, 880), on_ground=False, is_flipping=True, has_flipped=True, roll=math.pi, ball_touches=1, wheels_contact=(False,) * 4)
    rf.get_rewards(agents, _make_state(b_musty, orange, ball_pos=(0, 640, 960), ball_vel=(0, 1800, 500)), {0: False, 1: False}, {0: False, 1: False}, shared)
    assert shared["reward_breakdown"][0].get("musty_flick", 0.0) > 0.0


def test_movement_wave_dash_wall_dash_and_chain_dash():
    cfg = load_config()
    rf = FreestyleRewardSystem(cfg)
    agents = [0, 1]
    shared = {}
    orange = _make_car(1, pos=(0, 4200, 17))

    # Start low airborne flipping into ground
    b0 = _make_car(0, pos=(0, 0, 80), vel=(0, 900, -100), on_ground=False, is_flipping=True, wheels_contact=(False,) * 4)
    rf.reset(agents, _make_state(b0, orange), shared)

    # Land on floor with big horizontal speed burst -> wave_dash
    b1 = _make_car(0, pos=(0, 100, 17), vel=(0, 1500, 0), on_ground=True, is_flipping=True, wheels_contact=(True,) * 4)
    rf.get_rewards(agents, _make_state(b1, orange), {0: False, 1: False}, {0: False, 1: False}, shared)
    assert shared["reward_breakdown"][0].get("wave_dash", 0.0) > 0.0

    # Wall dash: leave the wall with a new flip and immediately return to that wall faster.
    x = common_values.SIDE_WALL_X - 20
    b2 = _make_car(0, pos=(x, 300, 400), vel=(0, 1500, 0), roll=-math.pi / 2, on_ground=True)
    rf.get_rewards(agents, _make_state(b2, orange), {0: False, 1: False}, {0: False, 1: False}, shared)
    b2 = _make_car(0, pos=(x, 340, 400), vel=(0, 1500, 0), roll=-math.pi / 2, on_ground=True)
    rf.get_rewards(agents, _make_state(b2, orange), {0: False, 1: False}, {0: False, 1: False}, shared)
    b3 = _make_car(0, pos=(x - 40, 380, 420), vel=(0, 1550, 0), roll=-math.pi / 2, on_ground=False, is_flipping=True, has_jumped=True, wheels_contact=(False,) * 4)
    rf.get_rewards(agents, _make_state(b3, orange), {0: False, 1: False}, {0: False, 1: False}, shared)
    b4 = _make_car(0, pos=(x, 450, 420), vel=(0, 2000, 0), roll=-math.pi / 2, on_ground=True)
    rf.get_rewards(agents, _make_state(b4, orange), {0: False, 1: False}, {0: False, 1: False}, shared)
    assert shared["reward_breakdown"][0].get("wall_dash", 0.0) > 0.0
    assert shared["reward_breakdown"][0].get("chain_dash", 0.0) > 0.0


def test_goal_zero_sum_and_annealing():
    cfg = load_config()
    rf = FreestyleRewardSystem(cfg)
    assert rf.get_shaping_anneal_factor(0) == pytest.approx(1.0)
    assert rf.get_shaping_anneal_factor(1_000_000_000) == pytest.approx(cfg["reward_schedule"]["shaping_min_factor"])

    agents = [0, 1]
    shared = {}
    b0 = _make_car(0, pos=(0, 4500, 17), vel=(0, 1000, 0))
    o0 = _make_car(1, pos=(0, -4000, 17), vel=(0, 1000, 0))
    rf.reset(agents, _make_state(b0, o0), shared)

    rewards = rf.get_rewards(agents, _make_state(b0, o0, ball_pos=(0.0, 5200.0, 100.0), goal_scored=True), {0: True, 1: True}, {0: False, 1: False}, shared)
    assert rewards[0] > 10.0
    assert rewards[1] < -10.0
