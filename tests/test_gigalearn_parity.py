"""Tests for GigaLearnCPP Orange-side obs/mask parity and pinned play_checkpoint.txt."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import Car, GameState, PhysicsObject

from src.gigalearn_inference import build_rlgc_default_obs, get_rlgc_action_mask, get_rlgc_lookup_table


def _make_car(team: int, pos, vel, fwd, up, boost=33.0, on_ground=True):
    c = Car()
    c.team_num = team
    c.boost_amount = boost
    c.on_ground = on_ground
    c.air_time_since_jump = 0.0
    c.has_jumped = False
    c.has_flipped = False
    c.has_double_jumped = False
    c.demo_respawn_timer = 0.0
    p = PhysicsObject()
    p.position = np.asarray(pos, dtype=np.float32)
    p.linear_velocity = np.asarray(vel, dtype=np.float32)
    p.angular_velocity = np.zeros(3, dtype=np.float32)
    f = np.asarray(fwd, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    r = np.cross(u, f)
    p.rotation_mtx = np.column_stack([f, r, u]).astype(np.float32)
    c.physics = p
    return c


def test_orange_obs_mirrors_blue_symmetrically():
    gs_b = GameState()
    gs_b.ball = PhysicsObject()
    gs_b.ball.position = np.array([200.0, -1000.0, 150.0], dtype=np.float32)
    gs_b.ball.linear_velocity = np.array([100.0, 500.0, 50.0], dtype=np.float32)
    gs_b.ball.angular_velocity = np.array([0.5, -0.2, 0.1], dtype=np.float32)
    gs_b.boost_pad_timers = np.arange(34, dtype=np.float32)
    gs_b.boost_pad_timers[0] = 0.0
    gs_b.cars = {
        0: _make_car(common_values.BLUE_TEAM, [300, -2000, 17], [0, 800, 0], [0, 1, 0], [0, 0, 1], boost=50.0),
        1: _make_car(common_values.ORANGE_TEAM, [-300, 2000, 17], [0, -800, 0], [0, -1, 0], [0, 0, 1], boost=50.0),
    }

    gs_o = GameState()
    gs_o.ball = PhysicsObject()
    gs_o.ball.position = np.array([-200.0, 1000.0, 150.0], dtype=np.float32)
    gs_o.ball.linear_velocity = np.array([-100.0, -500.0, 50.0], dtype=np.float32)
    gs_o.ball.angular_velocity = np.array([-0.5, 0.2, 0.1], dtype=np.float32)
    gs_o.boost_pad_timers = gs_b.boost_pad_timers[::-1].copy()
    gs_o.cars = {
        0: _make_car(common_values.ORANGE_TEAM, [-300, 2000, 17], [0, -800, 0], [0, -1, 0], [0, 0, 1], boost=50.0),
        1: _make_car(common_values.BLUE_TEAM, [300, -2000, 17], [0, 800, 0], [0, 1, 0], [0, 0, 1], boost=50.0),
    }

    obs_blue = build_rlgc_default_obs(0, gs_b, prev_action=np.zeros(8, dtype=np.float32))
    obs_orange = build_rlgc_default_obs(0, gs_o, prev_action=np.zeros(8, dtype=np.float32))
    assert obs_blue.shape == (89,)
    assert np.allclose(obs_blue, obs_orange, atol=1e-6)

    _, masks = get_rlgc_lookup_table()
    mask_ground = get_rlgc_action_mask(gs_o.cars[0], masks)
    assert mask_ground.shape == (90,)
    assert mask_ground.any()


def test_checkpoint_info_fields_for_pinned(tmp_path: Path):
    from src.checkpoint_utils import CheckpointInfo
    d = tmp_path / "400092160"
    d.mkdir()
    (d / "POLICY.lt").write_bytes(b"")
    info = CheckpointInfo(path=d, timesteps=400092160, policy_path=d / "POLICY.lt", bookkeeping={}, backend="gigalearncpp")
    assert info.path == d
    assert info.timesteps == 400092160
    assert info.backend == "gigalearncpp"
