"""Parity tests for GigaLearnCPP checkpoint loading + RLBot v5 DefaultObs/DefaultAction inference."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rlbot_bot.bot import PacketConverter, action_vector_to_controller
from src.gigalearn_inference import (
    GigaLearnPolicyRunner,
    build_rlgc_default_obs,
    get_rlgc_action_mask,
    get_rlgc_lookup_table,
)


def _fake_packet(frame: int = 10):
    vec = lambda x, y, z: SimpleNamespace(x=x, y=y, z=z)
    rot = lambda p, y, r: SimpleNamespace(pitch=p, yaw=y, roll=r)
    inp = SimpleNamespace(jump=False, boost=False, handbrake=False)
    from rlbot.flat import AirState

    blue = SimpleNamespace(
        team=0,
        boost=60.0,
        demolished_timeout=-1.0,
        is_supersonic=False,
        has_jumped=False,
        has_double_jumped=False,
        has_dodged=False,
        dodge_elapsed=0.0,
        dodge_timeout=-1.0,
        air_state=AirState.OnGround,
        last_input=inp,
        physics=SimpleNamespace(location=vec(0.0, -2000.0, 17.0), velocity=vec(0.0, 500.0, 0.0), angular_velocity=vec(0.0, 0.0, 0.0), rotation=rot(0.0, 1.5708, 0.0)),
    )
    orange = SimpleNamespace(
        team=1,
        boost=80.0,
        demolished_timeout=-1.0,
        is_supersonic=False,
        has_jumped=False,
        has_double_jumped=False,
        has_dodged=False,
        dodge_elapsed=0.0,
        dodge_timeout=-1.0,
        air_state=AirState.OnGround,
        last_input=inp,
        physics=SimpleNamespace(location=vec(0.0, 2000.0, 17.0), velocity=vec(0.0, -500.0, 0.0), angular_velocity=vec(0.0, 0.0, 0.0), rotation=rot(0.0, -1.5708, 0.0)),
    )
    ball = SimpleNamespace(
        physics=SimpleNamespace(location=vec(100.0, 200.0, 93.0), velocity=vec(0.0, 0.0, 0.0), angular_velocity=vec(0.0, 0.0, 0.0), rotation=rot(0.0, 0.0, 0.0))
    )
    pads = [SimpleNamespace(is_active=True, timer=0.0) for _ in range(34)]
    return SimpleNamespace(
        match_info=SimpleNamespace(frame_num=frame),
        balls=[ball],
        players=[blue, orange],
        boost_pads=pads,
    )


def test_rlgc_default_obs_and_action_table():
    table, masks = get_rlgc_lookup_table()
    assert table.shape == (90, 8)
    assert masks["ground"].shape == (90,)
    assert masks["ground"].sum() > 0 and masks["air"].sum() > 0

    conv = PacketConverter()
    gs = conv.convert(_fake_packet())
    obs_blue = build_rlgc_default_obs(0, gs)
    obs_orange = build_rlgc_default_obs(1, gs)
    assert obs_blue.shape == (89,)
    assert obs_orange.shape == (89,)
    # Ball x, y must be inverted for Orange vs Blue
    assert np.isclose(obs_blue[0], -obs_orange[0], atol=1e-5)
    assert np.isclose(obs_blue[1], -obs_orange[1], atol=1e-5)
    assert np.isclose(obs_blue[2], obs_orange[2], atol=1e-5)


def test_load_real_gigalearn_checkpoint_if_present():
    ckpt = Path("/tmp/giga_bench_ckpt/192000")
    if not (ckpt / "POLICY.lt").exists():
        pytest.skip("No local smoke checkpoint at /tmp/giga_bench_ckpt/192000")
    runner = GigaLearnPolicyRunner(ckpt, device="cpu", deterministic=True)
    assert runner.obs_dim == 89
    assert runner.n_actions == 90

    conv = PacketConverter()
    gs = conv.convert(_fake_packet())
    obs = build_rlgc_default_obs(1, gs)
    mask = get_rlgc_action_mask(gs.cars[1], runner.action_masks)
    idx = runner.act(obs, action_mask=mask)
    assert 0 <= idx < 90
    assert mask[idx]
    ctrl = action_vector_to_controller(runner.lookup_table[idx])
    assert -1.0 <= ctrl.throttle <= 1.0


def test_nexto_obs_and_policy_runner(tmp_path):
    from pathlib import Path
    import numpy as np
    from rlgym.rocket_league import common_values
    from rlgym.rocket_league.api import Car, GameState, PhysicsObject
    from src.gigalearn_inference import GigaLearnPolicyRunner, build_nexto_obs

    gs = GameState()
    gs.boost_pad_timers = np.zeros(len(common_values.BOOST_LOCATIONS), dtype=np.float32)
    ball = PhysicsObject()
    ball.position = np.array([100.0, 200.0, 93.0], dtype=np.float32)
    ball.linear_velocity = np.array([50.0, -30.0, 0.0], dtype=np.float32)
    ball.angular_velocity = np.zeros(3, dtype=np.float32)
    gs.ball = ball

    cars = {}
    for idx, team in ((0, common_values.BLUE_TEAM), (1, common_values.ORANGE_TEAM)):
        c = Car()
        c.team_num = team
        c.boost_amount = 33.0
        c.on_ground = True
        c.has_jumped = False
        c.has_flipped = False
        c.demo_respawn_timer = 0.0
        p = PhysicsObject()
        p.position = np.array([0.0, -2000.0 if idx == 0 else 2000.0, 17.0], dtype=np.float32)
        p.linear_velocity = np.array([0.0, 500.0 if idx == 0 else -500.0, 0.0], dtype=np.float32)
        p.angular_velocity = np.zeros(3, dtype=np.float32)
        p.euler_angles = np.array([0.0, np.pi / 2 if idx == 0 else -np.pi / 2, 0.0], dtype=np.float32)
        c.physics = p
        cars[idx] = c
    gs.cars = cars

    obs_blue = build_nexto_obs(0, gs, prev_action=np.zeros(8, dtype=np.float32), lim_players=2)
    obs_orange = build_nexto_obs(1, gs, prev_action=np.zeros(8, dtype=np.float32), lim_players=2)
    assert obs_blue.shape == (957,)
    assert obs_orange.shape == (957,)
    assert np.isfinite(obs_blue).all() and np.isfinite(obs_orange).all()
    # Self flags in q: IS_SELF=1, IS_MATE=1, IS_OPP=0
    assert obs_blue[0] == 1.0 and obs_blue[1] == 1.0 and obs_blue[2] == 0.0
    assert obs_orange[0] == 1.0 and obs_orange[1] == 1.0 and obs_orange[2] == 0.0

    # If C++ test_nexto_parity saved /tmp/nexto_save_test/POLICY.lt, verify pure-Python loader auto-detects & runs it!
    saved = Path("/tmp/nexto_save_test")
    if (saved / "POLICY.lt").exists():
        runner = GigaLearnPolicyRunner(saved, device="cpu", deterministic=True)
        assert runner.obs_mode == "nexto"
        assert runner.action_masking is False
        assert runner.obs_dim == 957
        act = runner.act(obs_blue)
        assert 0 <= act < 90
