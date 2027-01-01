"""Parity between training observations and the RLBot packet conversion."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from rlbot.flat import AirState, ControllerState

from rlbot_bot.bot import PacketConverter, action_vector_to_controller, packet_to_game_state
from src.config import load_config
from src.obs_action import build_obs_builder, get_lookup_table
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import Car, GameConfig, GameState, PhysicsObject
from rlgym.rocket_league.math import euler_to_rotation


def _v3(x=0.0, y=0.0, z=0.0):
    return SimpleNamespace(x=float(x), y=float(y), z=float(z))


def _rot(p=0.0, y=0.0, r=0.0):
    return SimpleNamespace(pitch=float(p), yaw=float(y), roll=float(r))


def _player(team, loc, vel, ang, rot, boost, air, **flags):
    last = SimpleNamespace(
        jump=flags.get("jump", False),
        boost=flags.get("boost", False),
        handbrake=flags.get("handbrake", False),
    )
    return SimpleNamespace(
        team=team,
        boost=boost,
        demolished_timeout=-1.0,
        air_state=air,
        has_jumped=flags.get("has_jumped", False),
        has_double_jumped=flags.get("has_double_jumped", False),
        has_dodged=flags.get("has_dodged", False),
        is_supersonic=flags.get("supersonic", False),
        last_input=last,
        dodge_elapsed=flags.get("dodge_elapsed", 0.0),
        dodge_timeout=flags.get("dodge_timeout", -1.0),
        physics=SimpleNamespace(
            location=_v3(*loc),
            velocity=_v3(*vel),
            angular_velocity=_v3(*ang),
            rotation=_rot(*rot),
        ),
    )


def _packet(players, ball_loc, ball_vel, ball_rot, pads, frame=12):
    ball = SimpleNamespace(
        physics=SimpleNamespace(
            location=_v3(*ball_loc),
            velocity=_v3(*ball_vel),
            angular_velocity=_v3(0.2, -0.4, 0.1),
            rotation=_rot(*ball_rot),
        )
    )
    return SimpleNamespace(
        match_info=SimpleNamespace(frame_num=frame),
        balls=[ball],
        players=players,
        boost_pads=pads,
    )


def _training_physics(loc, vel, ang, rot):
    phys = PhysicsObject()
    phys.position = np.asarray(loc, dtype=np.float32)
    phys.linear_velocity = np.asarray(vel, dtype=np.float32)
    phys.angular_velocity = np.asarray(ang, dtype=np.float32)
    phys.rotation_mtx = euler_to_rotation(np.asarray(rot, dtype=np.float32))
    return phys


def _training_car(team, loc, vel, ang, rot, boost, on_ground, **flags):
    c = Car()
    c.team_num = team
    c.hitbox_type = common_values.OCTANE
    c.ball_touches = 0
    c.bump_victim_id = None
    c.demo_respawn_timer = 0.0
    c.boost_amount = boost
    c.boost_active_time = 0.1 if flags.get("boost", False) else 0.0
    c.handbrake = 0.0
    c.supersonic_time = 0.1 if flags.get("supersonic", False) else 0.0
    c.is_holding_jump = flags.get("jump", False)
    c.has_jumped = flags.get("has_jumped", False)
    c.has_double_jumped = flags.get("has_double_jumped", False)
    c.has_flipped = flags.get("has_dodged", False)
    c.flip_time = flags.get("dodge_elapsed", 0.0)
    c.is_jumping = flags.get("is_jumping", False)
    c.on_ground = on_ground
    c.air_time_since_jump = flags.get("air_time", 0.0)
    c.jump_time = 0.0
    c.physics = _training_physics(loc, vel, ang, rot)
    return c


def _scenario():
    blue = dict(
        team=0,
        loc=(120.0, -1800.0, 17.0),
        vel=(200.0, 900.0, 0.0),
        ang=(0.1, 0.2, -0.3),
        rot=(0.15, 1.2, -0.4),
        boost=42.0,
        air=AirState.OnGround,
    )
    orange = dict(
        team=1,
        loc=(-350.0, 2100.0, 320.0),
        vel=(-100.0, -700.0, 250.0),
        ang=(-0.5, 0.3, 0.8),
        rot=(-0.6, -2.1, 1.1),
        boost=77.0,
        air=AirState.InAir,
        has_jumped=True,
        dodge_timeout=0.4,
        dodge_elapsed=0.2,
    )
    ball_loc = (80.0, 400.0, 180.0)
    ball_vel = (30.0, -200.0, 50.0)
    ball_rot = (0.3, 0.7, -0.2)

    # RLBot pad order is sorted by Y, then X. Put a distinct timer on each RLBot pad.
    locs = np.asarray(common_values.BOOST_LOCATIONS, dtype=np.float32)
    order = sorted(range(len(locs)), key=lambda i: (float(locs[i, 1]), float(locs[i, 0])))
    rlbot_pads = []
    training_timers = np.zeros(len(locs), dtype=np.float32)
    for j, gym_idx in enumerate(order):
        timer = float((j % 7) + 1) * 0.5
        active = j % 5 == 0
        rlbot_pads.append(SimpleNamespace(is_active=active, timer=0.0 if active else timer))
        training_timers[gym_idx] = 0.0 if active else timer

    players = [
        _player(**{k: v for k, v in blue.items()}),
        _player(**{k: v for k, v in orange.items()}),
    ]
    packet = _packet(players, ball_loc, ball_vel, ball_rot, rlbot_pads)

    gs = GameState()
    gs.tick_count = 12
    gs.goal_scored = False
    gs.config = GameConfig()
    gs.ball = _training_physics(ball_loc, ball_vel, (0.2, -0.4, 0.1), ball_rot)
    gs.boost_pad_timers = training_timers
    gs.cars = {
        0: _training_car(0, blue["loc"], blue["vel"], blue["ang"], blue["rot"], blue["boost"], True),
        1: _training_car(
            1,
            orange["loc"],
            orange["vel"],
            orange["ang"],
            orange["rot"],
            orange["boost"],
            False,
            has_jumped=True,
            dodge_elapsed=0.2,
            air_time=float(common_values.DOUBLEJUMP_MAX_DELAY) - 0.4,
        ),
    }
    return packet, gs


def test_packet_obs_matches_training_for_blue_and_orange():
    cfg = load_config()
    builder = build_obs_builder(cfg)
    packet, training_gs = _scenario()
    bot_gs = PacketConverter().convert(packet)

    for idx in (0, 1):
        expected = builder._build_obs(idx, training_gs, {})
        actual = builder._build_obs(idx, bot_gs, {})
        assert expected.shape == (92,)
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, atol=1e-5, err_msg=f"obs mismatch for player {idx}")

    # Orange observation must use inverted physics, so it differs from the blue-frame view.
    blue_obs = builder._build_obs(0, bot_gs, {})
    orange_obs = builder._build_obs(1, bot_gs, {})
    assert not np.allclose(blue_obs[:3], orange_obs[:3])


def test_rotation_matches_rocket_league_euler_convention():
    packet, training_gs = _scenario()
    bot_gs = packet_to_game_state(packet, PacketConverter())
    for idx in (0, 1):
        np.testing.assert_allclose(
            bot_gs.cars[idx].physics.forward,
            training_gs.cars[idx].physics.forward,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            bot_gs.cars[idx].physics.up,
            training_gs.cars[idx].physics.up,
            atol=1e-5,
        )


def test_action_mapping_round_trip():
    table = get_lookup_table()
    assert table.shape == (90, 8)
    for row in table:
        ctrl = action_vector_to_controller(row)
        assert isinstance(ctrl, ControllerState)
        np.testing.assert_allclose(
            [ctrl.throttle, ctrl.steer, ctrl.pitch, ctrl.yaw, ctrl.roll],
            row[:5],
            atol=1e-6,
        )
        assert ctrl.jump == bool(row[5] > 0.5)
        assert ctrl.boost == bool(row[6] > 0.5)
        assert ctrl.handbrake == bool(row[7] > 0.5)


def test_pad_order_is_not_identity():
    from rlbot_bot.bot import rlbot_pad_order

    order = rlbot_pad_order()
    assert len(order) == 34
    assert list(order) != list(range(34))
    assert sorted(order.tolist()) == list(range(34))
