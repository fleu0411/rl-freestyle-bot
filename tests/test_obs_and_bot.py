"""Tests for obs consistency, RLBot v5 packet converter, action mapping, and checkpoint reload."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch
from rlbot.flat import AirState
from rlgym_ppo.ppo import DiscreteFF

from rlbot_bot.bot import action_vector_to_controller, packet_to_game_state
from src.checkpoint_utils import CheckpointInfo, PolicyRunner
from src.config import load_config
from src.env_builder import build_rlgym_env
from src.obs_action import build_obs_builder, get_lookup_table


def _v3(x=0.0, y=0.0, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def _rot(p=0.0, y=0.0, r=0.0):
    return SimpleNamespace(pitch=p, yaw=y, roll=r)


def _make_fake_packet():
    ball = SimpleNamespace(
        physics=SimpleNamespace(location=_v3(0, 0, 93.15), velocity=_v3(0, 100, 0), angular_velocity=_v3(), rotation=_rot())
    )
    last_in = SimpleNamespace(jump=False, handbrake=False, boost=True)
    p0 = SimpleNamespace(
        team=0,
        boost=50.0,
        demolished_timeout=-1.0,
        air_state=AirState.OnGround,
        has_jumped=False,
        has_double_jumped=False,
        has_dodged=False,
        is_supersonic=False,
        last_input=last_in,
        dodge_elapsed=0.0,
        physics=SimpleNamespace(location=_v3(0, -1000, 17), velocity=_v3(0, 500, 0), angular_velocity=_v3(), rotation=_rot(0, 1.57, 0)),
    )
    p1 = SimpleNamespace(
        team=1,
        boost=75.0,
        demolished_timeout=-1.0,
        air_state=AirState.InAir,
        has_jumped=True,
        has_double_jumped=False,
        has_dodged=False,
        is_supersonic=True,
        last_input=last_in,
        dodge_elapsed=0.3,
        physics=SimpleNamespace(location=_v3(200, 1200, 400), velocity=_v3(0, -1000, 100), angular_velocity=_v3(), rotation=_rot(0, -1.57, 0)),
    )
    pads = [SimpleNamespace(is_active=True, timer=0.0) for _ in range(34)]
    return SimpleNamespace(match_info=SimpleNamespace(frame_num=10), balls=[ball], players=[p0, p1], boost_pads=pads)


def test_rlbot_packet_matches_training_obs_dim(tmp_path):
    cfg = load_config()
    env = build_rlgym_env(cfg, forced_stage=1, use_mock_sim=True)
    train_obs = env.reset()[0]
    env.close()

    packet = _make_fake_packet()
    gs = packet_to_game_state(packet)
    obs_builder = build_obs_builder(cfg)
    bot_obs = obs_builder._build_obs(0, gs, {})

    assert bot_obs.shape == train_obs.shape
    assert np.all(np.isfinite(bot_obs))

    # Save a checkpoint and verify PolicyRunner + controller mapping
    n_actions = len(get_lookup_table())
    policy = DiscreteFF(bot_obs.shape[0], n_actions, (64, 64), device="cpu")
    ckpt_dir = tmp_path / "1000"
    ckpt_dir.mkdir()
    torch.save(policy.state_dict(), ckpt_dir / "PPO_POLICY.pt")
    (ckpt_dir / "BOOK_KEEPING_VARS.json").write_text(json.dumps({"cumulative_timesteps": 1000}), encoding="utf-8")

    runner = PolicyRunner(CheckpointInfo(ckpt_dir, 1000, ckpt_dir / "PPO_POLICY.pt", {"cumulative_timesteps": 1000}))
    act_idx = runner.act(bot_obs)
    assert 0 <= act_idx < n_actions
    ctrl = action_vector_to_controller(get_lookup_table()[act_idx])
    assert -1.0 <= ctrl.throttle <= 1.0
    assert isinstance(ctrl.jump, bool)
