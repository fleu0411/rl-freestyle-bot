"""
RLBot v5 Python bot that loads the latest trained rlgym-ppo checkpoint,
converts rlbot.flat.GamePacket -> RLGym v2 GameState, builds the exact
same DefaultObs observation, and outputs ControllerState at tick_skip=8.

For OFFLINE RLBot matches only.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from rlbot.flat import AirState, ControllerState, GamePacket
from rlbot.managers import Bot
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import Car, GameConfig, GameState, PhysicsObject

# Ensure project root is importable when RLBot runs from rlbot_bot/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpoint_utils import PolicyRunner, find_latest_checkpoint
from src.config import load_config, resolve_project_path
from src.obs_action import build_obs_builder, get_lookup_table


def euler_to_quat(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Convert RLBot Rotator (pitch, yaw, roll in radians) to quaternion [w, x, y, z]."""
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([w, x, y, z], dtype=np.float32)


def _vec3(v: Any) -> np.ndarray:
    return np.array([float(v.x), float(v.y), float(v.z)], dtype=np.float32)


def packet_to_game_state(packet: GamePacket) -> GameState:
    """Convert an RLBot v5 GamePacket into an RLGym v2 GameState."""
    gs = GameState()
    gs.tick_count = int(getattr(packet.match_info, "frame_num", 0))
    gs.goal_scored = False
    gs.config = GameConfig()

    ball = PhysicsObject()
    if len(packet.balls) > 0:
        bp = packet.balls[0].physics
        ball.position = _vec3(bp.location)
        ball.linear_velocity = _vec3(bp.velocity)
        ball.angular_velocity = _vec3(bp.angular_velocity)
        ball.quaternion = euler_to_quat(float(bp.rotation.pitch), float(bp.rotation.yaw), float(bp.rotation.roll))
    else:
        ball.position = np.array([0.0, 0.0, 93.15], dtype=np.float32)
        ball.linear_velocity = np.zeros(3, dtype=np.float32)
        ball.angular_velocity = np.zeros(3, dtype=np.float32)
        ball.quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    gs.ball = ball

    # Boost pad timers (34 standard Soccar pads)
    timers = np.zeros(len(common_values.BOOST_LOCATIONS), dtype=np.float32)
    n_pads = min(len(packet.boost_pads), len(common_values.BOOST_LOCATIONS))
    for i in range(n_pads):
        pad = packet.boost_pads[i]
        timers[i] = 0.0 if pad.is_active else float(pad.timer)
    gs.boost_pad_timers = timers

    cars: Dict[int, Car] = {}
    for idx, p in enumerate(packet.players):
        c = Car()
        c.team_num = int(p.team)
        c.hitbox_type = common_values.OCTANE
        c.ball_touches = 0
        c.bump_victim_id = None
        c.boost_amount = float(p.boost)
        c.demo_respawn_timer = float(max(0.0, p.demolished_timeout))
        c.on_ground = (p.air_state == AirState.OnGround)
        c.is_jumping = (p.air_state == AirState.Jumping)
        c.has_jumped = bool(p.has_jumped)
        c.has_double_jumped = bool(p.has_double_jumped)
        c.has_flipped = bool(p.has_dodged)
        c.supersonic_time = 0.1 if bool(p.is_supersonic) else 0.0
        c.is_holding_jump = bool(p.last_input.jump) if p.last_input is not None else False
        c.handbrake = 1.0 if (p.last_input is not None and p.last_input.handbrake) else 0.0
        c.boost_active_time = 0.1 if (p.last_input is not None and p.last_input.boost) else 0.0
        c.air_time_since_jump = float(max(0.0, p.dodge_elapsed))
        c.jump_time = 0.0
        is_dodging = (p.air_state == AirState.Dodging)
        c.flip_time = float(max(0.0, p.dodge_elapsed)) if is_dodging else 0.0
        c.is_flipping = is_dodging
        c.wheels_with_contact = (c.on_ground,) * 4

        phys = PhysicsObject()
        phys.position = _vec3(p.physics.location)
        phys.linear_velocity = _vec3(p.physics.velocity)
        phys.angular_velocity = _vec3(p.physics.angular_velocity)
        phys.quaternion = euler_to_quat(
            float(p.physics.rotation.pitch),
            float(p.physics.rotation.yaw),
            float(p.physics.rotation.roll),
        )
        c.physics = phys
        cars[idx] = c

    gs.cars = cars
    return gs


def action_vector_to_controller(action_vec: np.ndarray) -> ControllerState:
    """Map an 8-element RLGym LookupTableAction row to an RLBot v5 ControllerState."""
    a = np.asarray(action_vec, dtype=np.float32).flatten()
    return ControllerState(
        throttle=float(a[0]),
        steer=float(a[1]),
        pitch=float(a[2]),
        yaw=float(a[3]),
        roll=float(a[4]),
        jump=bool(a[5] > 0.5),
        boost=bool(a[6] > 0.5),
        handbrake=bool(a[7] > 0.5),
    )


class FreestyleRLBot(Bot):
    """RLBot v5 agent powered by the latest trained PPO checkpoint."""

    def initialize(self) -> None:
        self.cfg = load_config()
        self.obs_builder = build_obs_builder(self.cfg)
        self.lookup_table = get_lookup_table()
        self.tick_skip = int(self.cfg.get("environment", {}).get("action_repeat", 8))
        self.deterministic = bool(self.cfg.get("rlbot", {}).get("deterministic", True))
        self.reload_interval = float(self.cfg.get("rlbot", {}).get("auto_reload_seconds", 60.0))
        self.checkpoints_dir = resolve_project_path(
            self.cfg.get("paths", {}).get("checkpoints_dir", "checkpoints")
        )

        self.runner: Optional[PolicyRunner] = None
        self.loaded_ckpt_path: Optional[Path] = None
        self.last_reload_check = 0.0
        self.ticks = self.tick_skip
        self.current_controls = ControllerState()
        self._maybe_load_latest_checkpoint(force=True)

    def _maybe_load_latest_checkpoint(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self.last_reload_check) < self.reload_interval:
            return
        self.last_reload_check = now
        latest = find_latest_checkpoint(self.checkpoints_dir)
        if latest is None:
            if force:
                print(
                    "[FreestyleRL] No trained checkpoint found in checkpoints/ yet. "
                    "Start training first! Bot will stay idle until a checkpoint is saved."
                )
            return
        if self.loaded_ckpt_path == latest.path:
            return
        try:
            self.runner = PolicyRunner(latest, device="cpu", deterministic=self.deterministic)
            self.loaded_ckpt_path = latest.path
            print(f"[FreestyleRL] Loaded checkpoint: {latest.path} ({latest.timesteps:,} steps)")
        except Exception as exc:
            print(f"[FreestyleRL] Failed to load checkpoint {latest.path}: {exc}")

    def get_output(self, packet: GamePacket) -> ControllerState:
        self._maybe_load_latest_checkpoint(force=False)

        if self.runner is None or len(packet.balls) == 0 or self.index >= len(packet.players):
            return ControllerState()

        self.ticks += 1
        if self.ticks < self.tick_skip:
            return self.current_controls
        self.ticks = 0

        gs = packet_to_game_state(packet)
        obs = self.obs_builder._build_obs(self.index, gs, {})
        if obs.shape[0] != self.runner.obs_dim:
            # Pad or trim gracefully if playing a different team size than trained on
            fixed = np.zeros(self.runner.obs_dim, dtype=np.float32)
            n = min(obs.shape[0], self.runner.obs_dim)
            fixed[:n] = obs[:n]
            obs = fixed

        action_idx = self.runner.act(obs)
        action_vec = self.lookup_table[action_idx]
        self.current_controls = action_vector_to_controller(action_vec)
        return self.current_controls


if __name__ == "__main__":
    cfg = load_config()
    agent_id = str(cfg.get("rlbot", {}).get("agent_id", "fleu0411/rl-freestyle-bot"))
    FreestyleRLBot(agent_id).run()
