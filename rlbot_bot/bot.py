"""
RLBot v5 Python bot that loads the latest trained rlgym-ppo checkpoint,
converts rlbot.flat.GamePacket -> RLGym v2 GameState, builds the exact
same DefaultObs observation, and outputs ControllerState at tick_skip=8.

For OFFLINE RLBot matches only.
"""
from __future__ import annotations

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

from src.checkpoint_utils import CheckpointInfo, PolicyRunner, find_latest_checkpoint
from src.gigalearn_inference import (
    GigaLearnPolicyRunner,
    build_rlgc_default_obs,
    get_rlgc_action_mask,
)
from src.config import load_config, resolve_project_path
from src.obs_action import build_obs_builder, get_lookup_table

try:
    from scripted_kickoff import SpeedflipKickoff, obs_from_rlbot_packet, scripted_kickoff_enabled
except ImportError:  # package-style import
    from rlbot_bot.scripted_kickoff import SpeedflipKickoff, obs_from_rlbot_packet, scripted_kickoff_enabled


TICK_TIME = 1.0 / 120.0
JUMP_GROUND_TICKS = 6
MIN_BOOST_TIME = 0.1
POWERSLIDE_RISE_RATE = 5.0
POWERSLIDE_FALL_RATE = 2.0


def _vec3(v: Any) -> np.ndarray:
    return np.array([float(v.x), float(v.y), float(v.z)], dtype=np.float32)


def _set_rotation_from_rlbot(phys: PhysicsObject, rotation: Any) -> None:
    """RLBot pitch/yaw/roll use Rocket League's convention, not a standard quaternion."""
    from rlgym.rocket_league.math import euler_to_rotation

    pyr = np.array(
        [float(rotation.pitch), float(rotation.yaw), float(rotation.roll)],
        dtype=np.float32,
    )
    phys.rotation_mtx = euler_to_rotation(pyr)


def rlbot_pad_order() -> np.ndarray:
    """Map RLBot boost-pad index (sorted by Y, then X) to RLGym BOOST_LOCATIONS index."""
    locs = np.asarray(common_values.BOOST_LOCATIONS, dtype=np.float32)
    order = sorted(range(len(locs)), key=lambda i: (float(locs[i, 1]), float(locs[i, 0])))
    return np.asarray(order, dtype=np.int32)


class PacketConverter:
    """Convert RLBot v5 packets into the GameState training's DefaultObs expects.

    Stateful fields (jump time, boost time, handbrake ramp, air time) follow the
    official rlgym-compat conversion so orange-side inversion and car flags match.
    """

    def __init__(self) -> None:
        self.pad_order = rlbot_pad_order()
        self._cars: Dict[int, Dict[str, Any]] = {}

    def convert(self, packet: GamePacket) -> GameState:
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
            _set_rotation_from_rlbot(ball, bp.rotation)
        else:
            ball.position = np.array([0.0, 0.0, 93.15], dtype=np.float32)
            ball.linear_velocity = np.zeros(3, dtype=np.float32)
            ball.angular_velocity = np.zeros(3, dtype=np.float32)
            ball.euler_angles = np.zeros(3, dtype=np.float32)
        gs.ball = ball

        timers = np.zeros(len(common_values.BOOST_LOCATIONS), dtype=np.float32)
        n_pads = min(len(packet.boost_pads), len(self.pad_order))
        for rlbot_idx in range(n_pads):
            pad = packet.boost_pads[rlbot_idx]
            timers[int(self.pad_order[rlbot_idx])] = 0.0 if pad.is_active else float(pad.timer)
        gs.boost_pad_timers = timers

        frame = int(getattr(packet.match_info, "frame_num", 0))
        cars: Dict[int, Car] = {}
        seen = set()
        for idx, p in enumerate(packet.players):
            seen.add(idx)
            cars[idx] = self._convert_car(idx, p, frame)
        for idx in list(self._cars):
            if idx not in seen:
                del self._cars[idx]
        gs.cars = cars
        return gs

    def _convert_car(self, idx: int, p: Any, frame: int) -> Car:
        prev = self._cars.get(idx)
        first = prev is None
        if first:
            prev = {
                "frame": frame,
                "jump_time": 0.0,
                "boost_active_time": 0.0,
                "handbrake": 0.0,
                "prev_air": int(p.air_state),
                "is_jumping": False,
            }
        ticks_elapsed = 0 if first else max(0, frame - int(prev["frame"]))
        time_elapsed = TICK_TIME * ticks_elapsed

        c = Car()
        c.team_num = int(p.team)
        c.hitbox_type = common_values.OCTANE
        c.ball_touches = 0
        c.bump_victim_id = None
        demo = float(p.demolished_timeout)
        c.demo_respawn_timer = 0.0 if demo < 0 else demo
        c.boost_amount = float(p.boost)
        c.supersonic_time = 0.1 if bool(p.is_supersonic) else 0.0

        last = p.last_input
        jump_held = bool(last.jump) if last is not None else False
        boost_held = bool(last.boost) if last is not None else False
        handbrake_held = bool(last.handbrake) if last is not None else False
        c.is_holding_jump = jump_held

        boost_active_time = float(prev["boost_active_time"])
        if not first:
            if boost_active_time > 0:
                if (not boost_held) and boost_active_time >= MIN_BOOST_TIME:
                    boost_active_time = 0.0
                else:
                    boost_active_time += time_elapsed
            elif boost_held:
                boost_active_time = time_elapsed
        c.boost_active_time = boost_active_time

        handbrake = float(prev["handbrake"])
        if not first:
            if handbrake_held:
                handbrake += POWERSLIDE_RISE_RATE * time_elapsed
            else:
                handbrake -= POWERSLIDE_FALL_RATE * time_elapsed
            handbrake = min(1.0, max(0.0, handbrake))
        c.handbrake = handbrake

        c.has_jumped = bool(p.has_jumped)
        c.has_double_jumped = bool(p.has_double_jumped)
        c.has_flipped = bool(p.has_dodged)
        c.flip_time = float(max(0.0, p.dodge_elapsed))

        jump_time = float(prev["jump_time"])
        is_jumping_prev = bool(prev["is_jumping"])
        if not first and (c.has_jumped or is_jumping_prev):
            jump_time += time_elapsed

        air = p.air_state
        if air == AirState.OnGround:
            c.on_ground = True
            c.is_jumping = False
            air_time = 0.0
        elif air == AirState.Jumping:
            if int(prev["prev_air"]) == int(AirState.OnGround):
                jump_time = 0.0
            c.on_ground = jump_time <= JUMP_GROUND_TICKS * TICK_TIME
            c.is_jumping = True
            air_time = 0.0
        else:
            c.on_ground = False
            c.is_jumping = False
            air_time = 0.0

        dodge_timeout = float(getattr(p, "dodge_timeout", -1.0))
        if air != AirState.OnGround and air != AirState.Jumping:
            if dodge_timeout != -1:
                air_time = float(common_values.DOUBLEJUMP_MAX_DELAY) - dodge_timeout
            else:
                air_time = 0.0
        if not c.has_jumped or c.is_jumping:
            air_time = 0.0
        c.air_time_since_jump = float(max(0.0, air_time))
        c.jump_time = jump_time

        # is_flipping is derived from has_flipped and flip_time; do not assign it.
        phys = PhysicsObject()
        phys.position = _vec3(p.physics.location)
        phys.linear_velocity = _vec3(p.physics.velocity)
        phys.angular_velocity = _vec3(p.physics.angular_velocity)
        _set_rotation_from_rlbot(phys, p.physics.rotation)
        c.physics = phys

        self._cars[idx] = {
            "frame": frame,
            "jump_time": jump_time,
            "boost_active_time": boost_active_time,
            "handbrake": handbrake,
            "prev_air": int(air),
            "is_jumping": bool(c.is_jumping),
        }
        return c


_DEFAULT_CONVERTER = PacketConverter()


def packet_to_game_state(packet: GamePacket, converter: Optional[PacketConverter] = None) -> GameState:
    """Convert an RLBot v5 GamePacket into an RLGym v2 GameState."""
    return (converter or _DEFAULT_CONVERTER).convert(packet)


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
        self.checkpoints_cpp_dir = resolve_project_path(
            self.cfg.get("paths", {}).get("checkpoints_cpp_dir", "checkpoints_cpp")
        )
        self.prev_action_vec = np.zeros(8, dtype=np.float32)

        self.runner: Optional[PolicyRunner] = None
        self.loaded_ckpt_path: Optional[Path] = None
        self.last_reload_check = 0.0
        self.ticks = self.tick_skip
        self.last_action_frame: Optional[int] = None
        self.converter = PacketConverter()
        self.current_controls = ControllerState()
        self.kickoff_script = None
        if scripted_kickoff_enabled(str(Path(__file__).resolve().parent / "kickoff.ini")):
            self.kickoff_script = SpeedflipKickoff()
            print("[Fleu Bot] Scripted speed flip kickoff: ON (set scripted_kickoff = false in rlbot_bot/kickoff.ini to disable)")
        else:
            print("[Fleu Bot] Scripted speed flip kickoff: OFF")
        self._maybe_load_latest_checkpoint(force=True)

    def _resolve_pinned_checkpoint(self) -> Optional[CheckpointInfo]:
        pin_file = PROJECT_ROOT / "play_checkpoint.txt"
        if not pin_file.exists():
            return None
        try:
            raw = pin_file.read_text(encoding="utf-8").strip().splitlines()
            target = next((line.strip() for line in raw if line.strip() and not line.strip().startswith("#")), "")
        except Exception:
            return None
        if not target:
            return None
        candidates = [
            self.checkpoints_cpp_dir / target,
            self.checkpoints_dir / target,
            PROJECT_ROOT / target,
            Path(target),
        ]
        for cand in candidates:
            if cand.is_dir() and (cand / "POLICY.lt").exists():
                try:
                    ts = int(cand.name)
                except ValueError:
                    ts = 0
                return CheckpointInfo(path=cand, timesteps=ts, policy_path=cand / "POLICY.lt", bookkeeping={}, backend="gigalearncpp")
            if cand.is_dir() and (cand / "PPO_POLICY.pt").exists():
                try:
                    ts = int(cand.name)
                except ValueError:
                    ts = 0
                return CheckpointInfo(path=cand, timesteps=ts, policy_path=cand / "PPO_POLICY.pt", bookkeeping={}, backend="rlgym_ppo")
        print(f"[FreestyleRL] Pinned checkpoint '{target}' not found; falling back to newest.")
        return None

    def _maybe_load_latest_checkpoint(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self.last_reload_check) < self.reload_interval:
            return
        self.last_reload_check = now
        latest = self._resolve_pinned_checkpoint() or find_latest_checkpoint(self.checkpoints_cpp_dir) or find_latest_checkpoint(self.checkpoints_dir)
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
            if latest.backend == "gigalearncpp":
                self.runner = GigaLearnPolicyRunner(latest.path, device="cpu", deterministic=self.deterministic)
            else:
                self.runner = PolicyRunner(latest, device="cpu", deterministic=self.deterministic)
            self.loaded_ckpt_path = latest.path
            print(f"[FreestyleRL] Loaded checkpoint: {latest.path} ({latest.timesteps:,} steps)")
        except Exception as exc:
            print(f"[FreestyleRL] Failed to load checkpoint {latest.path}: {exc}")

    def get_output(self, packet: GamePacket) -> ControllerState:
        self._maybe_load_latest_checkpoint(force=False)

        if self.runner is None or len(packet.balls) == 0 or self.index >= len(packet.players):
            return ControllerState()

        frame = int(getattr(packet.match_info, "frame_num", 0))

        # Hard-coded speed flip kickoff runs every physics tick, before the policy.
        if getattr(self, "kickoff_script", None) is not None:
            try:
                ko_obs = obs_from_rlbot_packet(packet, self.index)
                ko_ctrl = self.kickoff_script.step(ko_obs) if ko_obs is not None else None
            except Exception as exc:
                ko_ctrl = None
                if not getattr(self, "_kickoff_error_logged", False):
                    print(f"[Fleu Bot] Scripted kickoff error, using policy: {exc}")
                    self._kickoff_error_logged = True
            if ko_ctrl is not None:
                self.current_controls = ControllerState(
                    throttle=float(ko_ctrl.throttle),
                    steer=float(ko_ctrl.steer),
                    pitch=float(ko_ctrl.pitch),
                    yaw=float(ko_ctrl.yaw),
                    roll=float(ko_ctrl.roll),
                    jump=bool(ko_ctrl.jump),
                    boost=bool(ko_ctrl.boost),
                    handbrake=bool(ko_ctrl.handbrake),
                )
                self.prev_action_vec = np.array(
                    [ko_ctrl.throttle, ko_ctrl.steer, ko_ctrl.pitch, ko_ctrl.yaw, ko_ctrl.roll,
                     1.0 if ko_ctrl.jump else 0.0, 1.0 if ko_ctrl.boost else 0.0, 1.0 if ko_ctrl.handbrake else 0.0],
                    dtype=np.float32,
                )
                # Let the policy act immediately once the kickoff script releases.
                self.last_action_frame = None
                return self.current_controls

        if self.last_action_frame is not None:
            elapsed = frame - self.last_action_frame
            if 0 <= elapsed < self.tick_skip:
                return self.current_controls
        self.last_action_frame = frame

        gs = packet_to_game_state(packet, self.converter)
        if isinstance(self.runner, GigaLearnPolicyRunner):
            obs = build_rlgc_default_obs(self.index, gs, prev_action=self.prev_action_vec)
            if obs.shape[0] != self.runner.obs_dim:
                fixed = np.zeros(self.runner.obs_dim, dtype=np.float32)
                n = min(obs.shape[0], self.runner.obs_dim)
                fixed[:n] = obs[:n]
                obs = fixed
            mask = get_rlgc_action_mask(gs.cars[self.index], self.runner.action_masks)
            action_idx = self.runner.act(obs, action_mask=mask)
            action_vec = self.runner.lookup_table[action_idx]
            self.prev_action_vec = np.asarray(action_vec, dtype=np.float32).copy()
        else:
            obs = self.obs_builder._build_obs(self.index, gs, {})
            if obs.shape[0] != self.runner.obs_dim:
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
