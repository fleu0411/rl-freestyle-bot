"""Hard-coded speed flip kickoff for Fleu Bot.

Self-contained (standard library only) so it can run inside the RLBot v5
process, in a simulator harness, or be mirrored by the C++ trainer version.

Per physics tick (120 Hz) call ``SpeedflipKickoff.step(obs)``. It returns a
``Controls`` while the script owns the car, or ``None`` when the learned policy
should drive.

Sequence: boost the whole way, a short steer to set the angle, first jump,
short release, diagonal dodge (pitch forward + yaw to one side), immediate
flip cancel (pitch back), air roll in the dodge direction so the car rolls
all the way around and lands on its wheels, then boost and steer into the
ball with a small lateral offset so the ball goes to the opponent's half.

Both teams are handled by mirroring orange into the blue frame (rotate the
field 180 degrees). Controls are car-relative, so they come back unchanged.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional

TICK = 1.0 / 120.0

# Blue-frame 1v1 kickoff spawns (RocketSim / Rocket League values).
SPAWNS = {
    "diag_left": (-2048.0, -2560.0),
    "diag_right": (2048.0, -2560.0),
    "off_left": (-256.0, -3840.0),
    "off_right": (256.0, -3840.0),
    "back": (0.0, -4608.0),
}


@dataclass
class Controls:
    throttle: float = 1.0
    steer: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    jump: bool = False
    boost: bool = True
    handbrake: bool = False


@dataclass
class KickoffObs:
    ball_pos: tuple
    ball_vel: tuple
    car_pos: tuple
    car_vel: tuple
    car_forward: tuple
    car_up: tuple
    car_right: tuple
    on_ground: bool
    team: int  # 0 = blue, 1 = orange
    phase: Optional[str] = None  # "countdown", "kickoff", "active", ... or None if unknown
    frame: Optional[int] = None


def rotation_axes(pitch: float, yaw: float, roll: float):
    """Forward, right and up unit vectors from Rocket League rotator angles (radians)."""
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    forward = (cp * cy, cp * sy, sp)
    right = (cy * sp * sr - cr * sy, sy * sp * sr + cr * cy, -cp * sr)
    up = (-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr)
    return forward, right, up


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def classify_spawn(x: float, y: float) -> Optional[str]:
    best, best_d = None, 1e9
    for name, (sx, sy) in SPAWNS.items():
        d = math.hypot(x - sx, y - sy)
        if d < best_d:
            best, best_d = name, d
    return best if best_d < 400.0 else None


# Tuned in RocketSim (scripts/kickoff_sim.py). Times are seconds from the first
# tick the car can move. side: +1 = dodge toward the car's right, -1 = left.
# steer/steer_time: ground steer held at the start to set the approach angle.
# aim_offset: lateral target offset on the ball (blue-frame x, uu).
DEFAULT_PARAMS = {
    "diag_left":  dict(steer=-0.25, steer_time=0.30, jump_at=0.35, side=+1, aim_offset=40.0),
    "diag_right": dict(steer=+0.25, steer_time=0.30, jump_at=0.35, side=-1, aim_offset=-40.0),
    "off_left":   dict(steer=+0.25, steer_time=0.30, jump_at=0.35, side=-1, aim_offset=0.0),
    "off_right":  dict(steer=-0.25, steer_time=0.30, jump_at=0.35, side=+1, aim_offset=0.0),
    "back":       dict(steer=+0.25, steer_time=0.40, jump_at=0.40, side=-1, aim_offset=0.0),
}

JUMP_HOLD = 0.05
JUMP_RELEASE = 0.025
DODGE_HOLD = TICK
AIR_ROLL_TIME = 0.75
TIMEOUT = 2.5


class SpeedflipKickoff:
    def __init__(self, params: Optional[dict] = None, timeout: float = TIMEOUT):
        self.params = {k: dict(v) for k, v in DEFAULT_PARAMS.items()}
        if params:
            for k, v in params.items():
                self.params.setdefault(k, {}).update(v)
        self.timeout = timeout
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.finished = False
        self.armed = False
        self.tick = 0
        self.spawn: Optional[str] = None
        self.reason = ""
        self.last_frame: Optional[int] = None
        self.last_out: Optional[Controls] = None
        self.seen_non_kickoff = True

    @property
    def t(self) -> float:
        return self.tick * TICK

    @staticmethod
    def _mirror(obs: KickoffObs):
        s = -1.0 if int(obs.team) == 1 else 1.0
        m = lambda v: (s * v[0], s * v[1], v[2])
        return (m(obs.ball_pos), m(obs.ball_vel), m(obs.car_pos), m(obs.car_vel),
                m(obs.car_forward), m(obs.car_up), m(obs.car_right))

    @staticmethod
    def _ball_waiting(bp, bv) -> bool:
        return math.hypot(bp[0], bp[1]) < 60.0 and math.hypot(bv[0], bv[1], bv[2]) < 80.0

    def step(self, obs: KickoffObs) -> Optional[Controls]:
        # Same frame delivered twice: repeat the previous answer.
        if obs.frame is not None and obs.frame == self.last_frame:
            return self.last_out
        advance = 1
        if obs.frame is not None and self.last_frame is not None:
            d = obs.frame - self.last_frame
            if 1 <= d <= 16:
                advance = d
        self.last_frame = obs.frame
        out = self._step(obs, advance)
        self.last_out = out
        return out

    def _step(self, obs: KickoffObs, advance: int) -> Optional[Controls]:
        bp, bv, cp, cv, fw, up, rt = self._mirror(obs)
        phase = obs.phase
        waiting = self._ball_waiting(bp, bv)

        if phase == "countdown":
            if waiting:
                self.active = False
                self.finished = False
                self.armed = True
            return None

        if phase in ("active", "goalscored", "replay", "ended", "paused") and not self.active:
            # Not a kickoff. Allow the next kickoff to arm again.
            if not waiting:
                self.finished = False
            return None

        if not self.active:
            if not waiting:
                if not self.finished:
                    pass
                self.finished = False if not waiting else self.finished
                return None
            if self.finished:
                return None
            spawn = classify_spawn(cp[0], cp[1])
            speed = math.hypot(cv[0], cv[1], cv[2])
            if spawn is None:
                return None
            if phase != "kickoff" and not self.armed and speed > 50.0:
                return None
            if phase is None and not self.armed and speed > 50.0:
                return None
            self.active = True
            self.armed = False
            self.tick = 0
            self.spawn = spawn

        # Exit conditions.
        ball_moved = math.hypot(bp[0], bp[1]) > 120.0 or math.hypot(bv[0], bv[1]) > 150.0
        if ball_moved:
            return self._finish("ball touched or moved")
        if self.t >= self.timeout:
            return self._finish("timeout")
        if phase in ("goalscored", "replay", "ended"):
            return self._finish("phase changed")

        ctrl = self._controls(bp, cp, fw, up, obs.on_ground)
        self.tick += advance
        return ctrl

    def _finish(self, reason: str) -> None:
        self.active = False
        self.finished = True
        self.reason = reason
        return None

    def _controls(self, bp, cp, fw, up, on_ground) -> Controls:
        p = self.params[self.spawn]
        t = self.t
        c = Controls()
        side = float(p["side"])

        tx = bp[0] + float(p.get("aim_offset", 0.0))
        desired = math.atan2(bp[1] - cp[1], tx - cp[0])
        heading = math.atan2(fw[1], fw[0])
        err = _wrap(desired - heading)
        steer_to_target = max(-1.0, min(1.0, 3.0 * err))

        jump_at = float(p["jump_at"])
        j1_end = jump_at + JUMP_HOLD
        dodge_at = j1_end + JUMP_RELEASE
        dodge_end = dodge_at + DODGE_HOLD

        if t < jump_at:
            c.steer = float(p["steer"]) if t < float(p["steer_time"]) else steer_to_target
            return c
        if t < j1_end:
            c.jump = True
            return c
        if t < dodge_at:
            return c
        if t < dodge_end:
            c.jump = True
            c.pitch = -1.0
            c.yaw = side
            return c

        # Flip cancel + air roll to complete the rotation and land upright.
        c.pitch = 1.0
        if t < dodge_end + AIR_ROLL_TIME:
            c.roll = side
        if on_ground:
            c.steer = steer_to_target
            c.pitch = 0.0
        return c


def scripted_kickoff_enabled(config_path: Optional[str] = None) -> bool:
    """Env var FLEU_SCRIPTED_KICKOFF wins; otherwise read scripted_kickoff = true/false
    from kickoff.ini next to the bot; default on."""
    env = os.environ.get("FLEU_SCRIPTED_KICKOFF")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "off", "no")
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.split("#", 1)[0].strip()
                    if "=" in line and line.split("=", 1)[0].strip().lower() == "scripted_kickoff":
                        val = line.split("=", 1)[1].strip().lower()
                        return val not in ("0", "false", "off", "no")
        except Exception:
            pass
    return True


def obs_from_rlbot_packet(packet, index: int) -> Optional[KickoffObs]:
    """Build a KickoffObs from an RLBot v5 GamePacket."""
    if len(packet.balls) == 0 or index >= len(packet.players):
        return None
    me = packet.players[index]
    b = packet.balls[0].physics
    p = me.physics
    fw, right, up = rotation_axes(float(p.rotation.pitch), float(p.rotation.yaw), float(p.rotation.roll))
    phase_name = None
    try:
        phase_name = str(packet.match_info.match_phase.name).lower()
    except Exception:
        phase_name = None
    air = me.air_state
    on_ground = int(air) == 0 or str(air).endswith("OnGround")
    return KickoffObs(
        ball_pos=(float(b.location.x), float(b.location.y), float(b.location.z)),
        ball_vel=(float(b.velocity.x), float(b.velocity.y), float(b.velocity.z)),
        car_pos=(float(p.location.x), float(p.location.y), float(p.location.z)),
        car_vel=(float(p.velocity.x), float(p.velocity.y), float(p.velocity.z)),
        car_forward=fw, car_up=up, car_right=right,
        on_ground=on_ground,
        team=int(me.team),
        phase=phase_name,
        frame=int(getattr(packet.match_info, "frame_num", 0)),
    )
