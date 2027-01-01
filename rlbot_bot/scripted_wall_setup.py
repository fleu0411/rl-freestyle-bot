"""Hard-coded wall-roll freestyle setup for RLBot v5 (Python twin of ScriptedWallSetup.h).

Drives behind a ground ball, rolls it smoothly up the nearest side wall so it
pops off into a reachable mid-air spot, jumps off the wall after it, and hands
control over to the learned RL freestyle policy.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

SIDE_WALL_X = 4096.0
PI = math.pi


def _wrap(a: float) -> float:
    while a > PI:
        a -= 2.0 * PI
    while a < -PI:
        a += 2.0 * PI
    return a


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def read_wall_setup_enabled(ini_path: Path) -> bool:
    env = os.environ.get("FLEU_SCRIPTED_WALL_SETUP", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on"):
        return True
    if not ini_path.exists():
        return True
    try:
        for line in ini_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = [p.strip().lower() for p in s.split("=", 1)]
            if k == "scripted_wall_setup":
                return v not in ("0", "false", "no", "off")
    except Exception:
        pass
    return True


@dataclass
class WallSetupControls:
    throttle: float = 0.0
    steer: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    jump: bool = False
    boost: bool = False
    handbrake: bool = False


class WallSetupController:
    IDLE = 0
    APPROACH = 1
    ROLL_TO_WALL = 2
    CLIMB_WALL = 3
    POP_JUMP = 4
    DONE = 5

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.state = self.IDLE
        self.side = 1.0
        self.active_ticks = 0
        self.jump_ticks = 0
        self.ground_reset_ticks = 0

    def reset(self) -> None:
        self.state = self.IDLE
        self.active_ticks = 0
        self.jump_ticks = 0
        self.ground_reset_ticks = 0

    def step(
        self,
        ball_pos: tuple[float, float, float],
        ball_vel: tuple[float, float, float],
        car_pos: tuple[float, float, float],
        car_vel: tuple[float, float, float],
        car_fwd: tuple[float, float, float],
        car_up: tuple[float, float, float],
        car_right: tuple[float, float, float],
        on_ground: bool,
        team: int = 0,
    ) -> WallSetupControls | None:
        """Return WallSetupControls while active, or None when RL policy should drive."""
        if not self.enabled:
            return None

        sgn = -1.0 if team == 1 else 1.0
        bx, by, bz = sgn * ball_pos[0], sgn * ball_pos[1], ball_pos[2]
        bvx, bvy, bvz = sgn * ball_vel[0], sgn * ball_vel[1], ball_vel[2]
        cx, cy, cz = sgn * car_pos[0], sgn * car_pos[1], car_pos[2]
        cvx, cvy, cvz = sgn * car_vel[0], sgn * car_vel[1], car_vel[2]
        fx, fy, fz = sgn * car_fwd[0], sgn * car_fwd[1], car_fwd[2]
        ux, uy, uz = sgn * car_up[0], sgn * car_up[1], car_up[2]
        rx, ry, rz = sgn * car_right[0], sgn * car_right[1], car_right[2]

        car_speed = math.sqrt(cvx * cvx + cvy * cvy + cvz * cvz)
        dxb, dyb, dzb = bx - cx, by - cy, bz - cz
        dist_ball = math.sqrt(dxb * dxb + dyb * dyb + dzb * dzb)

        if self.state == self.DONE:
            if bz < 180.0 and abs(bvz) < 200.0 and on_ground and cz < 60.0:
                self.ground_reset_ticks += 1
                if self.ground_reset_ticks >= 96:
                    self.reset()
            else:
                self.ground_reset_ticks = 0
            return None

        if self.state == self.IDLE:
            if bz < 240.0 and abs(bvz) < 350.0 and on_ground and cz < 80.0:
                if abs(bx) > 250.0:
                    self.side = 1.0 if bx >= 0.0 else -1.0
                else:
                    self.side = 1.0 if bvx >= 0.0 else -1.0
                self.state = self.APPROACH
                self.active_ticks = 0
                self.jump_ticks = 0
            else:
                return None

        self.active_ticks += 1
        if self.active_ticks > 720:
            self.state = self.DONE
            return None

        if self.state != self.POP_JUMP and bz > 520.0 and abs(bx) < 3880.0 and (not on_ground) and cz > 320.0:
            self.state = self.DONE
            return None

        out = WallSetupControls()

        def steer_ground(tx: float, ty: float, target_speed: float, allow_boost: bool) -> None:
            want_yaw = math.atan2(ty - cy, tx - cx)
            car_yaw = math.atan2(fy, fx)
            err = _wrap(want_yaw - car_yaw)
            out.steer = _clamp(2.8 * err, -1.0, 1.0)
            out.handbrake = abs(err) > 1.35 and car_speed > 500.0
            if car_speed < target_speed - 80.0:
                out.throttle = 1.0
                out.boost = allow_boost and abs(err) < 0.35 and car_speed < target_speed - 180.0
            elif car_speed > target_speed + 160.0:
                out.throttle = -0.35
                out.boost = False
            else:
                out.throttle = 0.65
                out.boost = False

        wall_x = self.side * SIDE_WALL_X
        wall_y = _clamp(by + 750.0, -2600.0, 3400.0)
        px, py = wall_x - bx, wall_y - by
        plen = math.hypot(px, py)
        if plen < 1e-3:
            px, py = self.side, 0.4
            plen = math.hypot(px, py)
        px /= plen
        py /= plen

        if self.state == self.APPROACH:
            if self.side * bx > 3500.0 and (bz > 200.0 or bvz > 180.0):
                self.state = self.CLIMB_WALL
            else:
                behind_x = _clamp(bx - px * 320.0, -3850.0, 3850.0)
                behind_y = _clamp(by - py * 320.0, -4700.0, 4700.0)
                tbx, tby = bx - cx, by - cy
                tblen = math.hypot(tbx, tby)
                align = ((tbx * px + tby * py) / tblen) if tblen > 1e-3 else 0.0
                side_off = abs((cx - bx) * (-py) + (cy - by) * px)
                if align > 0.80 and side_off < 200.0 and tblen < 950.0:
                    self.state = self.ROLL_TO_WALL
                else:
                    tx, ty = behind_x, behind_y
                    if align < 0.2 and tblen < 600.0:
                        tx = bx - self.side * 420.0
                        ty = by - 350.0
                    steer_ground(tx, ty, 1350.0, True)
                    return out

        if self.state == self.ROLL_TO_WALL:
            if self.side * bx > 3450.0 and (bz > 180.0 or bvz > 120.0 or self.side * bvx > 350.0):
                self.state = self.CLIMB_WALL
            else:
                lead_t = _clamp(dist_ball / 1800.0, 0.03, 0.25)
                bpx = bx + bvx * lead_t
                bpy = by + bvy * lead_t
                tx = bpx - px * 65.0
                ty = bpy - py * 65.0
                desired = 1020.0 if (self.side * bx > 2600.0) else 1120.0
                steer_ground(tx, ty, desired, dist_ball > 400.0)
                return out

        if self.state == self.CLIMB_WALL:
            car_on_side_wall = abs(cx) > 3820.0 and abs(ux) > 0.55
            bpx = bx + bvx * 0.12
            bpy = by + bvy * 0.12
            bpz = bz + bvz * 0.12 - 0.5 * 650.0 * 0.12 * 0.12
            ball_popped = bz > 420.0 and (self.side * bx < 3970.0 or (self.side * bvx < -80.0 and bz > 380.0))
            car_ready = car_on_side_wall and cz > 320.0 and dist_ball < 620.0
            close_tap = car_on_side_wall and cz > 420.0 and dist_ball < 320.0 and bz > 460.0
            if (car_ready and ball_popped) or close_tap or (car_on_side_wall and cz > 750.0 and dist_ball < 700.0):
                self.state = self.POP_JUMP
                self.jump_ticks = 0
            else:
                if car_on_side_wall:
                    vx, vy, vz = wall_x - cx, (bpy - 40.0) - cy, _clamp(bpz - 60.0, 200.0, 1600.0) - cz
                    fwd_dot = vx * fx + vy * fy + vz * fz
                    right_dot = vx * rx + vy * ry + vz * rz
                    ang = math.atan2(right_dot, max(1.0, fwd_dot))
                    out.steer = _clamp(2.4 * ang, -1.0, 1.0)
                    want_spd = _clamp(math.sqrt(bvx * bvx + bvy * bvy + bvz * bvz) + 120.0, 750.0, 1180.0)
                    out.throttle = 1.0 if car_speed < want_spd else 0.45
                    out.boost = car_speed < want_spd - 220.0 and abs(ang) < 0.35
                else:
                    steer_ground(wall_x, _clamp(bpy - 120.0, -3500.0, 3800.0), 1080.0, dist_ball > 450.0)
                return out

        if self.state == self.POP_JUMP:
            self.jump_ticks += 1
            out.jump = self.jump_ticks <= 10
            out.throttle = 1.0
            dlen = max(1.0, dist_ball)
            dx, dy, dz = dxb / dlen, dyb / dlen, dzb / dlen
            local_right = dx * rx + dy * ry + dz * rz
            local_up = dx * ux + dy * uy + dz * uz
            out.yaw = _clamp(2.5 * local_right, -1.0, 1.0)
            out.pitch = _clamp(-2.0 * local_up, -1.0, 1.0)
            out.roll = _clamp(self.side * 0.7, -1.0, 1.0)
            out.boost = self.jump_ticks >= 6 and dist_ball > 220.0
            if self.jump_ticks >= 14:
                self.state = self.DONE
                return None
            return out

        return None
