"""Hard-coded wall-roll freestyle setup for RLBot v5 (Python twin of ScriptedWallSetup.h).

Drives behind a ground ball, pushes it quickly up the nearest suitable side, back or corner wall so it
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


@dataclass
class WallTarget:
    nx: float = 1.0
    ny: float = 0.0
    plane: float = SIDE_WALL_X
    x: float = SIDE_WALL_X
    y: float = 0.0
    distance: float = 0.0
    type: int = 0  # 0 side, 1 back, 2 corner


def suitable_wall_point(kind: int, x: float, y: float) -> bool:
    if kind == 0:
        return abs(y) <= 3350.0
    if kind == 1:
        return 1400.0 <= abs(x) <= 2750.0
    return 3200.0 <= abs(x) <= 3800.0


def nearest_wall(x: float, y: float) -> WallTarget:
    """Nearest suitable wall segment, excluding both goal mouths."""
    best = None

    def consider(kind: int, nx: float, ny: float, plane: float, px: float, py: float) -> None:
        nonlocal best
        d = math.hypot(px - x, py - y)
        if best is None or d < best.distance - 0.01:
            best = WallTarget(nx, ny, plane, px, py, d, kind)

    q = 0.70710678
    for sx in (1.0, -1.0):
        consider(0, sx, 0.0, SIDE_WALL_X, sx * SIDE_WALL_X, _clamp(y, -3300.0, 3300.0))
    for sy in (1.0, -1.0):
        for sx in (1.0, -1.0):
            consider(1, 0.0, sy, 5120.0, sx * _clamp(sx * x, 1450.0, 2700.0), sy * 5120.0)
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            excess = sx * x + sy * y - 8064.0
            px = _clamp(sx * x - excess * 0.5, 3250.0, 3750.0)
            consider(2, sx * q, sy * q, 8064.0 * q, sx * px, sy * (8064.0 - px))
    assert best is not None
    return best


def _desired_up(fx: float, fy: float, fz: float, in_x: float, in_y: float) -> tuple[float, float, float]:
    u = (-fx * fz, -fy * fz, 1.0 - fz * fz)
    n = math.sqrt(sum(v * v for v in u))
    if n < 0.15:
        return (-in_x, -in_y, 0.0) if fz >= 0.0 else (in_x, in_y, 0.0)
    return (u[0] / n, u[1] / n, u[2] / n)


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
        self.ball_was_pushed = False
        self.wall = WallTarget()
        self.push_x = 1.0
        self.push_y = 0.0

    def reset(self) -> None:
        self.state = self.IDLE
        self.active_ticks = 0
        self.jump_ticks = 0
        self.ground_reset_ticks = 0
        self.ball_was_pushed = False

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
        boost: float = 100.0,
    ) -> WallSetupControls | None:
        """Return WallSetupControls while active, or None when RL policy should drive."""
        sgn = -1.0 if team == 1 else 1.0
        out = WallSetupControls()
        if not self.enabled:
            return None
        bx = sgn * ball_pos[0]
        by = sgn * ball_pos[1]
        bz = ball_pos[2]
        bvx = sgn * ball_vel[0]
        bvy = sgn * ball_vel[1]
        bvz = ball_vel[2]
        cx = sgn * car_pos[0]
        cy = sgn * car_pos[1]
        cz = car_pos[2]
        cvx = sgn * car_vel[0]
        cvy = sgn * car_vel[1]
        cvz = car_vel[2]
        fx = sgn * car_fwd[0]
        fy = sgn * car_fwd[1]
        fz = car_fwd[2]
        rx = sgn * car_right[0]
        ry = sgn * car_right[1]
        rz = car_right[2]
        ux = sgn * car_up[0]
        uy = sgn * car_up[1]
        uz = car_up[2]
        carSpeed = math.sqrt(cvx * cvx + cvy * cvy + cvz * cvz)
        dxBall = bx - cx
        dyBall = by - cy
        dzBall = bz - cz
        distBall = math.sqrt(dxBall * dxBall + dyBall * dyBall + dzBall * dzBall)
        if self.state == self.DONE:
            if bz < 180.0  and  abs(bvz) < 200.0  and  on_ground  and  cz < 60.0:
                self.ground_reset_ticks += 1
                if self.ground_reset_ticks >= 96:
                    self.reset()
            else:
                self.ground_reset_ticks = 0
            return None
        if self.state == self.IDLE:
            if bz < 240.0  and  abs(bvz) < 350.0  and  on_ground  and  cz < 80.0:
                self.wall = nearest_wall(bx, by)
                self.side = (((1.0 if self.wall.nx > 0.0 else -1.0)) if self.wall.nx != 0.0 else ((1.0 if self.wall.x >= 0.0 else -1.0)))
                self.state = self.APPROACH
                self.active_ticks = 0
                self.jump_ticks = 0
                self.ball_was_pushed = False
            else:
                return None
        self.active_ticks += 1
        if self.active_ticks > 720:
            self.state = self.DONE
            return None
        nx = self.wall.nx
        ny = self.wall.ny
        bWall = self.wall.plane - (bx * nx + by * ny)
        cWall = self.wall.plane - (cx * nx + cy * ny)
        bOut = bvx * nx + bvy * ny
        def steer_ground(tx: float, ty: float, target_speed: float, allow_boost: bool) -> None:
            err = _wrap(math.atan2(ty - cy, tx - cx) - math.atan2(fy, fx))
            out.steer = _clamp(2.8 * err, -1.0, 1.0)
            out.handbrake = abs(err) > 1.35 and carSpeed > 500.0
            if carSpeed < target_speed - 80.0:
                out.throttle = 1.0
                out.boost = allow_boost and abs(err) < 0.35 and carSpeed < target_speed - 180.0
            elif carSpeed > target_speed + 160.0:
                out.throttle = -0.35
                out.boost = False
            else:
                out.throttle = 0.65
                out.boost = False
        tx0 = -ny
        ty0 = nx
        anchorX = bx + nx * bWall
        anchorY = by + ny * bWall
        if self.wall.type == 1:
            tx0 = (1.0 if anchorX >= 0.0 else -1.0)
            ty0 = 0.0
        elif ty0 < 0.0:
            tx0 = -tx0
            ty0 = -ty0
        slant = 0.0
        if not suitable_wall_point(self.wall.type, anchorX + tx0 * 400.0, anchorY + ty0 * 400.0):
            slant = 0.0
        px = nx + tx0 * slant
        py = ny + ty0 * slant
        if self.wall.type == 1  and  abs(bx) < 1400.0:
            px = self.wall.x - bx
            py = self.wall.y - by
        pLen = max(1e-3, math.hypot(px, py))
        px /= pLen
        py /= pLen
        self.push_x = px
        self.push_y = py
        toBallLen = math.hypot(bx - cx, by - cy)
        behind = (bx - cx) * px + (by - cy) * py
        lateralSigned = (cx - bx) * (-py) + (cy - by) * px
        sideOffset = abs(lateralSigned)
        align = (behind / toBallLen if toBallLen > 1e-3 else 0.0)
        if self.state == self.APPROACH:
            if bWall < 600.0  and  (bz > 200.0  or  bvz > 180.0):
                self.state = self.CLIMB_WALL
            elif align > 0.80  and  sideOffset < 180.0  and  toBallLen < 1100.0:
                self.state = self.ROLL_TO_WALL
            else:
                tx = bx - px * 300.0
                ty = by - py * 300.0
                if behind < 80.0  and  toBallLen < 650.0:
                    turn = (1.0 if lateralSigned >= 0.0 else -1.0)
                    tx = bx - px * 80.0 + (-py) * turn * 360.0
                    ty = by - py * 80.0 + px * turn * 360.0
                steer_ground(_clamp(tx, -3850.0, 3850.0), _clamp(ty, -4850.0, 4850.0), 1500.0, True)
                return out
        if self.state == self.ROLL_TO_WALL:
            if (bWall < 650.0  and  (bz > 180.0  or  bvz > 120.0))  or  (bWall < 350.0  and  bOut > 350.0):
                self.state = self.CLIMB_WALL
                self.ball_was_pushed = True
            else:
                leadT = _clamp(distBall / 2400.0, 0.02, 0.20)
                bpx = bx + bvx * leadT
                bpy = by + bvy * leadT
                ballAlong = bvx * px + bvy * py
                if ballAlong > 200.0  and  distBall < 400.0:
                    self.ball_was_pushed = True
                desired = (900.0 if distBall > 1400.0 else ((550.0 if distBall > 1100.0 else 350.0)))
                if self.ball_was_pushed  or  bOut > 650.0:
                    cap = 1500.0
                    desired = _clamp(ballAlong + _clamp((distBall - 100.0) * 2.0, 150.0, 650.0), 800.0, cap)
                    if bWall < 650.0:
                        desired = max(desired, 1600.0)
                steer_ground(bpx - px * 20.0, bpy - py * 20.0, desired, self.ball_was_pushed  and  boost > 35.0)
                return out
        if self.state == self.CLIMB_WALL:
            carOnWall = cz > 200.0  and  cWall < 300.0  and  -(ux * nx + uy * ny) > 0.55
            if self.ball_was_pushed  and  bz < 160.0  and  bWall > 650.0  and  distBall > 500.0:
                self.wall = nearest_wall(bx, by)
                self.state = self.APPROACH
                self.ball_was_pushed = False
                return out
            bpx = bx + bvx * 0.10
            bpy = by + bvy * 0.10
            bpz = bz + bvz * 0.10 - 0.5 * 650.0 * 0.10 * 0.10
            ballPopped = bz > 500.0  and  (bWall > 125.0  or  bOut < -80.0)
            carReady = carOnWall  and  cz > 340.0  and  distBall < 800.0  and  cz < bz + 80.0
            closeTap = carOnWall  and  cz > 430.0  and  distBall < 330.0  and  bz > 560.0
            highEnough = carOnWall  and  bz > 850.0  and  cz > 450.0  and  distBall < 900.0
            if (carReady  and  ballPopped)  or  closeTap  or  highEnough:
                self.state = self.POP_JUMP
                self.jump_ticks = 0
            elif not on_ground  and  cz > 320.0  and  bz > 400.0  and  cWall < 650.0:
                self.state = self.POP_JUMP
                self.jump_ticks = 12
            else:
                if carOnWall:
                    pWall = self.wall.plane - (bpx * nx + bpy * ny)
                    targetX = bpx + nx * pWall
                    targetY = bpy + ny * pWall
                    targetZ = _clamp(bpz - 110.0, 200.0, 1600.0)
                    vx = targetX - cx
                    vy = targetY - cy
                    vz = targetZ - cz
                    fwdDot = vx * fx + vy * fy + vz * fz
                    rightDot = vx * rx + vy * ry + vz * rz
                    ang = math.atan2(rightDot, max(1.0, fwdDot))
                    out.steer = _clamp(2.4 * ang, -1.0, 1.0)
                    ballSpeed = math.sqrt(bvx * bvx + bvy * bvy + bvz * bvz)
                    wantSpd = _clamp(max(1500.0, ballSpeed + ((250.0 if distBall > 260.0 else 80.0))), 1400.0, 1950.0)
                    out.throttle = (1.0 if (carSpeed < wantSpd) else 0.45)
                    out.boost = (carSpeed < wantSpd - 120.0  and  abs(ang) < 0.45  and  boost > 30.0)
                else:
                    pWall = self.wall.plane - (bpx * nx + bpy * ny)
                    targetX = bpx + nx * (pWall + 150.0)
                    targetY = bpy + ny * (pWall + 150.0)
                    if bz < 250.0  and  behind > 80.0:
                        targetX = bpx + nx * min(pWall + 150.0, 120.0)
                        targetY = bpy + ny * min(pWall + 150.0, 120.0)
                    steer_ground(targetX, targetY, 1900.0, boost > 30.0)
                    if not on_ground:
                        out.pitch = -0.3
                return out
        if self.state == self.POP_JUMP:
            self.jump_ticks += 1
            out.jump = (self.jump_ticks <= 10)
            out.throttle = (1.0 if (bz - cz > 130.0  or  cvz < bvz) else 0.0)
            len = max(1.0, distBall)
            dx = dxBall / len
            dy = dyBall / len
            dz = dzBall / len
            localRight = dx * rx + dy * ry + dz * rz
            localUp = dx * ux + dy * uy + dz * uz
            localForward = dx * fx + dy * fy + dz * fz
            out.yaw = _clamp(3.0 * localRight, -1.0, 1.0)
            out.pitch = _clamp(3.0 * localUp, -1.0, 1.0)
            desired = _desired_up(fx, fy, fz, -nx, -ny)
            rollRight = desired[0] * rx + desired[1] * ry + desired[2] * rz
            out.roll = (_clamp(1.2 * rollRight, -1.0, 1.0) if localForward > 0.8 else 0.0)
            carToward = (cvx - bvx) * dx + (cvy - bvy) * dy + (cvz - bvz) * dz
            out.boost = self.jump_ticks >= 6  and  distBall > 330.0  and  carToward < 150.0  and  localForward > 0.6  and  boost > 30.0
            oriented = localForward > 0.94  and   not on_ground
            if (self.jump_ticks >= 15  and  oriented)  or  self.jump_ticks >= 40  or  (self.jump_ticks >= 12  and   not on_ground  and  distBall < 155.0):
                self.state = self.DONE
                out = WallSetupControls()
                return None
            return out
        return None
