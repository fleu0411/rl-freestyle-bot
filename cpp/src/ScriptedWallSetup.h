#pragma once
// Hard-coded wall-roll freestyle setup for RocketSim / GigaLearnCPP trainer.
// Mirrors rlbot_bot/scripted_wall_setup.py.
// Drives behind a ground ball, pushes it quickly up the nearest suitable side,
// back or corner wall, jumps off the wall after it, and hands control to the policy.

#include <algorithm>
#include <array>
#include <cmath>

namespace ScriptedWallSetup {

constexpr float PI = 3.14159265358979323846f;
constexpr float SIDE_WALL_X = 4096.0f;
constexpr float BACK_WALL_Y = 5120.0f;
constexpr float CORNER_SUM = 8064.0f;
constexpr float DT = 1.0f / 120.0f;

struct Obs {
    std::array<float, 3> ballPos{};
    std::array<float, 3> ballVel{};
    std::array<float, 3> carPos{};
    std::array<float, 3> carVel{};
    std::array<float, 3> carForward{};
    std::array<float, 3> carUp{};
    std::array<float, 3> carRight{};
    bool onGround = true;
    float boost = 100.0f;
    int team = 0; // 0 blue, 1 orange
};

struct Controls {
    float throttle = 0.0f;
    float steer = 0.0f;
    float pitch = 0.0f;
    float yaw = 0.0f;
    float roll = 0.0f;
    bool jump = false;
    bool boost = false;
    bool handbrake = false;
};

enum class State {
    IDLE = 0,
    APPROACH = 1,
    ROLL_TO_WALL = 2,
    CLIMB_WALL = 3,
    POP_JUMP = 4,
    DONE = 5
};

inline float Wrap(float a) {
    while (a > PI) a -= 2.0f * PI;
    while (a < -PI) a += 2.0f * PI;
    return a;
}

inline float Clamp(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

struct WallTarget {
    float nx = 1.0f, ny = 0.0f; // Outward wall normal in the canonical blue frame
    float plane = SIDE_WALL_X;
    float x = SIDE_WALL_X, y = 0.0f;
    float distance = 0.0f;
    int type = 0; // 0 side, 1 back, 2 corner
};

inline bool SuitableWallPoint(int type, float x, float y) {
    if (type == 0) return std::fabs(y) <= 3350.0f;
    if (type == 1) return std::fabs(x) >= 1400.0f && std::fabs(x) <= 2750.0f;
    return std::fabs(x) >= 3200.0f && std::fabs(x) <= 3800.0f;
}

// Nearest suitable wall segment, excluding both goal mouths.
inline WallTarget NearestWall(float x, float y) {
    WallTarget best;
    bool found = false;
    auto consider = [&](int type, float nx, float ny, float plane, float px, float py) {
        float d = std::hypot(px - x, py - y);
        if (!found || d < best.distance - 0.01f) {
            best = WallTarget{nx, ny, plane, px, py, d, type};
            found = true;
        }
    };
    const float q = 0.70710678f;
    for (float sx : {1.0f, -1.0f}) {
        consider(0, sx, 0.0f, SIDE_WALL_X, sx * SIDE_WALL_X, Clamp(y, -3300.0f, 3300.0f));
    }
    for (float sy : {1.0f, -1.0f}) {
        for (float sx : {1.0f, -1.0f}) {
            consider(1, 0.0f, sy, BACK_WALL_Y, sx * Clamp(sx * x, 1450.0f, 2700.0f), sy * BACK_WALL_Y);
        }
    }
    for (float sx : {1.0f, -1.0f}) {
        for (float sy : {1.0f, -1.0f}) {
            float excess = sx * x + sy * y - CORNER_SUM;
            float px = sx * x - excess * 0.5f;
            px = Clamp(px, 3250.0f, 3750.0f);
            consider(2, sx * q, sy * q, CORNER_SUM * q, sx * px, sy * (CORNER_SUM - px));
        }
    }
    return best;
}

class WallSetupController {
public:
    bool enabled = true;
    State state = State::IDLE;
    float side = 1.0f;
    int activeTicks = 0;
    int jumpTicks = 0;
    int groundResetTicks = 0;
    bool ballWasPushed = false;
    WallTarget wall;
    float pushX = 1.0f, pushY = 0.0f;

    void Reset() {
        state = State::IDLE;
        activeTicks = 0;
        jumpTicks = 0;
        groundResetTicks = 0;
        ballWasPushed = false;
    }

    // Returns true when the script owns this tick and writes controls to out.
    // Returns false when the RL freestyle policy should take over.
    bool Step(const Obs& raw, Controls& out) {
        out = Controls{};
        if (!enabled) return false;

        // Mirror to blue-attacking (+Y) frame.
        const float sgn = (raw.team == 1) ? -1.0f : 1.0f;
        const float bx = sgn * raw.ballPos[0], by = sgn * raw.ballPos[1], bz = raw.ballPos[2];
        const float bvx = sgn * raw.ballVel[0], bvy = sgn * raw.ballVel[1], bvz = raw.ballVel[2];
        const float cx = sgn * raw.carPos[0], cy = sgn * raw.carPos[1], cz = raw.carPos[2];
        const float cvx = sgn * raw.carVel[0], cvy = sgn * raw.carVel[1], cvz = raw.carVel[2];
        const float fx = sgn * raw.carForward[0], fy = sgn * raw.carForward[1], fz = raw.carForward[2];
        const float rx = sgn * raw.carRight[0], ry = sgn * raw.carRight[1], rz = raw.carRight[2];
        const float ux = sgn * raw.carUp[0], uy = sgn * raw.carUp[1], uz = raw.carUp[2];

        const float carSpeed = std::sqrt(cvx * cvx + cvy * cvy + cvz * cvz);
        const float dxBall = bx - cx, dyBall = by - cy, dzBall = bz - cz;
        const float distBall = std::sqrt(dxBall * dxBall + dyBall * dyBall + dzBall * dzBall);

        // If done, re-arm only when ball and car have been back on the ground for 0.8s.
        if (state == State::DONE) {
            if (bz < 180.0f && std::fabs(bvz) < 200.0f && raw.onGround && cz < 60.0f) {
                groundResetTicks++;
                if (groundResetTicks >= 96) Reset();
            } else {
                groundResetTicks = 0;
            }
            return false;
        }

        if (state == State::IDLE) {
            if (bz < 240.0f && std::fabs(bvz) < 350.0f && raw.onGround && cz < 80.0f) {
                wall = NearestWall(bx, by);
                side = wall.nx != 0.0f ? (wall.nx > 0.0f ? 1.0f : -1.0f) : (wall.x >= 0.0f ? 1.0f : -1.0f);
                state = State::APPROACH;
                activeTicks = 0;
                jumpTicks = 0;
                ballWasPushed = false;
            } else {
                return false;
            }
        }

        activeTicks++;
        if (activeTicks > 720) {
            state = State::DONE;
            return false;
        }

        const float nx = wall.nx, ny = wall.ny;
        const float bWall = wall.plane - (bx * nx + by * ny);
        const float cWall = wall.plane - (cx * nx + cy * ny);
        const float bOut = bvx * nx + bvy * ny;

        auto steerGround = [&](float tx, float ty, float targetSpeed, bool allowBoost) {
            float wantYaw = std::atan2(ty - cy, tx - cx);
            float carYaw = std::atan2(fy, fx);
            float err = Wrap(wantYaw - carYaw);
            out.steer = Clamp(2.8f * err, -1.0f, 1.0f);
            out.handbrake = (std::fabs(err) > 1.35f && carSpeed > 500.0f);
            if (carSpeed < targetSpeed - 80.0f) {
                out.throttle = 1.0f;
                out.boost = allowBoost && (std::fabs(err) < 0.35f) && (carSpeed < targetSpeed - 180.0f);
            } else if (carSpeed > targetSpeed + 160.0f) {
                out.throttle = -0.35f;
                out.boost = false;
            } else {
                out.throttle = 0.65f;
                out.boost = false;
            }
        };

        // Aim almost straight into the chosen wall so speed is converted into upward speed.
        // Add a small component toward the opponent net when that stays on the same wall.
        float tx0 = -ny, ty0 = nx;
        float anchorX = bx + nx * bWall, anchorY = by + ny * bWall;
        if (wall.type == 1) {
            // Stay outside the goal mouth: move slightly away from the net.
            tx0 = anchorX >= 0.0f ? 1.0f : -1.0f;
            ty0 = 0.0f;
        } else if (ty0 < 0.0f) {
            tx0 = -tx0;
            ty0 = -ty0;
        }
        float slant = 0.0f;
        if (!SuitableWallPoint(wall.type, anchorX + tx0 * 400.0f, anchorY + ty0 * 400.0f))
            slant = 0.0f;
        float px = nx + tx0 * slant, py = ny + ty0 * slant;
        // If the selected point is offset (for example beside the goal mouth), steer toward it.
        if (wall.type == 1 && std::fabs(bx) < 1400.0f) {
            px = wall.x - bx;
            py = wall.y - by;
        }
        float pLen = std::max(1e-3f, std::hypot(px, py));
        px /= pLen; py /= pLen;
        pushX = px; pushY = py;

        const float toBallLen = std::hypot(bx - cx, by - cy);
        const float behind = (bx - cx) * px + (by - cy) * py;
        const float lateralSigned = (cx - bx) * (-py) + (cy - by) * px;
        const float sideOffset = std::fabs(lateralSigned);
        const float align = toBallLen > 1e-3f ? behind / toBallLen : 0.0f;

        if (state == State::APPROACH) {
            if (bWall < 600.0f && (bz > 200.0f || bvz > 180.0f)) {
                state = State::CLIMB_WALL;
            } else if (align > 0.80f && sideOffset < 180.0f && toBallLen < 1100.0f) {
                state = State::ROLL_TO_WALL;
            } else {
                float tx = bx - px * 300.0f, ty = by - py * 300.0f;
                // Circle around the ball if the car is ahead of it or very close to its side.
                if (behind < 80.0f && toBallLen < 650.0f) {
                    float turn = lateralSigned >= 0.0f ? 1.0f : -1.0f;
                    tx = bx - px * 80.0f + (-py) * turn * 360.0f;
                    ty = by - py * 80.0f + px * turn * 360.0f;
                }
                steerGround(Clamp(tx, -3850.0f, 3850.0f), Clamp(ty, -4850.0f, 4850.0f), 1500.0f, true);
                return true;
            }
        }

        if (state == State::ROLL_TO_WALL) {
            if ((bWall < 650.0f && (bz > 180.0f || bvz > 120.0f)) ||
                (bWall < 350.0f && bOut > 350.0f)) {
                state = State::CLIMB_WALL;
                ballWasPushed = true;
            } else {
                float leadT = Clamp(distBall / 2400.0f, 0.02f, 0.20f);
                float bpx = bx + bvx * leadT;
                float bpy = by + bvy * leadT;
                float ballAlong = bvx * px + bvy * py;
                if (ballAlong > 200.0f && distBall < 400.0f) ballWasPushed = true;
                // Approach efficiently, then slow down for a soft touch so the ball rolls up the wall curve.
                float desired = distBall > 1400.0f ? 900.0f : (distBall > 1100.0f ? 550.0f : 350.0f);
                if (ballWasPushed || bOut > 650.0f) {
                    float cap = 1500.0f;
                    desired = Clamp(ballAlong + Clamp((distBall - 100.0f) * 2.0f, 150.0f, 650.0f), 800.0f, cap);
                    if (bWall < 650.0f) desired = std::max(desired, 1600.0f);
                }
                steerGround(bpx - px * 20.0f, bpy - py * 20.0f, desired, ballWasPushed && raw.boost > 35.0f);
                return true;
            }
        }

        if (state == State::CLIMB_WALL) {
            const bool carOnWall = cz > 200.0f && cWall < 300.0f && -(ux * nx + uy * ny) > 0.55f;
            // If the ball rebounded off the wall and returned to the floor, collect it again.
            if (ballWasPushed && bz < 160.0f && bWall > 650.0f && distBall > 500.0f) {
                wall = NearestWall(bx, by);
                state = State::APPROACH;
                ballWasPushed = false;
                return true;
            }
            float bpx = bx + bvx * 0.10f;
            float bpy = by + bvy * 0.10f;
            float bpz = bz + bvz * 0.10f - 0.5f * 650.0f * 0.10f * 0.10f;

            bool ballPopped = bz > 500.0f && (bWall > 125.0f || bOut < -80.0f);
            bool carReady = carOnWall && cz > 340.0f && distBall < 800.0f && cz < bz + 80.0f;
            bool closeTap = carOnWall && cz > 430.0f && distBall < 330.0f && bz > 560.0f;
            bool highEnough = carOnWall && bz > 850.0f && cz > 450.0f && distBall < 900.0f;

            if ((carReady && ballPopped) || closeTap || highEnough) {
                state = State::POP_JUMP;
                jumpTicks = 0;
            } else if (!raw.onGround && cz > 320.0f && bz > 400.0f && cWall < 650.0f) {
                // The car left the wall without a scripted jump; orient it before handing off.
                state = State::POP_JUMP;
                jumpTicks = 12;
            } else {
                if (carOnWall) {
                    float pWall = wall.plane - (bpx * nx + bpy * ny);
                    float targetX = bpx + nx * pWall;
                    float targetY = bpy + ny * pWall;
                    float targetZ = Clamp(bpz - 110.0f, 200.0f, 1600.0f);
                    float vx = targetX - cx, vy = targetY - cy, vz = targetZ - cz;
                    float fwdDot = vx * fx + vy * fy + vz * fz;
                    float rightDot = vx * rx + vy * ry + vz * rz;
                    float ang = std::atan2(rightDot, std::max(1.0f, fwdDot));
                    out.steer = Clamp(2.4f * ang, -1.0f, 1.0f);
                    float ballSpeed = std::sqrt(bvx * bvx + bvy * bvy + bvz * bvz);
                    float wantSpd = Clamp(std::max(1500.0f, ballSpeed + (distBall > 260.0f ? 250.0f : 80.0f)),
                                          1400.0f, 1950.0f);
                    out.throttle = (carSpeed < wantSpd) ? 1.0f : 0.45f;
                    out.boost = (carSpeed < wantSpd - 120.0f && std::fabs(ang) < 0.45f && raw.boost > 30.0f);
                } else {
                    float pWall = wall.plane - (bpx * nx + bpy * ny);
                    float targetX = bpx + nx * (pWall + 150.0f);
                    float targetY = bpy + ny * (pWall + 150.0f);
                    if (bz < 250.0f && behind > 80.0f) {
                        targetX = bpx + nx * std::min(pWall + 150.0f, 120.0f);
                        targetY = bpy + ny * std::min(pWall + 150.0f, 120.0f);
                    }
                    steerGround(targetX, targetY, 1900.0f, raw.boost > 30.0f);
                    if (!raw.onGround) {
                        // Stay in contact while crossing the curved base of the wall.
                        out.pitch = -0.3f;
                    }
                }
                return true;
            }
        }

        if (state == State::POP_JUMP) {
            jumpTicks++;
            // One wall jump only. Release jump and keep it released so the flip remains available.
            out.jump = (jumpTicks <= 10);
            out.throttle = (bz - cz > 130.0f || cvz < bvz) ? 1.0f : 0.0f;

            float len = std::max(1.0f, distBall);
            float dx = dxBall / len, dy = dyBall / len, dz = dzBall / len;
            float localRight = dx * rx + dy * ry + dz * rz;
            float localUp = dx * ux + dy * uy + dz * uz;
            float localForward = dx * fx + dy * fy + dz * fz;
            out.yaw = Clamp(3.0f * localRight, -1.0f, 1.0f);
            out.pitch = Clamp(3.0f * localUp, -1.0f, 1.0f);

            // Roll toward the nose-up training orientation: car roof faces mostly upward.
            // Positive roll is resolved by the sign of the desired roof direction on the car's right.
            Vec3 desired = DesiredUp(fx, fy, fz, -nx, -ny);
            float rollRight = desired.x * rx + desired.y * ry + desired.z * rz;
            out.roll = localForward > 0.8f ? Clamp(1.2f * rollRight, -1.0f, 1.0f) : 0.0f;

            float carToward = (cvx - bvx) * dx + (cvy - bvy) * dy + (cvz - bvz) * dz;
            out.boost = jumpTicks >= 6 && distBall > 330.0f && carToward < 150.0f &&
                        localForward > 0.6f && raw.boost > 30.0f;

            bool oriented = localForward > 0.94f && !raw.onGround;
            if ((jumpTicks >= 15 && oriented) || jumpTicks >= 40 ||
                (jumpTicks >= 12 && !raw.onGround && distBall < 155.0f)) {
                state = State::DONE;
                out = Controls{};
                return false;
            }
            return true;
        }

        return false;
    }

private:
    struct Vec3 { float x, y, z; };
    static Vec3 DesiredUp(float fx, float fy, float fz, float inX, float inY) {
        // Same convention as the training starts: project world up perpendicular to the nose.
        Vec3 u{-fx * fz, -fy * fz, 1.0f - fz * fz};
        float n = std::sqrt(u.x * u.x + u.y * u.y + u.z * u.z);
        if (n < 0.15f) {
            if (fz >= 0.0f) return Vec3{-inX, -inY, 0.0f};
            return Vec3{inX, inY, 0.0f};
        }
        return Vec3{u.x / n, u.y / n, u.z / n};
    }
};

} // namespace ScriptedWallSetup
