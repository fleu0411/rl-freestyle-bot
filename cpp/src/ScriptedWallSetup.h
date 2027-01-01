#pragma once
// Hard-coded wall-roll freestyle setup for RocketSim / GigaLearnCPP trainer.
// Mirrors rlbot_bot/scripted_wall_setup.py.
// Drives behind a ground ball, rolls it smoothly up the nearest side wall so it
// pops off into a reachable airborne spot, then jumps off the wall after it and
// hands control over to the RL freestyle policy.

#include <algorithm>
#include <array>
#include <cmath>

namespace ScriptedWallSetup {

constexpr float PI = 3.14159265358979323846f;
constexpr float SIDE_WALL_X = 4096.0f;
constexpr float BACK_WALL_Y = 5120.0f;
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

class WallSetupController {
public:
    bool enabled = true;
    State state = State::IDLE;
    float side = 1.0f; // +1 right wall (+x), -1 left wall (-x) in canonical blue frame
    int activeTicks = 0;
    int jumpTicks = 0;
    int groundResetTicks = 0;
    bool ballWasPushed = false;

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
                if (groundResetTicks >= 96) {
                    Reset();
                }
            } else {
                groundResetTicks = 0;
            }
            return false;
        }

        // Arm from IDLE when ball is on/near ground and car is on ground.
        if (state == State::IDLE) {
            if (bz < 240.0f && std::fabs(bvz) < 350.0f && raw.onGround && cz < 80.0f) {
                // Choose nearer side wall (bias slightly toward ball's horizontal velocity if near center).
                if (std::fabs(bx) > 250.0f) {
                    side = (bx >= 0.0f) ? 1.0f : -1.0f;
                } else {
                    side = (bvx >= 0.0f) ? 1.0f : -1.0f;
                }
                state = State::APPROACH;
                activeTicks = 0;
                jumpTicks = 0;
                ballWasPushed = false;
            } else {
                return false;
            }
        }

        activeTicks++;
        // Safety timeout: hand off after 6.0 seconds.
        if (activeTicks > 720) {
            state = State::DONE;
            return false;
        }

        // If ball is already popped off the wall and car is airborne, hand off to RL policy.
        if (state != State::POP_JUMP && bz > 520.0f && std::fabs(bx) < 3880.0f && !raw.onGround && cz > 320.0f) {
            state = State::DONE;
            return false;
        }

        // Helper: 2D ground steering toward (tx, ty) at desired speed.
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

        // Target point on the side wall forward of the ball (+Y toward Orange net).
        const float wallX = side * SIDE_WALL_X;
        const float wallY = Clamp(by + 750.0f, -2600.0f, 3400.0f);
        float px = wallX - bx;
        float py = wallY - by;
        float pLen = std::hypot(px, py);
        if (pLen < 1e-3f) { px = side; py = 0.4f; pLen = std::hypot(px, py); }
        px /= pLen;
        py /= pLen;

        if (state == State::APPROACH) {
            // If ball is already climbing the wall, transition directly to CLIMB_WALL.
            if (side * bx > 3500.0f && (bz > 200.0f || bvz > 180.0f)) {
                state = State::CLIMB_WALL;
            } else {
                // Aim behind the ball along the push vector to the wall.
                float behindX = bx - px * 320.0f;
                float behindY = by - py * 320.0f;
                // Keep target inside field bounds.
                behindX = Clamp(behindX, -3850.0f, 3850.0f);
                behindY = Clamp(behindY, -4700.0f, 4700.0f);

                // Check alignment behind the ball.
                float toBallX = bx - cx, toBallY = by - cy;
                float toBallLen = std::hypot(toBallX, toBallY);
                float align = (toBallLen > 1e-3f) ? ((toBallX * px + toBallY * py) / toBallLen) : 0.0f;
                float sideOffset = std::fabs((cx - bx) * (-py) + (cy - by) * px);

                if (align > 0.80f && sideOffset < 200.0f && toBallLen < 950.0f) {
                    state = State::ROLL_TO_WALL;
                } else {
                    // If car is between ball and wall, swing around behind it.
                    float tx = behindX, ty = behindY;
                    if (align < 0.2f && toBallLen < 600.0f) {
                        tx = bx - side * 420.0f;
                        ty = by - 350.0f;
                    }
                    steerGround(tx, ty, 1350.0f, true);
                    return true;
                }
            }
        }

        if (state == State::ROLL_TO_WALL) {
            // Transition to CLIMB_WALL once the ball nears the wall curve or rises.
            if (side * bx > 3450.0f && (bz > 180.0f || bvz > 120.0f || side * bvx > 350.0f)) {
                state = State::CLIMB_WALL;
                ballWasPushed = true;
            } else {
                // Lead the ball slightly so we push it cleanly into the side wall at ~1050 uu/s.
                float leadT = Clamp(distBall / 1800.0f, 0.03f, 0.25f);
                float bpx = bx + bvx * leadT;
                float bpy = by + bvy * leadT;
                // Aim slightly behind the ball center along the push direction.
                float tx = bpx - px * 65.0f;
                float ty = bpy - py * 65.0f;
                float desiredSpd = (side * bx > 2600.0f) ? 1020.0f : 1120.0f;
                steerGround(tx, ty, desiredSpd, distBall > 400.0f);
                return true;
            }
        }

        if (state == State::CLIMB_WALL) {
            const bool carOnSideWall = (std::fabs(cx) > 3820.0f && std::fabs(ux) > 0.55f);
            // Predict ball 0.12s ahead on/near wall.
            float bpx = bx + bvx * 0.12f;
            float bpy = by + bvy * 0.12f;
            float bpz = bz + bvz * 0.12f - 0.5f * 650.0f * 0.12f * 0.12f;

            // Check if it's time to pop/jump off the wall after the ball!
            // Trigger when car is high enough on the wall and ball is near/leaving wall above car.
            bool ballPopped = (bz > 420.0f && (side * bx < 3970.0f || (side * bvx < -80.0f && bz > 380.0f)));
            bool carReady = (carOnSideWall && cz > 320.0f && distBall < 620.0f);
            bool closeTap = (carOnSideWall && cz > 420.0f && distBall < 320.0f && bz > 460.0f);

            if ((carReady && ballPopped) || closeTap || (carOnSideWall && cz > 750.0f && distBall < 700.0f)) {
                state = State::POP_JUMP;
                jumpTicks = 0;
            } else {
                // Drive up the wall toward just below/behind the ball.
                if (carOnSideWall) {
                    // Project target direction onto car's local forward/right plane on the wall.
                    float tx = wallX;
                    float ty = bpy - 40.0f;
                    float tz = Clamp(bpz - 60.0f, 200.0f, 1600.0f);
                    float vx = tx - cx, vy = ty - cy, vz = tz - cz;
                    float fwdDot = vx * fx + vy * fy + vz * fz;
                    float rightDot = vx * rx + vy * ry + vz * rz;
                    float ang = std::atan2(rightDot, std::max(1.0f, fwdDot));
                    out.steer = Clamp(2.4f * ang, -1.0f, 1.0f);
                    float wantSpd = Clamp(std::sqrt(bvx * bvx + bvy * bvy + bvz * bvz) + 120.0f, 750.0f, 1180.0f);
                    out.throttle = (carSpeed < wantSpd) ? 1.0f : 0.45f;
                    out.boost = (carSpeed < wantSpd - 220.0f && std::fabs(ang) < 0.35f);
                } else {
                    // Still transitioning from floor onto wall curve.
                    float tx = wallX;
                    float ty = Clamp(bpy - 120.0f, -3500.0f, 3800.0f);
                    steerGround(tx, ty, 1080.0f, distBall > 450.0f);
                }
                return true;
            }
        }

        if (state == State::POP_JUMP) {
            jumpTicks++;
            // Hold jump for 10 ticks (~83 ms) to get a clean wall detach, orienting nose toward ball.
            out.jump = (jumpTicks <= 10);
            out.throttle = 1.0f;

            // Compute local pitch/yaw toward ball so the car detaches facing the ball.
            float len = std::max(1.0f, distBall);
            float dx = dxBall / len, dy = dyBall / len, dz = dzBall / len;
            float localRight = dx * rx + dy * ry + dz * rz;
            float localUp = dx * ux + dy * uy + dz * uz;
            out.yaw = Clamp(2.5f * localRight, -1.0f, 1.0f);
            out.pitch = Clamp(-2.0f * localUp, -1.0f, 1.0f);
            // Gentle air-roll to level car upright after detaching from wall.
            out.roll = Clamp(side * 0.7f, -1.0f, 1.0f);
            out.boost = (jumpTicks >= 6 && distBall > 220.0f);

            if (jumpTicks >= 14) {
                state = State::DONE;
                return false;
            }
            return true;
        }

        return false;
    }
};

} // namespace ScriptedWallSetup
