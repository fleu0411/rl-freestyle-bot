#pragma once
// Solo wall-freestyle state setter.
// Every episode starts directly in a wall-pop, wall-roll, or mid-air freestyle
// setup so 100% of training steps go toward aerial control, air dribbles,
// flip resets, mustys, and shot placement.

#include <RLGymCPP/StateSetters/StateSetter.h>
#include <RLGymCPP/CommonValues.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <random>

#include "Helpers.h"

namespace Freestyle {

enum class WallDrillVariant : int {
    PoppedOffWall = 0,     // Ball just popped off wall, car on wall or just jumped
    RollingUpWall = 1,     // Ball rolling up side wall, car climbing right behind
    UnderBallAir = 2,      // Car airborne under/behind ball with boost (dribble/reset/musty)
    NearWallMidAir = 3     // Ground-to-wall curve or mid-air approach near side wall
};

class WallFreestyleStateSetter : public RLGC::StateSetter {
public:
    std::mt19937 rng;
    std::atomic<int>* stagePtr; // 0=A, 1=B, 2=C, 3=D
    int current_variant = 4;

    explicit WallFreestyleStateSetter(uint32_t seed = 42, std::atomic<int>* curriculumStage = nullptr)
        : rng(seed), stagePtr(curriculumStage) {}

    float RandUniform(float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        return dist(rng);
    }

    float Rand01() { return RandUniform(0.0f, 1.0f); }

    static void SetBall(Arena* arena, Vec pos, Vec vel, Vec angVel = Vec(0, 0, 0)) {
        BallState bs{};
        bs.pos = pos;
        bs.vel = vel;
        bs.angVel = angVel;
        arena->ball->SetState(bs);
    }

    static void SetCarBasis(Car* car, Vec pos, Vec vel, Vec fwd, Vec up, float boost, bool hasFlipped = false) {
        CarState cs{};
        cs.pos = pos;
        cs.vel = vel;
        cs.angVel = Vec(0, 0, 0);
        Vec f = SafeNorm(fwd) > 1e-4f ? (fwd / SafeNorm(fwd)) : Vec(0, 1, 0);
        Vec u = up - f * up.Dot(f);
        if (SafeNorm(u) < 1e-4f) {
            u = (std::fabs(f.z) < 0.9f) ? Vec(0, 0, 1) : Vec(1, 0, 0);
            u = u - f * u.Dot(f);
        }
        u = u / SafeNorm(u);
        Vec r = u.Cross(f);
        float rn = SafeNorm(r);
        r = (rn > 1e-4f) ? (r / rn) : Vec(1, 0, 0);
        cs.rotMat.forward = f;
        cs.rotMat.right = r;
        cs.rotMat.up = u;
        cs.boost = boost;
        cs.isOnGround = (pos.z < 35.0f && std::fabs(u.z) > 0.8f);
        cs.hasJumped = !cs.isOnGround;
        cs.hasDoubleJumped = false;
        cs.hasFlipped = hasFlipped;
        // Give full air flip timer when spawning airborne so bot can practice flips/resets cleanly.
        cs.airTimeSinceJump = cs.isOnGround ? 0.0f : 0.12f;
        car->SetState(cs);
    }

    WallDrillVariant SampleVariant(int stage) {
        float u = Rand01();
        if (stage >= 2) {
            // Stage C/D: more airborne under-ball & popped-off-wall reps for flip resets & mustys.
            if (u < 0.42f) return WallDrillVariant::PoppedOffWall;
            if (u < 0.58f) return WallDrillVariant::RollingUpWall;
            if (u < 0.90f) return WallDrillVariant::UnderBallAir;
            return WallDrillVariant::NearWallMidAir;
        }
        // Stage A/B:
        if (u < 0.45f) return WallDrillVariant::PoppedOffWall;
        if (u < 0.70f) return WallDrillVariant::RollingUpWall;
        if (u < 0.90f) return WallDrillVariant::UnderBallAir;
        return WallDrillVariant::NearWallMidAir;
    }

    void ResetArena(Arena* arena) override {
        arena->ResetToRandomKickoff();
        if (arena->_cars.empty()) return;
        Car* car = *arena->_cars.begin();

        const float SW = RLGC::CommonValues::SIDE_WALL_X; // 4096
        const float side = (Rand01() < 0.5f) ? 1.0f : -1.0f;
        const int stage = stagePtr ? stagePtr->load(std::memory_order_relaxed) : 0;
        const WallDrillVariant variant = SampleVariant(stage);
        current_variant = (int)variant;

        if (variant == WallDrillVariant::PoppedOffWall) {
            // Ball just popped off side wall into reachable mid-air spot heading inward & toward Orange net (+Y).
            float by = RandUniform(-1600.0f, 2600.0f);
            float bz = RandUniform(620.0f, 1180.0f);
            float bx = side * (SW - RandUniform(170.0f, 440.0f));
            Vec bpos(bx, by, bz);
            Vec bvel(
                -side * RandUniform(240.0f, 640.0f),
                RandUniform(280.0f, 760.0f),
                RandUniform(240.0f, 580.0f)
            );
            SetBall(arena, bpos, bvel);

            bool alreadyJumped = Rand01() < 0.70f;
            if (alreadyJumped) {
                // Car airborne just off wall, slightly behind & under ball, nose aimed at ball.
                Vec cpos(
                    side * (SW - RandUniform(110.0f, 340.0f)),
                    by - RandUniform(150.0f, 340.0f),
                    std::max(380.0f, bz - RandUniform(80.0f, 240.0f))
                );
                Vec toBall = bpos - cpos;
                Vec fwd = (SafeNorm(toBall) > 1e-3f) ? (toBall / SafeNorm(toBall)) : Vec(-side, 0.5f, 0.3f);
                Vec cvel(
                    bvel.x + RandUniform(-90.0f, 90.0f),
                    bvel.y + RandUniform(-80.0f, 120.0f),
                    bvel.z + RandUniform(-80.0f, 100.0f)
                );
                SetCarBasis(car, cpos, cvel, fwd, Vec(0, 0, 1), RandUniform(75.0f, 100.0f));
            } else {
                // Car still on wall right behind ball, ready to jump off.
                Vec cpos(
                    side * (SW - 18.0f),
                    by - RandUniform(160.0f, 360.0f),
                    std::max(350.0f, bz - RandUniform(90.0f, 220.0f))
                );
                Vec fwd(0.0f, 0.78f, 0.62f);
                Vec up(-side, 0.0f, 0.0f);
                Vec cvel(0.0f, RandUniform(450.0f, 850.0f), RandUniform(350.0f, 650.0f));
                SetCarBasis(car, cpos, cvel, fwd, up, RandUniform(80.0f, 100.0f));
            }
        } else if (variant == WallDrillVariant::RollingUpWall) {
            // Ball rolling up side wall; car climbing right behind it on the wall.
            float by = RandUniform(-1800.0f, 2200.0f);
            float bz = RandUniform(320.0f, 760.0f);
            Vec bpos(side * (SW - 94.0f), by, bz);
            Vec bvel(
                -side * RandUniform(20.0f, 140.0f),
                RandUniform(380.0f, 780.0f),
                RandUniform(460.0f, 820.0f)
            );
            SetBall(arena, bpos, bvel);

            Vec cpos(
                side * (SW - 18.0f),
                by - RandUniform(180.0f, 380.0f),
                std::max(200.0f, bz - RandUniform(120.0f, 280.0f))
            );
            Vec fwd(0.0f, 0.65f, 0.76f);
            Vec up(-side, 0.0f, 0.0f);
            Vec cvel(0.0f, bvel.y + RandUniform(-60.0f, 120.0f), bvel.z + RandUniform(-60.0f, 120.0f));
            SetCarBasis(car, cpos, cvel, fwd, up, RandUniform(75.0f, 100.0f));
        } else if (variant == WallDrillVariant::UnderBallAir) {
            // Car airborne right under/behind the ball with boost (ideal for air dribble, flip reset, musty, pogo).
            float bx = side * RandUniform(400.0f, 3200.0f);
            float by = RandUniform(-1000.0f, 3000.0f);
            float bz = RandUniform(780.0f, 1420.0f);
            Vec bpos(bx, by, bz);
            // Bias velocity toward Orange net (0, 5120, 450).
            Vec toNet(RandUniform(-600.0f, 600.0f) - bx, 5120.0f - by, 0.0f);
            float tn = std::max(1.0f, std::hypot(toNet.x, toNet.y));
            float horizSpd = RandUniform(350.0f, 780.0f);
            Vec bvel(
                (toNet.x / tn) * horizSpd + RandUniform(-120.0f, 120.0f),
                (toNet.y / tn) * horizSpd + RandUniform(-80.0f, 120.0f),
                RandUniform(140.0f, 440.0f)
            );
            SetBall(arena, bpos, bvel);

            Vec cpos(
                bx - (toNet.x / tn) * RandUniform(110.0f, 230.0f) + RandUniform(-70.0f, 70.0f),
                by - (toNet.y / tn) * RandUniform(110.0f, 230.0f) + RandUniform(-70.0f, 70.0f),
                bz - RandUniform(150.0f, 280.0f)
            );
            Vec toBall = bpos - cpos;
            Vec fwd = (SafeNorm(toBall) > 1e-3f) ? (toBall / SafeNorm(toBall)) : Vec(0, 0.7f, 0.7f);
            // In Stage C/D, sometimes spawn car without flip (already flipped/double-jumped) so it learns flip resets!
            bool startNoFlip = (stage >= 2) && (Rand01() < 0.45f);
            Vec cvel(
                bvel.x + RandUniform(-70.0f, 70.0f),
                bvel.y + RandUniform(-70.0f, 70.0f),
                bvel.z + RandUniform(-40.0f, 110.0f)
            );
            SetCarBasis(car, cpos, cvel, fwd, Vec(0, 0, 1), RandUniform(80.0f, 100.0f), startNoFlip);
        } else {
            // NearWallMidAir: 50% ground-to-wall curve roll, 50% mid-air approach near wall.
            if (Rand01() < 0.5f) {
                float by = RandUniform(-1600.0f, 1800.0f);
                Vec bpos(side * (SW - RandUniform(140.0f, 480.0f)), by, RandUniform(105.0f, 240.0f));
                Vec bvel(side * RandUniform(450.0f, 900.0f), RandUniform(350.0f, 750.0f), RandUniform(40.0f, 220.0f));
                SetBall(arena, bpos, bvel);

                Vec cpos(bpos.x - side * RandUniform(260.0f, 480.0f), by - RandUniform(200.0f, 420.0f), 17.5f);
                Vec diff2(bpos.x - cpos.x, bpos.y - cpos.y, 0.0f); float d2 = std::max(1e-3f, SafeNorm(diff2)); Vec fwd = diff2 / d2;
                Vec cvel = fwd * RandUniform(800.0f, 1200.0f);
                SetCarBasis(car, cpos, cvel, fwd, Vec(0, 0, 1), RandUniform(80.0f, 100.0f));
            } else {
                float by = RandUniform(-1200.0f, 2600.0f);
                float bz = RandUniform(780.0f, 1380.0f);
                Vec bpos(side * (SW - RandUniform(300.0f, 950.0f)), by, bz);
                Vec bvel(-side * RandUniform(150.0f, 500.0f), RandUniform(250.0f, 650.0f), RandUniform(150.0f, 450.0f));
                SetBall(arena, bpos, bvel);

                Vec cpos(
                    bpos.x + side * RandUniform(150.0f, 360.0f),
                    by - RandUniform(260.0f, 480.0f),
                    std::max(350.0f, bz - RandUniform(160.0f, 340.0f))
                );
                Vec toBall = bpos - cpos;
                Vec fwd = (SafeNorm(toBall) > 1e-3f) ? (toBall / SafeNorm(toBall)) : Vec(-side, 0.7f, 0.3f);
                Vec cvel = fwd * RandUniform(500.0f, 900.0f);
                SetCarBasis(car, cpos, cvel, fwd, Vec(0, 0, 1), RandUniform(80.0f, 100.0f));
            }
        }
    }
};

} // namespace Freestyle
