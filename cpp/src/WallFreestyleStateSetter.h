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
#include "WallFreestyleStarts.h"

namespace Freestyle {

class WallFreestyleStateSetter : public RLGC::StateSetter {
public:
    std::mt19937 rng;
    std::atomic<int>* stagePtr; // 0=A, 1=B, 2=C, 3=D
    int current_variant = START_VARIANT_COUNT;
    int current_wall = -1; // Wall category of the original start types; -1 for practice starts
    StartWeights startWeights = DefaultStartWeights();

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
        const auto& w = startWeights[std::clamp(stage, 0, 3)];
        double total = 0.0;
        int last = 0;
        for (int i = 0; i < START_VARIANT_COUNT; ++i) {
            if (w[i] > 0.0) {
                total += w[i];
                last = i;
            }
        }
        double u = (double)Rand01() * total;
        for (int i = 0; i < START_VARIANT_COUNT; ++i) {
            if (w[i] <= 0.0) continue;
            if (u < w[i]) return (WallDrillVariant)i;
            u -= w[i];
        }
        return (WallDrillVariant)last;
    }

    void SetMechanicReadyStart(Arena* arena, Car* car, WallDrillVariant variant, float side) {
        const float SW = RLGC::CommonValues::SIDE_WALL_X;
        const float ballRadius = 91.25f;
        const float roof = car->config.hitboxPosOffset.z + 0.5f * car->config.hitboxSize.z;
        const float centerForward = car->config.hitboxPosOffset.x;

        if (variant == WallDrillVariant::BallOnCarWall) {
            // Car driving up the side wall, carrying the ball on its roof or hood.
            bool onWall = Rand01() < 0.80f;
            float wallDistance = onWall ? 17.5f : RandUniform(35.0f, 85.0f);
            float cy = Rand01() < 0.70f ? RandUniform(0.0f, 2800.0f) : RandUniform(-1600.0f, 0.0f);
            float cz = RandUniform(380.0f, 1000.0f);
            Vec cpos(side * (SW - wallDistance), cy, cz);
            Vec fwd = SafeUnit(Vec(0.0f, RandUniform(0.25f, 0.55f), 1.0f));
            Vec up(-side, 0.0f, 0.0f);
            Vec cvel = fwd * RandUniform(750.0f, 1250.0f);
            if (!onWall) cvel += up * RandUniform(30.0f, 100.0f);
            // Slight clearance avoids an initial overlap.
            float along = centerForward + (Rand01() < 0.5f ? RandUniform(-12.0f, 8.0f) : RandUniform(25.0f, 40.0f));
            float height = roof + ballRadius + RandUniform(1.0f, 4.0f);
            Vec bpos = cpos + up * height + fwd * along;
            SetCarBasis(car, cpos, cvel, fwd, up, RandUniform(75.0f, 100.0f));
            if (onWall) {
                CarState cs = car->GetState();
                cs.isOnGround = true;
                cs.hasJumped = false;
                cs.airTimeSinceJump = 0.0f;
                car->SetState(cs);
            }
            SetBall(arena, bpos, cvel);
        } else if (variant == WallDrillVariant::AirDribbleMid) {
            Vec cpos(
                side * RandUniform(0.0f, 3000.0f),
                Rand01() < 0.80f ? RandUniform(0.0f, 3200.0f) : RandUniform(-1400.0f, 0.0f),
                RandUniform(600.0f, 1200.0f)
            );
            Vec horizontal = SafeUnit(Vec(-0.6f * cpos.x + RandUniform(-300.0f, 300.0f), 5120.0f - cpos.y, 0.0f));
            Vec cvel = horizontal * RandUniform(550.0f, 1050.0f) + Vec(0, 0, RandUniform(100.0f, 300.0f));
            // Air dribbles are played with the nose under the ball. Aim upward at the ball;
            // a nearly horizontal car rarely touched it with the current policy.
            float pitch = RandUniform(0.95f, 1.20f); // About 54-69 degrees
            Vec fwd = horizontal * std::cos(pitch) + Vec(0, 0, std::sin(pitch));
            Vec up = horizontal * (-std::sin(pitch)) + Vec(0, 0, std::cos(pitch));
            float front = centerForward + 0.5f * car->config.hitboxSize.x;
            Vec bpos = cpos + fwd * (front + ballRadius + RandUniform(12.0f, 55.0f))
                            + up * car->config.hitboxPosOffset.z;
            SetCarBasis(car, cpos, cvel, fwd, up, RandUniform(75.0f, 100.0f));
            SetBall(arena, bpos, cvel);
        } else {
            // ResetReady: wheels face the ball; the car closes the gap after the reset grace period.
            Vec bpos(
                side * RandUniform(0.0f, 3000.0f),
                Rand01() < 0.75f ? RandUniform(-300.0f, 3200.0f) : RandUniform(-1400.0f, -300.0f),
                RandUniform(1100.0f, 1500.0f)
            );
            Vec horizontal = SafeUnit(Vec(-0.6f * bpos.x + RandUniform(-300.0f, 300.0f), 5120.0f - bpos.y, 0.0f));
            float behind = RandUniform(0.10f, 0.40f);
            Vec dir = SafeUnit(Vec(0, 0, 1) + horizontal * behind + Vec(RandUniform(-0.08f, 0.08f), 0, 0));
            float distance = RandUniform(200.0f, 235.0f);
            Vec cpos = bpos - dir * distance;
            Vec up = -dir;
            Vec fwd = SafeUnit(horizontal - up * horizontal.Dot(up));
            Vec bvel = horizontal * RandUniform(400.0f, 800.0f) + Vec(0, 0, RandUniform(100.0f, 250.0f));
            Vec cvel = bvel + dir * RandUniform(160.0f, 190.0f);
            SetBall(arena, bpos, bvel);
            SetCarBasis(car, cpos, cvel, fwd, up, RandUniform(75.0f, 100.0f), true);
        }
    }

    // Equal probability for side walls, back walls and corners, and for both halves.
    void SetWallStart(Arena* arena, Car* car, WallDrillVariant variant, int stage, float sx) {
        const int type = std::min(2, (int)(Rand01() * 3.0f));
        const float sy = Rand01() < 0.5f ? -1.0f : 1.0f;
        Vec wall, inward;
        if (type == 0) {
            wall = Vec(sx * 4096.0f, sy * RandUniform(250.0f, 3400.0f), 0.0f);
            inward = Vec(-sx, 0.0f, 0.0f);
        } else if (type == 1) {
            // Outside the goal mouth, on either side of the net.
            wall = Vec(sx * RandUniform(1450.0f, 2700.0f), sy * 5120.0f, 0.0f);
            inward = Vec(0.0f, -sy, 0.0f);
        } else {
            float x = RandUniform(3300.0f, 3750.0f);
            wall = Vec(sx * x, sy * (8064.0f - x), 0.0f);
            inward = Vec(-sx * 0.70710678f, -sy * 0.70710678f, 0.0f);
        }
        const Vec Z(0, 0, 1);
        Vec toNet = SafeUnit(Vec(-wall.x, 5120.0f - wall.y, 0.0f));
        Vec tangent(-inward.y, inward.x, 0.0f);
        float alongNet = tangent.Dot(toNet);
        if (std::fabs(alongNet) > 0.05f) {
            if (alongNet < 0.0f) tangent = -tangent;
        } else {
            // Own back wall: move outward toward the corner, leaving room behind the ball.
            tangent = Vec(sx, 0.0f, 0.0f);
        }
        // Avoid small numerical differences between mirrored side walls.
        if (type == 0) tangent = Vec(0, 1, 0);

        auto at = [&](float distance, float along, float z) {
            return wall + inward * distance + tangent * along + Z * z;
        };
        Vec bpos, bvel, cpos, cvel, fwd, up = Z;
        bool carOnWall = false;

        if (variant == WallDrillVariant::PoppedOffWall) {
            float bd = RandUniform(170.0f, 440.0f);
            float bz = RandUniform(620.0f, 1180.0f);
            bpos = at(bd, 0.0f, bz);
            float inSpeed = RandUniform(350.0f, 650.0f);
            float tanSpeed = RandUniform(250.0f, 550.0f);
            float upSpeed = RandUniform(950.0f, 1350.0f);
            bvel = inward * inSpeed + tangent * tanSpeed + Z * upSpeed;
            bool alreadyJumped = Rand01() < 0.70f;
            if (alreadyJumped) {
                float cd = std::max(90.0f, bd - RandUniform(0.0f, 100.0f));
                cpos = at(cd, -RandUniform(130.0f, 260.0f), bz - RandUniform(170.0f, 240.0f));
                fwd = SafeUnit(bpos - cpos);
                cvel = bvel + inward * RandUniform(-60.0f, 60.0f)
                            + tangent * RandUniform(-50.0f, 80.0f)
                            + Z * RandUniform(-60.0f, 100.0f);
            } else {
                cpos = at(18.0f, -RandUniform(120.0f, 280.0f), bz - RandUniform(150.0f, 240.0f));
                fwd = SafeUnit(tangent * 0.35f + Z);
                up = inward;
                carOnWall = true;
                cvel = tangent * std::max(0.0f, bvel.Dot(tangent)) + Z * RandUniform(1100.0f, 1500.0f);
            }
        } else if (variant == WallDrillVariant::RollingUpWall) {
            float bz = RandUniform(320.0f, 760.0f);
            bpos = at(94.0f, 0.0f, bz);
            float upSpeed = RandUniform(1200.0f, 1800.0f);
            float tanSpeed = RandUniform(200.0f, 450.0f);
            bvel = inward * RandUniform(20.0f, 140.0f) + tangent * tanSpeed + Z * upSpeed;
            cpos = at(18.0f, -RandUniform(80.0f, 200.0f), bz - RandUniform(190.0f, 280.0f));
            fwd = SafeUnit(tangent * (tanSpeed / upSpeed) + Z);
            up = inward;
            carOnWall = true;
            cvel = tangent * (tanSpeed + RandUniform(-60.0f, 100.0f))
                 + Z * std::min(2100.0f, upSpeed + RandUniform(-40.0f, 150.0f));
        } else if (variant == WallDrillVariant::UnderBallAir) {
            // Still an airborne start, but associated with a wall on either half.
            float bd = RandUniform(650.0f, 1500.0f);
            float bz = RandUniform(780.0f, 1420.0f);
            bpos = at(bd, 0.0f, bz);
            Vec net = SafeUnit(Vec(-bpos.x, 5120.0f - bpos.y, 0.0f));
            // Coming off the opponent back wall or corner, first move away from that wall.
            if (net.Dot(inward) < 0.0f)
                net = SafeUnit(inward * 0.8f + tangent * 0.6f);
            bvel = net * RandUniform(650.0f, 1050.0f) + Z * RandUniform(450.0f, 900.0f);
            cpos = bpos - net * RandUniform(110.0f, 230.0f) - Z * RandUniform(180.0f, 280.0f);
            fwd = SafeUnit(bpos - cpos);
            cvel = bvel + net * RandUniform(-40.0f, 90.0f) + Z * RandUniform(-40.0f, 110.0f);
        } else {
            if (Rand01() < 0.5f) {
                // Ground approach into the wall curve.
                float bd = RandUniform(350.0f, 650.0f);
                bpos = at(bd, 0.0f, RandUniform(105.0f, 160.0f));
                bvel = -inward * RandUniform(1200.0f, 1650.0f) + tangent * RandUniform(200.0f, 400.0f)
                     + Z * RandUniform(40.0f, 180.0f);
                cpos = at(bd + RandUniform(260.0f, 480.0f), -RandUniform(100.0f, 220.0f), 17.5f);
                Vec diff(bpos.x - cpos.x, bpos.y - cpos.y, 0.0f);
                fwd = SafeUnit(diff);
                cvel = fwd * RandUniform(1300.0f, 1800.0f);
            } else {
                float bd = RandUniform(300.0f, 950.0f);
                float bz = RandUniform(780.0f, 1380.0f);
                bpos = at(bd, 0.0f, bz);
                bvel = inward * RandUniform(400.0f, 700.0f) + tangent * RandUniform(250.0f, 550.0f)
                     + Z * RandUniform(850.0f, 1300.0f);
                cpos = at(std::max(100.0f, bd - RandUniform(50.0f, 200.0f)),
                          -RandUniform(150.0f, 300.0f), bz - RandUniform(200.0f, 320.0f));
                fwd = SafeUnit(bpos - cpos);
                cvel = bvel + fwd * RandUniform(50.0f, 200.0f);
            }
        }

        current_wall = type * 2 + (bpos.y < 0.0f ? 0 : 1);
        if (car->team == Team::ORANGE) {
            auto mirror = [](Vec& v) { v.x = -v.x; v.y = -v.y; };
            mirror(bpos); mirror(bvel); mirror(cpos); mirror(cvel); mirror(fwd); mirror(up);
        }
        bool noFlip = variant == WallDrillVariant::UnderBallAir && stage >= 2 && Rand01() < 0.45f;
        SetBall(arena, bpos, bvel);
        SetCarBasis(car, cpos, cvel, fwd, up,
                    RandUniform(variant == WallDrillVariant::UnderBallAir ? 80.0f : 75.0f, 100.0f), noFlip);
        if (carOnWall) {
            CarState cs = car->GetState();
            cs.isOnGround = true;
            cs.hasJumped = false;
            cs.airTimeSinceJump = 0.0f;
            car->SetState(cs);
        }
    }

    void ResetArena(Arena* arena) override {
        arena->ResetToRandomKickoff();
        current_wall = -1;
        if (arena->_cars.empty()) return;
        Car* car = *arena->_cars.begin();

        const float side = (Rand01() < 0.5f) ? 1.0f : -1.0f;
        const int stage = stagePtr ? stagePtr->load(std::memory_order_relaxed) : 0;
        const WallDrillVariant variant = SampleVariant(stage);
        current_variant = (int)variant;

        if ((int)variant <= (int)WallDrillVariant::NearWallMidAir) {
            SetWallStart(arena, car, variant, stage, side);
        } else {
            SetMechanicReadyStart(arena, car, variant, side);
        }
    }
};

} // namespace Freestyle
