// Standalone RocketSim validation harness for ScriptedWallSetup.
// Tests 40 randomized ground-ball starting scenarios (both sides, Blue & Orange,
// stationary & rolling) and reports exact success rate of popping the ball off
// the side wall into a reachable airborne freestyle spot.
#include "RocketSim.h"
#include "ScriptedWallSetup.h"
#include <cmath>
#include <cstdio>
#include <random>

using namespace RocketSim;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <collision_meshes_dir>\n", argv[0]);
        return 1;
    }
    RocketSim::Init(argv[1]);
    std::mt19937 rng(20270101);
    auto U = [&](float lo, float hi) {
        return std::uniform_real_distribution<float>(lo, hi)(rng);
    };

    const int TOTAL = 40;
    int successes = 0;
    int poppedCount = 0;
    float sumBallZ = 0.0f;
    float sumDist = 0.0f;

    for (int trial = 0; trial < TOTAL; ++trial) {
        int team = trial % 2; // 0 blue, 1 orange
        float sgn = (team == 1) ? -1.0f : 1.0f;
        float side = ((trial / 2) % 2 == 0) ? 1.0f : -1.0f;

        Arena* a = Arena::Create(GameMode::SOCCAR);
        Car* car = a->AddCar(team == 0 ? Team::BLUE : Team::ORANGE);
        a->ResetToRandomKickoff(0);

        // Ground ball near midfield or side wall (rolling gently or stationary)
        float bx = side * U(1000.0f, 3200.0f);
        float by = U(-1400.0f, 1200.0f);
        float bvx = side * U(0.0f, 350.0f);
        float bvy = U(-150.0f, 350.0f);
        BallState bs{};
        bs.pos = Vec(sgn * bx, sgn * by, 93.15f);
        bs.vel = Vec(sgn * bvx, sgn * bvy, 0.0f);
        a->ball->SetState(bs);

        // Car behind/inward of ball on ground
        float cx = bx - side * U(450.0f, 950.0f);
        float cy = by - U(350.0f, 900.0f);
        CarState cs{};
        cs.pos = Vec(sgn * cx, sgn * cy, 17.5f);
        float yaw = std::atan2(sgn * (by - cy), sgn * (bx - cx)) + U(-0.35f, 0.35f);
        cs.rotMat = Angle(yaw, 0.0f, 0.0f).ToRotMat();
        cs.vel = cs.rotMat.forward * U(0.0f, 500.0f);
        cs.boost = 100.0f;
        cs.isOnGround = true;
        car->SetState(cs);

        ScriptedWallSetup::WallSetupController ctrl;
        bool handoff = false;
        bool popped = false;
        float handoffBallZ = 0.0f;
        float handoffDist = 9999.0f;
        bool handoffCarAir = false;
        float handoffTime = 0.0f;

        for (int tick = 0; tick < 750; ++tick) {
            CarState c = car->GetState();
            BallState b = a->ball->GetState();
            ScriptedWallSetup::Obs o;
            o.ballPos = {b.pos.x, b.pos.y, b.pos.z};
            o.ballVel = {b.vel.x, b.vel.y, b.vel.z};
            o.carPos = {c.pos.x, c.pos.y, c.pos.z};
            o.carVel = {c.vel.x, c.vel.y, c.vel.z};
            o.carForward = {c.rotMat.forward.x, c.rotMat.forward.y, c.rotMat.forward.z};
            o.carUp = {c.rotMat.up.x, c.rotMat.up.y, c.rotMat.up.z};
            o.carRight = {c.rotMat.right.x, c.rotMat.right.y, c.rotMat.right.z};
            o.onGround = c.isOnGround;
            o.boost = c.boost;
            o.team = team;

            ScriptedWallSetup::Controls ctrlOut;
            bool owned = ctrl.Step(o, ctrlOut);
            if (!owned && ctrl.state == ScriptedWallSetup::State::DONE) {
                handoff = true;
                handoffTime = tick / 120.0f;
                handoffBallZ = b.pos.z;
                handoffDist = (b.pos - c.pos).Length();
                handoffCarAir = !c.isOnGround;
                // Check ball popped off side wall into reachable air spot
                popped = (b.pos.z >= 380.0f && b.pos.z <= 1750.0f && std::fabs(b.pos.x) < 4020.0f);
                break;
            }
            CarControls cc{};
            cc.throttle = ctrlOut.throttle;
            cc.steer = ctrlOut.steer;
            cc.pitch = ctrlOut.pitch;
            cc.yaw = ctrlOut.yaw;
            cc.roll = ctrlOut.roll;
            cc.jump = ctrlOut.jump;
            cc.boost = ctrlOut.boost;
            cc.handbrake = ctrlOut.handbrake;
            car->controls = cc;
            a->Step(1);
        }

        // Success: script handed off cleanly with ball popped off wall into reachable spot & car airborne within 850 uu
        bool ok = handoff && popped && handoffCarAir && (handoffDist <= 850.0f);
        if (popped) poppedCount++;
        if (ok) {
            successes++;
            sumBallZ += handoffBallZ;
            sumDist += handoffDist;
        }
        delete a;
    }

    std::printf("ScriptedWallSetup validation (%d trials): %d/%d succeeded (%.1f%%), ball popped off wall: %d/%d (%.1f%%)\n",
        TOTAL, successes, TOTAL, 100.0f * successes / TOTAL, poppedCount, TOTAL, 100.0f * poppedCount / TOTAL);
    if (successes > 0) {
        std::printf("  Avg handoff ball_z: %.0f uu | Avg car-ball dist: %.0f uu\n",
            sumBallZ / successes, sumDist / successes);
    }
    return 0;
}
