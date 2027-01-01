// Standalone RocketSim check of the C++ scripted kickoff. Not part of the trainer.
// Build: see docs/scripted_kickoff.md. Usage: test_scripted_kickoff <collision_meshes_dir>
#include "RocketSim.h"
#include "ScriptedKickoff.h"
#include <cstdio>
#include <cmath>

using namespace RocketSim;

static const char* NAMES[] = {"diag_left", "diag_right", "off_left", "off_right", "back"};
static const float SX[] = {-2048, 2048, -256, 256, 0};
static const float SY[] = {-2560, -2560, -3840, -3840, -4608};

int main(int argc, char** argv) {
    RocketSim::Init(argv[1]);
    const float PI = 3.14159265f;
    for (int sp = 0; sp < 5; sp++) {
        for (int team = 0; team < 2; team++) {
            Arena* a = Arena::Create(GameMode::SOCCAR);
            Car* car = a->AddCar(team == 0 ? Team::BLUE : Team::ORANGE);
            a->ResetToRandomKickoff(0);
            CarState st = car->GetState();
            float sx = SX[sp], sy = SY[sp];
            bool diag = sp < 2;
            if (team == 0) {
                st.pos = Vec(sx, sy, 17.f);
                st.rotMat = Angle(diag ? (sx < 0 ? PI / 4 : 3 * PI / 4) : PI / 2, 0, 0).ToRotMat();
            } else {
                st.pos = Vec(-sx, -sy, 17.f);
                st.rotMat = Angle(diag ? (sx < 0 ? PI / 4 + PI : 3 * PI / 4 - PI) : -PI / 2, 0, 0).ToRotMat();
            }
            st.boost = 33.333f;
            car->SetState(st);
            BallState bs = a->ball->GetState();
            bs.pos = Vec(0, 0, 93.15f); bs.vel = Vec(0, 0, 0);
            a->ball->SetState(bs);

            ScriptedKickoff::SpeedflipKickoff ko;
            float hitT = -1, landUp = -1; bool wasAir = false;
            for (int i = 0; i < 540 && hitT < 0; i++) {
                CarState cs = car->GetState();
                BallState b = a->ball->GetState();
                ScriptedKickoff::Obs o;
                o.ballPos = {b.pos.x, b.pos.y, b.pos.z};
                o.ballVel = {b.vel.x, b.vel.y, b.vel.z};
                o.carPos = {cs.pos.x, cs.pos.y, cs.pos.z};
                o.carVel = {cs.vel.x, cs.vel.y, cs.vel.z};
                o.carForward = {cs.rotMat.forward.x, cs.rotMat.forward.y, cs.rotMat.forward.z};
                o.carUp = {cs.rotMat.up.x, cs.rotMat.up.y, cs.rotMat.up.z};
                o.carRight = {cs.rotMat.right.x, cs.rotMat.right.y, cs.rotMat.right.z};
                o.onGround = cs.isOnGround;
                o.team = team;
                o.phase = 1;
                ScriptedKickoff::Controls c;
                bool use = ko.Step(o, c);
                CarControls cc;
                cc.throttle = 1; cc.boost = true;
                if (use) {
                    cc.steer = c.steer; cc.pitch = c.pitch; cc.yaw = c.yaw; cc.roll = c.roll;
                    cc.jump = c.jump; cc.boost = c.boost;
                } else {
                    float sgn = team == 1 ? -1.f : 1.f;
                    float err = std::atan2(sgn * b.pos.y - sgn * cs.pos.y, sgn * b.pos.x - sgn * cs.pos.x)
                              - std::atan2(sgn * cs.rotMat.forward.y, sgn * cs.rotMat.forward.x);
                    cc.steer = std::max(-1.f, std::min(1.f, 3.f * ScriptedKickoff::Wrap(err)));
                }
                car->controls = cc;
                a->Step(1);
                cs = car->GetState();
                if (!cs.isOnGround) wasAir = true;
                else if (wasAir && landUp < 0) landUp = cs.rotMat.up.z;
                b = a->ball->GetState();
                if (std::hypot(b.vel.x, b.vel.y) > 50.f) hitT = (i + 1) / 120.f;
            }
            std::printf("%-10s team %d  touch %.3f  land_up %.2f\n", NAMES[sp], team, hitT, landUp);
            delete a;
        }
    }
    return 0;
}
