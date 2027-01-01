#pragma once
// Hard-coded speed flip kickoff for Fleu Bot (C++ twin of rlbot_bot/scripted_kickoff.py).
//
// Header-only and NOT wired into the trainer. See docs/scripted_kickoff.md for
// how to enable it. Call Step() once per physics tick (120 Hz) for each car.
// It returns true and fills `out` while the script owns the car; false means
// the learned policy's action should be used.
//
// Orange is mirrored into the blue frame (180 degree rotation), so one set of
// parameters serves both teams. Controls are car-relative and need no mirroring.

#include <cmath>
#include <string>
#include <algorithm>

namespace ScriptedKickoff {

constexpr float TICK = 1.0f / 120.0f;

enum class Spawn { None, DiagLeft, DiagRight, OffLeft, OffRight, Back };

struct Controls {
    float throttle = 1.f, steer = 0.f, pitch = 0.f, yaw = 0.f, roll = 0.f;
    bool jump = false, boost = true, handbrake = false;
};

struct Vec3 { float x = 0, y = 0, z = 0; };

struct Obs {
    Vec3 ballPos, ballVel;
    Vec3 carPos, carVel;
    Vec3 carForward, carUp, carRight;
    bool onGround = true;
    int team = 0;             // 0 blue, 1 orange
    // Optional phase hint: -1 unknown, 0 countdown, 1 kickoff, 2 other (active etc.)
    int phase = -1;
};

struct Params {
    float steer, steerTime, jumpAt, side, aimOffset;
};

inline Params ParamsFor(Spawn s) {
    switch (s) {
        case Spawn::DiagLeft:  return {-0.25f, 0.30f, 0.35f, +1.f,  40.f};
        case Spawn::DiagRight: return {+0.25f, 0.30f, 0.35f, -1.f, -40.f};
        case Spawn::OffLeft:   return {+0.25f, 0.30f, 0.35f, -1.f,   0.f};
        case Spawn::OffRight:  return {-0.25f, 0.30f, 0.35f, +1.f,   0.f};
        case Spawn::Back:      return {+0.25f, 0.40f, 0.40f, -1.f,   0.f};
        default:               return {0.f, 0.f, 0.35f, 1.f, 0.f};
    }
}

inline Spawn ClassifySpawn(float x, float y) {
    struct S { Spawn s; float x, y; };
    static const S list[] = {
        {Spawn::DiagLeft, -2048.f, -2560.f}, {Spawn::DiagRight, 2048.f, -2560.f},
        {Spawn::OffLeft, -256.f, -3840.f},   {Spawn::OffRight, 256.f, -3840.f},
        {Spawn::Back, 0.f, -4608.f},
    };
    Spawn best = Spawn::None; float bestD = 1e9f;
    for (auto& e : list) {
        float d = std::hypot(x - e.x, y - e.y);
        if (d < bestD) { bestD = d; best = e.s; }
    }
    return bestD < 400.f ? best : Spawn::None;
}

inline float Wrap(float a) {
    const float PI = 3.14159265358979f;
    while (a > PI) a -= 2 * PI;
    while (a < -PI) a += 2 * PI;
    return a;
}

class SpeedflipKickoff {
public:
    float timeout = 2.5f;
    bool active = false;
    bool finished = false;
    bool armed = false;
    int tick = 0;
    Spawn spawn = Spawn::None;
    std::string reason;

    void Reset() { active = false; finished = false; armed = false; tick = 0; spawn = Spawn::None; reason.clear(); }
    float Time() const { return tick * TICK; }

    // Returns true if `out` should override the policy this tick.
    bool Step(const Obs& in, Controls& out) {
        float s = (in.team == 1) ? -1.f : 1.f;
        auto mir = [s](Vec3 v) { return Vec3{s * v.x, s * v.y, v.z}; };
        Vec3 bp = mir(in.ballPos), bv = mir(in.ballVel), cp = mir(in.carPos), cv = mir(in.carVel);
        Vec3 fw = mir(in.carForward);

        bool waiting = std::hypot(bp.x, bp.y) < 60.f && std::sqrt(bv.x * bv.x + bv.y * bv.y + bv.z * bv.z) < 80.f;

        if (in.phase == 0) { // countdown
            if (waiting) { active = false; finished = false; armed = true; }
            return false;
        }
        if (in.phase == 2 && !active) return false;

        if (!active) {
            if (!waiting) { finished = false; return false; }
            if (finished) return false;
            Spawn sp = ClassifySpawn(cp.x, cp.y);
            if (sp == Spawn::None) return false;
            float speed = std::sqrt(cv.x * cv.x + cv.y * cv.y + cv.z * cv.z);
            if (in.phase != 1 && !armed && speed > 50.f) return false;
            active = true; armed = false; tick = 0; spawn = sp;
        }

        bool ballMoved = std::hypot(bp.x, bp.y) > 120.f || std::hypot(bv.x, bv.y) > 150.f;
        if (ballMoved) return Finish("ball touched or moved");
        if (Time() >= timeout) return Finish("timeout");

        out = ControlsFor(bp, cp, fw, in.onGround);
        tick += 1;
        return true;
    }

private:
    bool Finish(const char* r) { active = false; finished = true; reason = r; return false; }

    Controls ControlsFor(Vec3 bp, Vec3 cp, Vec3 fw, bool onGround) {
        Params p = ParamsFor(spawn);
        float t = Time();
        Controls c;
        float tx = bp.x + p.aimOffset;
        float desired = std::atan2(bp.y - cp.y, tx - cp.x);
        float heading = std::atan2(fw.y, fw.x);
        float err = Wrap(desired - heading);
        float steerToTarget = std::max(-1.f, std::min(1.f, 3.f * err));

        const float jumpHold = 0.05f, jumpRelease = 0.025f;
        float j1End = p.jumpAt + jumpHold;
        float dodgeAt = j1End + jumpRelease;
        float dodgeEnd = dodgeAt + TICK;

        if (t < p.jumpAt) {
            c.steer = (t < p.steerTime) ? p.steer : steerToTarget;
            return c;
        }
        if (t < j1End) { c.jump = true; return c; }
        if (t < dodgeAt) return c;
        if (t < dodgeEnd) { c.jump = true; c.pitch = -1.f; c.yaw = p.side; return c; }

        c.pitch = 1.f;
        if (t < dodgeEnd + 0.75f) c.roll = p.side;
        if (onGround) { c.steer = steerToTarget; c.pitch = 0.f; }
        return c;
    }
};

} // namespace ScriptedKickoff
