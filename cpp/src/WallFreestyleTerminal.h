#pragma once
// Early terminal conditions for solo wall freestyle training:
// 1. Ball hits the ground (after being airborne, or after grace period on wall-roll starts)
// 2. Car lands on the ground without touching the ball for ~1.5s
// Combined with GoalScoreCondition and GameTimeoutCondition(~9.0s).

#include <RLGymCPP/TerminalConditions/TerminalCondition.h>
#include <cmath>

namespace Freestyle {

class BallHitGroundCondition : public RLGC::TerminalCondition {
public:
    bool ballWasAirborne = false;
    float elapsed = 0.0f;
    float groundZ;
    float airZ;
    float graceSeconds;

    explicit BallHitGroundCondition(float groundZThresh = 112.0f, float airZThresh = 240.0f, float graceSec = 1.4f)
        : groundZ(groundZThresh), airZ(airZThresh), graceSeconds(graceSec) {}

    void Reset(const RLGC::GameState& initialState) override {
        ballWasAirborne = (initialState.ball.pos.z >= airZ);
        elapsed = 0.0f;
    }

    bool IsTerminal(const RLGC::GameState& currentState) override {
        elapsed += currentState.deltaTime;
        const float bz = currentState.ball.pos.z;
        if (bz >= airZ) {
            ballWasAirborne = true;
        }
        if (ballWasAirborne && bz <= groundZ) {
            return true;
        }
        // If a ground-to-wall start never lifted the ball after graceSeconds, end early.
        if (!ballWasAirborne && elapsed >= graceSeconds && bz <= groundZ + 15.0f && currentState.ball.vel.z < 120.0f) {
            return true;
        }
        return false;
    }

    bool IsTruncation() override {
        return false;
    }
};

class CarLandedNoTouchCondition : public RLGC::TerminalCondition {
public:
    float landedTime = 0.0f;
    float maxLandedNoTouch;

    explicit CarLandedNoTouchCondition(float maxSeconds = 1.5f)
        : maxLandedNoTouch(maxSeconds) {}

    void Reset(const RLGC::GameState& initialState) override {
        landedTime = 0.0f;
    }

    bool IsTerminal(const RLGC::GameState& currentState) override {
        if (currentState.players.empty()) return false;
        const auto& car = currentState.players[0];
        if (car.ballTouchedStep) {
            landedTime = 0.0f;
            return false;
        }
        // Car on floor (not side wall): isOnGround and z < 65
        if (car.isOnGround && car.pos.z < 65.0f) {
            landedTime += currentState.deltaTime;
            if (landedTime >= maxLandedNoTouch) {
                return true;
            }
        } else {
            landedTime = 0.0f;
        }
        return false;
    }

    bool IsTruncation() override {
        return false;
    }
};

} // namespace Freestyle
