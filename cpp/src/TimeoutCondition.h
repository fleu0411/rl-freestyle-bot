#pragma once

#include <RLGymCPP/TerminalConditions/TerminalCondition.h>

namespace Freestyle {

class GameTimeoutCondition : public RLGC::TerminalCondition {
public:
    float elapsed = 0.0f;
    float maxTime;

    explicit GameTimeoutCondition(float maxSeconds) : maxTime(maxSeconds) {}

    void Reset(const RLGC::GameState& initialState) override {
        elapsed = 0.0f;
    }

    bool IsTerminal(const RLGC::GameState& currentState) override {
        elapsed += currentState.deltaTime;
        return elapsed >= maxTime;
    }

    bool IsTruncation() override {
        return true;
    }
};

} // namespace Freestyle
