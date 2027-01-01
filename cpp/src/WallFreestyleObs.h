#pragma once
// Solo-safe DefaultObs that always outputs 89 floats (matching 1v1 DefaultObs
// and rlbot_bot/bot.py) by zero-padding the absent opponent's 19-float block
// when training solo (1 car per arena).

#include <RLGymCPP/ObsBuilders/DefaultObs.h>

namespace Freestyle {

class PaddedDefaultObs : public RLGC::DefaultObs {
public:
    static constexpr size_t TARGET_OBS_DIM = 89;

    using RLGC::DefaultObs::DefaultObs;

    RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override {
        RLGC::FList obs = RLGC::DefaultObs::BuildObs(player, state);
        if (obs.size() < TARGET_OBS_DIM) {
            obs.resize(TARGET_OBS_DIM, 0.0f);
        } else if (obs.size() > TARGET_OBS_DIM) {
            obs.resize(TARGET_OBS_DIM);
        }
        return obs;
    }
};

} // namespace Freestyle
