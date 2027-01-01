#pragma once

#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <vector>

namespace Freestyle {

// Exact 1:1 port of Nexto's 90-action lookup table (NectoAction.make_lookup_table)
// with NO action masking (Nexto was trained and runs in RLBot with all 90 actions legal).
class NextoAction : public RLGC::ActionParser {
public:
    std::vector<RLGC::Action> actions;

    NextoAction() {
        constexpr float R_B[] = { 0.0f, 1.0f };
        constexpr float R_F[] = { -1.0f, 0.0f, 1.0f };

        // Ground (24 actions)
        for (float throttle : R_F) {
            for (float steer : R_F) {
                for (float boost : R_B) {
                    for (float handbrake : R_B) {
                        if (boost == 1.0f && throttle != 1.0f)
                            continue;
                        float thr = (throttle != 0.0f) ? throttle : boost;
                        actions.push_back({ thr, steer, 0.0f, steer, 0.0f, 0.0f, boost, handbrake });
                    }
                }
            }
        }

        // Aerial (66 actions)
        for (float pitch : R_F) {
            for (float yaw : R_F) {
                for (float roll : R_F) {
                    for (float jump : R_B) {
                        for (float boost : R_B) {
                            if (jump == 1.0f && yaw != 0.0f)
                                continue;
                            if (pitch == 0.0f && roll == 0.0f && jump == 0.0f)
                                continue;
                            float handbrake = (jump == 1.0f && (pitch != 0.0f || yaw != 0.0f || roll != 0.0f)) ? 1.0f : 0.0f;
                            actions.push_back({ boost, yaw, pitch, yaw, roll, jump, boost, handbrake });
                        }
                    }
                }
            }
        }
    }

    RLGC::Action ParseAction(int actionIdx, const RLGC::Player& player, const RLGC::GameState& state) override {
        return actions[actionIdx];
    }

    int GetActionAmount() override {
        return (int)actions.size();
    }

    // Nexto does not use action masking.
    std::vector<uint8_t> GetActionMask(const RLGC::Player& player, const RLGC::GameState& state) override {
        return std::vector<uint8_t>(actions.size(), 1);
    }
};

} // namespace Freestyle
