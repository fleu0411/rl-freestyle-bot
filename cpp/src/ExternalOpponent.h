#pragma once
// Frozen external opponents (original Nexto) for our DefaultObs/DefaultAction bot.
// The learner (patched GigaLearn) calls these hooks:
//  - ExternalOpponent_Select: once per iteration, decides whether this iteration's games use the external opponent.
//  - ExternalOpponent_Act: computes the external opponent's controls for the masked opponent players.
// The controls are injected by ExternalActionParser, which replaces the DefaultAction lookup for those cars.
#include <cstdint>
#include <unordered_map>
#include <RLGymCPP/ActionParsers/DefaultAction.h>

namespace Freestyle {
struct ExternalOpponentHooks {
    bool enabled = false;
    float chance = 0.0f;
    // carId -> controls chosen by the external bot for the upcoming step
    std::unordered_map<uint32_t, RLGC::Action> controls;
};
ExternalOpponentHooks& ExternalOpponent();
bool LoadExternalNexto(const std::string& path, float chance);



} // namespace Freestyle
namespace Freestyle {
class ExternalActionParser : public RLGC::DefaultAction {
public:
    RLGC::Action ParseAction(int index, const RLGC::Player& player, const RLGC::GameState& state) override {
        auto& eo = ExternalOpponent();
        if (eo.enabled) {
            auto it = eo.controls.find(player.carId);
            if (it != eo.controls.end()) return it->second;
        }
        return actions[index];
    }
};
}

// Function pointers owned by the patched GigaLearn shared library; the kit assigns them at startup.
extern int (*ExternalOpponent_Select)(float roll);
extern float (*ExternalOpponent_Chance)();
extern void (*ExternalOpponent_Act)(const std::vector<RLGC::GameState>& states, const std::vector<int>& arenaPlayerStartIdx, const uint8_t* oldMask, int numPlayers);
namespace Freestyle { void InstallExternalOpponentHooks(); }
