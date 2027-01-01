#pragma once
// Frozen external opponents (original Nexto) for our DefaultObs/DefaultAction bot.
// The learner (patched GigaLearn) calls these hooks:
//  - ExternalOpponent_Select: once per iteration, decides whether this iteration's games use the external opponent.
//  - ExternalOpponent_Act: computes the external opponent's controls for the masked opponent players.
// The controls are injected by ExternalActionParser, which replaces the DefaultAction lookup for those cars.
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <RLGymCPP/ActionParsers/DefaultAction.h>

namespace Freestyle {
// RocketSim car IDs are unique only within one arena, so the arena is part of the key.
struct ExternalControlKey {
    const void* arena;
    uint32_t carId;
    bool operator==(const ExternalControlKey& o) const { return arena == o.arena && carId == o.carId; }
};
struct ExternalControlHash {
    size_t operator()(const ExternalControlKey& k) const {
        return std::hash<const void*>()(k.arena) ^ (std::hash<uint32_t>()(k.carId) * 0x9e3779b97f4a7c15ULL);
    }
};
struct ExternalOpponentHooks {
    bool enabled = false;
    float chance = 0.0f;
    std::unordered_map<ExternalControlKey, RLGC::Action, ExternalControlHash> controls;
};
ExternalOpponentHooks& ExternalOpponent();
bool LoadExternalNexto(const std::string& path, float chance);
void LoadAdditionalExternalOpponents();

class ExternalActionParser : public RLGC::DefaultAction {
public:
    RLGC::Action ParseAction(int index, const RLGC::Player& player, const RLGC::GameState& state) override {
        auto& eo = ExternalOpponent();
        if (eo.enabled && !eo.controls.empty()) {
            auto it = eo.controls.find({state.lastArena, player.carId});
            if (it != eo.controls.end()) return it->second;
        }
        return actions[index];
    }
};
} // namespace Freestyle
// Function pointers owned by the patched GigaLearn shared library; the kit assigns them at startup.
extern int (*ExternalOpponent_Select)(float roll);
extern float (*ExternalOpponent_Chance)();
extern void (*ExternalOpponent_Act)(const std::vector<RLGC::GameState>& states, const std::vector<int>& arenaPlayerStartIdx, const uint8_t* oldMask, int numPlayers);
namespace Freestyle { void InstallExternalOpponentHooks(); }
