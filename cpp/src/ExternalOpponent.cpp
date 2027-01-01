#include "ExternalOpponent.h"
#include "NextoAction.h"
#include "NextoModel.h"
#include "NextoObs.h"
#include <iostream>
#include <memory>

namespace Freestyle {
ExternalOpponentHooks& ExternalOpponent() {
    static ExternalOpponentHooks hooks;
    return hooks;
}
}

namespace {
std::unique_ptr<Freestyle::NextoPolicyModel> g_model;
std::unique_ptr<Freestyle::NextoObsBuilder> g_obs;
std::unique_ptr<Freestyle::NextoAction> g_parser;
}

namespace Freestyle {
bool LoadExternalNexto(const std::string& path, float chance) {
    try {
        GGL::ModelConfig mcfg(GGL::PartialModelConfig{});
        g_model = std::make_unique<Freestyle::NextoPolicyModel>("policy", mcfg, torch::kCPU, 37);
        g_model->net->LoadFromTorchScript(path);
        g_obs = std::make_unique<Freestyle::NextoObsBuilder>(2);
        g_parser = std::make_unique<Freestyle::NextoAction>();
        ExternalOpponent().enabled = true;
        ExternalOpponent().chance = chance;
        std::cout << "[ExternalOpponent] Frozen original Nexto loaded from " << path << " (chance " << chance << ")\n";
        return true;
    } catch (const std::exception& e) {
        std::cout << "[ExternalOpponent] Failed to load Nexto: " << e.what() << "\n";
        g_model.reset();
        ExternalOpponent().enabled = false;
        return false;
    }
}
}

int ExternalOpponent_SelectImpl(float roll) {
    auto& eo = Freestyle::ExternalOpponent();
    bool use = eo.enabled && roll < eo.chance;
    if (!use) eo.controls.clear();
    return use ? 1 : 0;
}

void ExternalOpponent_ActImpl(const std::vector<RLGC::GameState>& states, const std::vector<int>& arenaPlayerStartIdx, const uint8_t* oldMask, int numPlayers) {
    auto& eo = Freestyle::ExternalOpponent();
    eo.controls.clear();
    if (!g_model) return;
    torch::NoGradGuard ng;
    std::vector<float> batch;
    std::vector<uint32_t> ids;
    std::vector<std::pair<int,int>> who;
    int obsSize = 0;
    for (size_t a = 0; a < states.size(); ++a) {
        const auto& gs = states[a];
        int start = arenaPlayerStartIdx[a];
        for (size_t i = 0; i < gs.players.size(); ++i) {
            int g = start + (int)i;
            if (g >= numPlayers || !oldMask[g]) continue;
            auto obs = g_obs->BuildObs(gs.players[i], gs);
            obsSize = (int)obs.size();
            batch.insert(batch.end(), obs.begin(), obs.end());
            ids.push_back(gs.players[i].carId);
            who.push_back({(int)a, (int)i});
        }
    }
    if (ids.empty()) return;
    auto x = torch::from_blob(batch.data(), {(int64_t)ids.size(), (int64_t)obsSize}, torch::kFloat32);
    auto logits = g_model->Forward(x, false);
    auto idx = logits.argmax(-1).to(torch::kCPU).contiguous();
    for (size_t k = 0; k < ids.size(); ++k) {
        const auto& gs = states[who[k].first];
        const auto& p = gs.players[who[k].second];
        eo.controls[ids[k]] = g_parser->ParseAction((int)idx[k].item<int64_t>(), p, gs);
    }
}

float ExternalOpponent_ChanceImpl() {
    auto& eo = Freestyle::ExternalOpponent();
    return eo.enabled ? eo.chance : 0.0f;
}

namespace Freestyle {
void InstallExternalOpponentHooks() {
    ::ExternalOpponent_Select = &ExternalOpponent_SelectImpl;
    ::ExternalOpponent_Chance = &ExternalOpponent_ChanceImpl;
    ::ExternalOpponent_Act = &ExternalOpponent_ActImpl;
}
}
