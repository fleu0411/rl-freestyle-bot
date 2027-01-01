#include "ExternalOpponent.h"
#include "NextoAction.h"
#include "NextoModel.h"
#include "NextoObs.h"
#include "PublicOpponentObs.h"
#include "SeerPolicy.h"
#include <torch/cuda.h>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace Freestyle {
ExternalOpponentHooks& ExternalOpponent() {
    static ExternalOpponentHooks hooks;
    return hooks;
}
}

namespace {
using namespace Freestyle;
enum Kind { NEXTO = 0, NECTO = 1, SEER = 2 };

std::unique_ptr<Freestyle::NextoPolicyModel> g_model;
std::unique_ptr<Freestyle::NextoObsBuilder> g_obs;
std::unique_ptr<Freestyle::NextoAction> g_parser;
std::unique_ptr<torch::jit::script::Module> g_necto;
std::unique_ptr<Freestyle::SeerPolicy> g_seer;
Kind g_active = NEXTO;
float g_nextoChance = 0, g_nectoChance = 0, g_seerChance = 0;
int g_counts[3] = {};
std::vector<PublicOpponentHistory> g_history;
torch::Device g_device = torch::kCPU;
std::string g_nextoPath;

const char* Name(Kind k) { return k == NEXTO ? "Nexto" : k == NECTO ? "Necto" : "Seer"; }

float EnvFloat(const char* name, float fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    size_t used = 0;
    std::string s(v);
    float f = std::stof(s, &used);
    if (used != s.size() || !std::isfinite(f) || f < 0 || f > 1)
        throw std::runtime_error(std::string("Invalid probability in ") + name);
    return f;
}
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
        g_nextoChance = chance;
        g_nextoPath = path;
        std::cout << "[ExternalOpponent] Frozen original Nexto loaded from " << path << " (chance " << chance << ")\n";
        return true;
    } catch (const std::exception& e) {
        std::cout << "[ExternalOpponent] Failed to load Nexto: " << e.what() << "\n";
        g_model.reset();
        ExternalOpponent().enabled = false;
        return false;
    }
}

void LoadAdditionalExternalOpponents() {
    const char* necto = std::getenv("FROZEN_NECTO_MODEL");
    const char* seer = std::getenv("FROZEN_SEER_MODEL");
    bool useNecto = necto && *necto, useSeer = seer && *seer;
    if (!useNecto && !useSeer) return;
    torch::NoGradGuard ng;
    if (!g_model) throw std::runtime_error("Additional external opponents require the Nexto opponent to be loaded");
    const char* dev = std::getenv("FROZEN_OPPONENTS_DEVICE");
    std::string requested = dev && *dev ? dev : "auto";
    if (requested != "auto" && requested != "cpu" && requested != "cuda")
        throw std::runtime_error("FROZEN_OPPONENTS_DEVICE must be auto, cpu or cuda");
    g_device = requested == "cuda" || (requested == "auto" && torch::cuda::is_available())
        ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);

    float nc = useNecto ? EnvFloat("FROZEN_NECTO_CHANCE", 0.10f) : 0.0f;
    float sc = useSeer ? EnvFloat("FROZEN_SEER_CHANCE", 0.06f) : 0.0f;
    if (g_nextoChance + nc + sc > 1.0f)
        throw std::runtime_error("External opponent probabilities sum to more than 1");

    if (useNecto) {
        g_necto = std::make_unique<torch::jit::script::Module>(torch::jit::load(necto, torch::kCPU));
        g_necto->eval();
        g_necto->to(g_device);
        for (auto p : g_necto->parameters()) p.set_requires_grad(false);
    }
    if (useSeer) {
        g_seer = std::make_unique<SeerPolicy>();
        g_seer->Load(seer, g_device);
    }
    g_nectoChance = nc;
    g_seerChance = sc;
    ExternalOpponent().chance = g_nextoChance + nc + sc;
    std::cout << "[ExternalOpponent] Mix: Nexto " << g_nextoChance << ", Necto " << nc
              << ", Seer " << sc << " (additional opponents on " << g_device << ")\n";
}
}

int ExternalOpponent_SelectImpl(float roll) {
    auto& eo = Freestyle::ExternalOpponent();
    bool use = eo.enabled && roll < eo.chance;
    if (!use) eo.controls.clear();
    g_history.clear();
    if (use) {
        if (roll < g_nextoChance) g_active = NEXTO;
        else if (roll < g_nextoChance + g_nectoChance) g_active = NECTO;
        else g_active = SEER;
        ++g_counts[g_active];
        if (g_necto || g_seer)
            std::cout << "[ExternalOpponent] Iteration opponent: " << Name(g_active)
                      << " (counts Nexto=" << g_counts[NEXTO] << " Necto=" << g_counts[NECTO]
                      << " Seer=" << g_counts[SEER] << ")\n";
    }
    return use ? 1 : 0;
}

void ExternalOpponent_ActImpl(const std::vector<RLGC::GameState>& states, const std::vector<int>& arenaPlayerStartIdx, const uint8_t* oldMask, int numPlayers) {
    auto& eo = Freestyle::ExternalOpponent();
    eo.controls.clear();
    if (!g_model) return;
    torch::NoGradGuard ng;
    std::vector<float> batch;
    std::vector<std::pair<int,int>> who;
    int obsSize = 0;
    if (g_history.size() != states.size()) g_history.assign(states.size(), PublicOpponentHistory{});

    for (size_t a = 0; a < states.size(); ++a) {
        const auto& gs = states[a];
        int start = arenaPlayerStartIdx[a];
        for (size_t i = 0; i < gs.players.size(); ++i) {
            int g = start + (int)i;
            if (g >= numPlayers || !oldMask[g]) continue;
            std::vector<float> obs;
            if (g_active == NEXTO) {
                auto o = g_obs->BuildObs(gs.players[i], gs);
                obs.assign(o.begin(), o.end());
            } else if (g_active == NECTO) {
                Freestyle::NectoObsBuilder builder;
                obs = builder.Build(gs.players[i], gs, g_history[a]);
            } else {
                Freestyle::SeerObsBuilder builder;
                obs = builder.Build(gs.players[i], gs, g_history[a]);
            }
            obsSize = (int)obs.size();
            batch.insert(batch.end(), obs.begin(), obs.end());
            who.push_back({(int)a, (int)i});
        }
    }
    if (who.empty()) return;
    int64_t n = (int64_t)who.size();
    auto x = torch::from_blob(batch.data(), {n, (int64_t)obsSize}, torch::kFloat32);
    torch::Tensor actions;
    if (g_active == NECTO) {
        auto q = x.slice(1, 0, NectoObsBuilder::Q).reshape({n, 1, NectoObsBuilder::Q}).to(g_device);
        int kvEnd = NectoObsBuilder::Q + NectoObsBuilder::E * NectoObsBuilder::D;
        auto kv = x.slice(1, NectoObsBuilder::Q, kvEnd).reshape({n, NectoObsBuilder::E, NectoObsBuilder::D}).to(g_device);
        auto mask = x.slice(1, kvEnd, NectoObsBuilder::SIZE).contiguous().to(g_device);
        auto tuple = c10::ivalue::Tuple::create({q, kv, mask});
        auto heads = g_necto->forward({tuple}).toTuple()->elements()[0].toTuple()->elements();
        std::vector<torch::Tensor> chosen;
        for (int j = 0; j < 5; ++j) {
            auto c = heads.at(j).toTensor().reshape({n, -1}).argmax(-1).to(torch::kFloat32);
            chosen.push_back(j < 2 ? c - 1.0f : c);
        }
        auto throttle = chosen[0], steer = chosen[1], handbrake = chosen[4];
        actions = torch::stack({throttle, steer, throttle, steer * (1.0f - handbrake),
            steer * handbrake, chosen[2], chosen[3], handbrake}, 1).to(torch::kCPU).contiguous();
    } else {
        auto logits = g_active == NEXTO ? g_model->Forward(x, false) : g_seer->Logits(x);
        auto idx = logits.argmax(-1).to(torch::kCPU).contiguous();
        const auto& table = g_active == NEXTO ? g_parser->actions : g_seer->actions;
        actions = torch::empty({n, 8}, torch::kFloat32);
        float* dst = actions.data_ptr<float>();
        const int64_t* src = idx.data_ptr<int64_t>();
        for (int64_t k = 0; k < n; ++k)
            for (int j = 0; j < 8; ++j) dst[k * 8 + j] = table.at(src[k])[j];
    }
    const float* data = actions.data_ptr<float>();
    eo.controls.reserve(who.size());
    for (size_t k = 0; k < who.size(); ++k) {
        const auto& gs = states[who[k].first];
        const auto& p = gs.players[who[k].second];
        const float* a = data + k * 8;
        eo.controls[{gs.lastArena, p.carId}] = RLGC::Action(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
        if (g_active != NEXTO)
            std::copy(a, a + 8, g_history[who[k].first].previous.begin());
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
