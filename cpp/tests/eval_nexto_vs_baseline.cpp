#include <RLGymCPP/Framework.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <torch/torch.h>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "MovementRewards.h"
#include "NextoAction.h"
#include "NextoModel.h"
#include "NextoObs.h"

using namespace RLGC;
using namespace Freestyle;

static void PrintUsage(const char* prog) {
    std::cout << "Usage:\n"
              << "  " << prog << " --export-baseline <nexto-model.pt> <out_dir>\n"
              << "  " << prog << " --export-grown <base_pt_or_dir> <out_dir> [--extra-blocks N] [--extra-mlp-width W]\n"
              << "  " << prog << " --cand <cand_ckpt_dir> --base <nexto-model.pt_or_dir> --meshes <meshes_dir> [--matches 16] [--seconds 60]\n";
}

int main(int argc, char* argv[]) {
    std::string exportPt, exportDir;
    std::string exportGrownSrc, exportGrownDir;
    int extraBlocks = 0;
    int extraMlpWidth = 0;
    std::string candPath, basePath, meshesPath = "collision_meshes";
    int numMatches = 16;
    int matchSeconds = 60;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nextVal = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--export-baseline") {
            exportPt = nextVal();
            exportDir = nextVal();
        } else if (a == "--export-grown") {
            exportGrownSrc = nextVal();
            exportGrownDir = nextVal();
        } else if (a == "--extra-blocks") {
            extraBlocks = std::stoi(nextVal());
        } else if (a == "--extra-mlp-width") {
            extraMlpWidth = std::stoi(nextVal());
        } else if (a == "--cand") candPath = nextVal();
        else if (a == "--base") basePath = nextVal();
        else if (a == "--meshes") meshesPath = nextVal();
        else if (a == "--matches") numMatches = std::stoi(nextVal());
        else if (a == "--seconds") matchSeconds = std::stoi(nextVal());
        else { PrintUsage(argv[0]); return 1; }
    }

    torch::set_num_threads(2);
    GGL::ModelConfig mcfg(GGL::PartialModelConfig{});
    mcfg.numInputs = 957;
    mcfg.numOutputs = 90;
    mcfg.layerSizes = {128};

    if (!exportPt.empty()) {
        NextoPolicyModel m("policy", mcfg, torch::kCPU, 37);
        float maxDiff = m.net->LoadFromTorchScript(exportPt);
        std::filesystem::create_directories(exportDir);
        m.Save(exportDir, false);
        std::cout << "Exported baseline Nexto to " << exportDir << " (parity maxDiff=" << maxDiff << ")\n";
        return 0;
    }

    if (!exportGrownSrc.empty()) {
        NextoPolicyModel m("policy", mcfg, torch::kCPU, 37, extraBlocks, extraMlpWidth);
        if (std::filesystem::is_directory(exportGrownSrc)) {
            m.Load(exportGrownSrc, false, true);
        } else {
            float maxDiff = m.net->LoadFromTorchScript(exportGrownSrc);
            std::cout << "Loaded TorchScript into grown model (parity maxDiff=" << maxDiff << ")\n";
        }
        std::filesystem::create_directories(exportGrownDir);
        m.Save(exportGrownDir, false);
        std::cout << "Exported grown Nexto (extra_blocks=" << extraBlocks
                  << ", extra_mlp_width=" << extraMlpWidth
                  << ", params=" << m.net->CountParams() << ") to " << exportGrownDir << "\n";
        return 0;
    }

    if (candPath.empty() || basePath.empty()) {
        PrintUsage(argv[0]);
        return 1;
    }

    NextoPolicyModel candModel("policy", mcfg, torch::kCPU, 37);
    if (std::filesystem::is_directory(candPath))
        candModel.Load(candPath, false, false);
    else
        candModel.net->LoadFromTorchScript(candPath);

    NextoPolicyModel baseModel("policy", mcfg, torch::kCPU, 37);
    if (std::filesystem::is_directory(basePath))
        baseModel.Load(basePath, false, false);
    else
        baseModel.net->LoadFromTorchScript(basePath);

    RocketSim::Init(meshesPath);
    NextoObsBuilder obsBuilder(2);
    NextoAction actionParser;
    KickoffState kickoffSetter;

    const int tickSkip = 8;
    const int stepsPerMatch = (matchSeconds * 120) / tickSkip;

    int candGoals = 0, baseGoals = 0;
    int candWins = 0, baseWins = 0, ties = 0;
    int candTouches = 0, baseTouches = 0;
    int candAirTouches = 0, baseAirTouches = 0;
    int candFlips = 0, baseFlips = 0;
    int candDashes = 0;
    int totalSteps = 0;

    torch::NoGradGuard ng;
    for (int m = 0; m < numMatches; ++m) {
        bool candIsBlue = (m % 2 == 0);
        auto arena = Arena::Create(GameMode::SOCCAR);
        arena->AddCar(Team::BLUE);
        arena->AddCar(Team::ORANGE);
        kickoffSetter.ResetArena(arena);

        GameState prevState;
        GameState curState(arena);
        MovementRewards mr(8.0f / 120.0f);
        mr.Reset(curState);

        Action prevBlue = {}, prevOrange = {};
        bool prevCandFlip = false, prevBaseFlip = false;
        int mCandGoals = 0, mBaseGoals = 0;

        for (int step = 0; step < stepsPerMatch; ++step) {
            int blueIdx = (curState.players[0].team == Team::BLUE) ? 0 : 1;
            int orangeIdx = 1 - blueIdx;
            int candIdx = candIsBlue ? blueIdx : orangeIdx;
            int baseIdx = candIsBlue ? orangeIdx : blueIdx;

            curState.players[blueIdx].prevAction = prevBlue;
            curState.players[orangeIdx].prevAction = prevOrange;

            auto obsCand = obsBuilder.BuildObs(curState.players[candIdx], curState);
            auto obsBase = obsBuilder.BuildObs(curState.players[baseIdx], curState);

            auto tCand = torch::from_blob(obsCand.data(), {1, (int64_t)obsCand.size()}, torch::kFloat32);
            auto tBase = torch::from_blob(obsBase.data(), {1, (int64_t)obsBase.size()}, torch::kFloat32);

            // Stochastic softmax sampling (beta~0.75 / temp=0.6) so identical policies don't lock into deterministic mirror loops
            auto logitsCand = candModel.Forward(tCand, false) / 0.6f;
            auto logitsBase = baseModel.Forward(tBase, false) / 0.6f;
            int actCandIdx = torch::multinomial(torch::softmax(logitsCand, -1), 1).item<int>();
            int actBaseIdx = torch::multinomial(torch::softmax(logitsBase, -1), 1).item<int>();

            Action actCand = actionParser.ParseAction(actCandIdx, curState.players[candIdx], curState);
            Action actBase = actionParser.ParseAction(actBaseIdx, curState.players[baseIdx], curState);

            Action blueAct = candIsBlue ? actCand : actBase;
            Action orangeAct = candIsBlue ? actBase : actCand;

            arena->GetCar(curState.players[blueIdx].carId)->controls = (CarControls)blueAct;
            arena->GetCar(curState.players[orangeIdx].carId)->controls = (CarControls)orangeAct;

            bool scored = false;
            Team scoredBy = Team::BLUE;
            for (int t = 0; t < tickSkip; ++t) {
                arena->Step(1);
                if (arena->IsBallScored()) {
                    scored = true;
                    scoredBy = (arena->ball->GetState().pos.y > 0) ? Team::BLUE : Team::ORANGE;
                    break;
                }
            }

            std::vector<Action> stepActions(2);
            stepActions[blueIdx] = blueAct;
            stepActions[orangeIdx] = orangeAct;

            prevState = curState;
            curState.UpdateFromArena(arena, stepActions, &prevState);
            prevBlue = blueAct;
            prevOrange = orangeAct;
            totalSteps++;

            const auto& cP = curState.players[candIdx];
            const auto& bP = curState.players[baseIdx];
            if (cP.ballTouchedStep) {
                candTouches++;
                if (!cP.isOnGround && curState.ball.pos.z > 200.0f) candAirTouches++;
            }
            if (bP.ballTouchedStep) {
                baseTouches++;
                if (!bP.isOnGround && curState.ball.pos.z > 200.0f) baseAirTouches++;
            }
            if (cP.isFlipping && !prevCandFlip) candFlips++;
            if (bP.isFlipping && !prevBaseFlip) baseFlips++;
            prevCandFlip = cP.isFlipping;
            prevBaseFlip = bP.isFlipping;

            std::unordered_map<uint32_t, MovementTerms> mt;
            std::unordered_map<uint32_t, MovementEvents> me;
            mr.Compute(curState, mt, me);
            candDashes += me[cP.carId].wave_dash + me[cP.carId].zap_dash + me[cP.carId].wall_dash;

            if (scored) {
                bool candScored = (candIsBlue && scoredBy == Team::BLUE) || (!candIsBlue && scoredBy == Team::ORANGE);
                if (candScored) { candGoals++; mCandGoals++; }
                else { baseGoals++; mBaseGoals++; }
                kickoffSetter.ResetArena(arena);
                curState = GameState(arena);
                mr.Reset(curState);
                prevBlue = {};
                prevOrange = {};
                prevCandFlip = prevBaseFlip = false;
            }
        }
        if (mCandGoals > mBaseGoals) candWins++;
        else if (mBaseGoals > mCandGoals) baseWins++;
        else ties++;
        delete arena;
    }

    double simMin = (totalSteps * (tickSkip / 120.0)) / 60.0;
    double goalShare = (candGoals + baseGoals > 0) ? ((double)candGoals / (double)(candGoals + baseGoals)) : 0.5;

    std::cout << std::fixed << std::setprecision(4)
              << "EVAL_JSON: {"
              << "\"cand_goals\": " << candGoals
              << ", \"base_goals\": " << baseGoals
              << ", \"goal_share\": " << goalShare
              << ", \"cand_wins\": " << candWins
              << ", \"base_wins\": " << baseWins
              << ", \"ties\": " << ties
              << ", \"cand_touches_per_min\": " << (candTouches / simMin)
              << ", \"base_touches_per_min\": " << (baseTouches / simMin)
              << ", \"cand_air_touches_per_min\": " << (candAirTouches / simMin)
              << ", \"cand_flips_per_min\": " << (candFlips / simMin)
              << ", \"base_flips_per_min\": " << (baseFlips / simMin)
              << ", \"cand_dashes\": " << candDashes
              << ", \"sim_minutes\": " << simMin
              << "}\n";
    return 0;
}
