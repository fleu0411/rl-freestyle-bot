#include <RLGymCPP/Framework.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <torch/torch.h>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <vector>

#include "MovementRewards.h"
#include "NextoAction.h"
#include "NextoModel.h"
#include "NextoObs.h"

using namespace RLGC;
using namespace Freestyle;

// Simple ball-chaser baseline opponent (drives toward ball with throttle=1)
static Action SimpleChaseBot(const Player& car, const GameState& state) {
    Vec toBall = state.ball.pos - car.pos;
    float fwdDot = toBall.Dot(car.rotMat.forward);
    float rightDot = toBall.Dot(car.rotMat.right);
    Action a = {};
    a.throttle = (fwdDot >= 0.0f) ? 1.0f : -1.0f;
    a.steer = (rightDot > 50.0f) ? 1.0f : ((rightDot < -50.0f) ? -1.0f : 0.0f);
    a.boost = (fwdDot > 400.0f && std::abs(rightDot) < 300.0f) ? 1.0f : 0.0f;
    return a;
}

int main(int argc, char* argv[]) {
    std::string weightsPath = (argc > 1) ? argv[1] : "/tmp/necto-ref/rlbot-support/Nexto/nexto-model.pt";
    std::string meshesPath = (argc > 2) ? argv[2] : "/workspace/rl-freestyle-bot/collision_meshes";
    bool isCkptDir = std::filesystem::is_directory(weightsPath);

    std::cout << "=== 1. Action Table & Mask Check ===\n";
    NextoAction actionParser;
    if (actionParser.GetActionAmount() != 90) {
        std::cerr << "FAIL: Expected 90 actions, got " << actionParser.GetActionAmount() << "\n";
        return 1;
    }
    GameState dummyState;
    Player dummyPlayer;
    auto mask = actionParser.GetActionMask(dummyPlayer, dummyState);
    int enabledCount = 0;
    for (auto v : mask) enabledCount += (v != 0);
    if (enabledCount != 90) {
        std::cerr << "FAIL: Expected all 90 actions unmasked, got " << enabledCount << "\n";
        return 1;
    }
    std::cout << "PASS: 90 actions, all unmasked.\n";

    std::cout << "=== 2. Model Load & TorchScript Parity Check ===\n";
    GGL::ModelConfig mcfg(GGL::PartialModelConfig{});
    mcfg.numInputs = 957;
    mcfg.numOutputs = 90;
    mcfg.layerSizes = {128};
    NextoPolicyModel model("policy", mcfg, torch::kCPU, 37);
    if (isCkptDir) {
        model.Load(weightsPath, false, false);
        std::cout << "PASS: Loaded fine-tuned checkpoint directory " << weightsPath << "\n";
    } else {
        float maxDiff = model.net->LoadFromTorchScript(weightsPath);
        std::cout << "PASS: Loaded " << weightsPath << " | TorchScript vs native C++ max abs diff = " << maxDiff << "\n";
    }

    // Also test Save / Load roundtrip
    std::filesystem::path tmpDir = "/tmp/nexto_save_test";
    std::filesystem::create_directories(tmpDir);
    model.Save(tmpDir, false);
    NextoPolicyModel model2("policy", mcfg, torch::kCPU, 37);
    model2.Load(tmpDir, false, false);
    {
        torch::NoGradGuard ng;
        auto x = torch::randn({4, 957});
        float diff2 = (model.Forward(x, false) - model2.Forward(x, false)).abs().max().item<float>();
        if (diff2 > 1e-6f) {
            std::cerr << "FAIL: Save/Load roundtrip diff = " << diff2 << "\n";
            return 1;
        }
        std::cout << "PASS: POLICY.lt Save/Load roundtrip diff = " << diff2
                  << " | NEXTO_META.json exists = " << std::filesystem::exists(tmpDir / "NEXTO_META.json") << "\n";
    }

    if (!isCkptDir) {
        std::cout << "=== 2b. Grow-In-Place Parity, Save/Load, Opponent Adapt & Grad Flow ===\n";
        auto testGrowConfig = [&](int eb, int mlpW) -> bool {
            NextoPolicyModel grown("policy", mcfg, torch::kCPU, 37, eb, mlpW);
            float tsDiff = grown.net->LoadFromTorchScript(weightsPath);

            // Check many random obs (batch 256)
            torch::manual_seed(42 + eb * 10 + mlpW);
            auto xRand = torch::randn({256, 957});
            // Realistic key padding mask (last 37 floats: 0 or -1e9)
            auto maskRand = torch::zeros({256, 37});
            maskRand.narrow(1, 35, 2).fill_(-1e9f);
            xRand.narrow(1, 957 - 37, 37).copy_(maskRand);

            float randDiff = 0.0f;
            float probDiff = 0.0f;
            {
                torch::NoGradGuard ng;
                auto origLogits = model.Forward(xRand, false);
                auto grownLogits = grown.Forward(xRand, false);
                randDiff = (origLogits - grownLogits).abs().max().item<float>();
                probDiff = (torch::softmax(origLogits, -1) - torch::softmax(grownLogits, -1)).abs().max().item<float>();
            }

            // Test grow-on-load from original POLICY.lt checkpoint (loadOptim=true)
            NextoPolicyModel grownOnLoad("policy", mcfg, torch::kCPU, 37, eb, mlpW);
            grownOnLoad.Load(tmpDir, false, true);
            float growLoadDiff = 0.0f;
            {
                torch::NoGradGuard ng;
                growLoadDiff = (model.Forward(xRand, false) - grownOnLoad.Forward(xRand, false)).abs().max().item<float>();
            }

            // Test grown Save/Load roundtrip (both exact load and auto-adapt load into base model)
            std::filesystem::path grownDir = "/tmp/nexto_grown_test_" + std::to_string(eb) + "_" + std::to_string(mlpW);
            std::filesystem::create_directories(grownDir);
            grown.Save(grownDir, false);
            NextoPolicyModel reloadedAuto("policy", mcfg, torch::kCPU, 37, 0, 0);
            reloadedAuto.Load(grownDir, false, false);
            float reloadDiff = 0.0f;
            {
                torch::NoGradGuard ng;
                reloadDiff = (grown.Forward(xRand, false) - reloadedAuto.Forward(xRand, false)).abs().max().item<float>();
            }

            // Test frozen-opponent auto-adapt: grown model loading original checkpoint with loadOptim=false
            NextoPolicyModel frozenOpp("policy", mcfg, torch::kCPU, 37, eb, mlpW);
            frozenOpp.Load(tmpDir, false, false);
            float frozenDiff = 0.0f;
            {
                torch::NoGradGuard ng;
                frozenDiff = (model.Forward(xRand, false) - frozenOpp.Forward(xRand, false)).abs().max().item<float>();
            }
            if (frozenOpp.arch.extraBlocks != 0 || frozenOpp.arch.extraMlpWidth != 0) {
                std::cerr << "FAIL: Frozen opponent did not adapt back to original size!\n";
                return false;
            }

            // Test gradient flow into new output projections on step 1
            grown.zero_grad();
            auto outGradTest = grown.Forward(xRand.narrow(0, 0, 16), false);
            auto loss = outGradTest.pow(2).mean();
            loss.backward();
            float extraOutGradNorm = 0.0f;
            if (eb > 0) {
                extraOutGradNorm = grown.net->extra_blocks[0]->out_proj->weight.grad().abs().max().item<float>()
                                 + grown.net->extra_blocks[0]->linear2->weight.grad().abs().max().item<float>();
            }
            float mlpGradNorm = 0.0f;
            if (mlpW > 0) {
                mlpGradNorm = grown.net->extra_mlp_lin2->weight.grad().abs().max().item<float>();
            }

            std::cout << "  [extra_blocks=" << eb << ", extra_mlp_width=" << mlpW
                      << ", params=" << grown.net->CountParams() << "] "
                      << "tsDiff=" << tsDiff << " randLogitDiff=" << randDiff
                      << " randProbDiff=" << probDiff << " growLoadDiff=" << growLoadDiff
                      << " reloadDiff=" << reloadDiff << " frozenDiff=" << frozenDiff
                      << " extraGradMax=" << extraOutGradNorm << " mlpGradMax=" << mlpGradNorm << "\n";

            if (randDiff > 1e-5f || growLoadDiff > 1e-5f || reloadDiff > 1e-6f || frozenDiff > 1e-6f) {
                std::cerr << "FAIL: Grow-in-place parity exceeded threshold!\n";
                return false;
            }
            if ((eb > 0 && extraOutGradNorm <= 0.0f) || (mlpW > 0 && mlpGradNorm <= 0.0f)) {
                std::cerr << "FAIL: Zero gradients into grown output projections!\n";
                return false;
            }
            return true;
        };

        if (!testGrowConfig(2, 0) || !testGrowConfig(2, 512)) {
            return 1;
        }
        std::cout << "PASS: All grow-in-place parity, save/load, opponent-adapt, and gradient-flow checks passed!\n";
    }

    std::cout << "=== 3. Plain Flip != Dash Check ===\n";
    {
        MovementRewards mr(8.0f / 120.0f);
        GameState s0;
        Player p0 = {};
        p0.carId = 1;
        p0.pos = Vec(0, 0, 17);
        p0.vel = Vec(0, 900, 0);
        p0.rotMat.forward = Vec(0, 1, 0);
        p0.rotMat.up = Vec(0, 0, 1);
        p0.isOnGround = true;
        p0.wheelsWithContact[0] = p0.wheelsWithContact[1] = p0.wheelsWithContact[2] = p0.wheelsWithContact[3] = true;
        s0.players.push_back(p0);
        mr.Reset(s0);

        // Simulate a plain ground flip (nose-down landing then speedflip acceleration)
        std::unordered_map<uint32_t, MovementTerms> terms;
        std::unordered_map<uint32_t, MovementEvents> evs;
        GameState s1 = s0;
        s1.players[0].isFlipping = true;
        s1.players[0].hasFlipped = true;
        s1.players[0].vel = Vec(0, 1450, 0); // +550 uu/s from flip
        s1.players[0].pos = Vec(0, 100, 30);
        mr.Compute(s1, terms, evs);
        if (evs[1].zap_dash != 0 || evs[1].wave_dash != 0 || terms[1].zap_dash != 0.0f || terms[1].wave_dash != 0.0f) {
            std::cerr << "FAIL: Plain flip triggered dash reward!\n";
            return 1;
        }
        std::cout << "PASS: Plain flip produced 0 zap_dash and 0 wave_dash.\n";
    }

    std::cout << "=== 4. RocketSim Sanity Match: Nexto (Blue) vs SimpleChaseBot (Orange) ===\n";
    if (!std::filesystem::exists(meshesPath)) {
        std::cout << "SKIP: Collision meshes not found at " << meshesPath << "\n";
        return 0;
    }

    RocketSim::Init(meshesPath);
    NextoObsBuilder obsBuilder(2);
    KickoffState kickoffSetter;

    const int numMatches = 6;
    const int stepsPerMatch = 900; // 900 steps * (8/120)s = 60 seconds per match
    const int tickSkip = 8;

    int nextoGoals = 0;
    int oppGoals = 0;
    int nextoTouches = 0;
    int oppTouches = 0;
    int nextoAirTouches = 0;
    int nextoWaveDashes = 0;
    int nextoZapDashes = 0;
    double speedSum = 0.0;
    int totalSteps = 0;

    torch::NoGradGuard ng;
    for (int m = 0; m < numMatches; ++m) {
        auto arena = Arena::Create(GameMode::SOCCAR);
        arena->AddCar(Team::BLUE);
        arena->AddCar(Team::ORANGE);
        kickoffSetter.ResetArena(arena);

        GameState prevState;
        GameState curState(arena);
        MovementRewards mr(8.0f / 120.0f);
        mr.Reset(curState);

        Action prevBlue = {};
        Action prevOrange = {};

        for (int step = 0; step < stepsPerMatch; ++step) {
            int blueIdx = (curState.players[0].team == Team::BLUE) ? 0 : 1;
            int orangeIdx = 1 - blueIdx;

            curState.players[blueIdx].prevAction = prevBlue;
            auto obsVec = obsBuilder.BuildObs(curState.players[blueIdx], curState);
            auto obsTensor = torch::from_blob(obsVec.data(), {1, (int64_t)obsVec.size()}, torch::kFloat32);
            auto logits = model.Forward(obsTensor, false);
            int actIdx = logits.argmax(1).item<int>(); // greedy beta=1 like RLBot Nexto
            Action blueAct = actionParser.ParseAction(actIdx, curState.players[blueIdx], curState);
            Action orangeAct = SimpleChaseBot(curState.players[orangeIdx], curState);

            // Apply actions by carId so unordered_set order never swaps teams
            Car* blueCar = arena->GetCar(curState.players[blueIdx].carId);
            Car* orangeCar = arena->GetCar(curState.players[orangeIdx].carId);
            blueCar->controls = (CarControls)blueAct;
            orangeCar->controls = (CarControls)orangeAct;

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
            speedSum += SafeNorm(curState.players[blueIdx].vel);
            if (curState.players[blueIdx].ballTouchedStep) {
                nextoTouches++;
                if (!curState.players[blueIdx].isOnGround && curState.ball.pos.z > 200.0f)
                    nextoAirTouches++;
            }
            if (curState.players[orangeIdx].ballTouchedStep) {
                oppTouches++;
            }

            std::unordered_map<uint32_t, MovementTerms> mt;
            std::unordered_map<uint32_t, MovementEvents> me;
            mr.Compute(curState, mt, me);
            nextoWaveDashes += me[curState.players[blueIdx].carId].wave_dash;
            nextoZapDashes += me[curState.players[blueIdx].carId].zap_dash;

            if (scored) {
                if (scoredBy == Team::BLUE) nextoGoals++;
                else oppGoals++;
                kickoffSetter.ResetArena(arena);
                curState = GameState(arena);
                mr.Reset(curState);
                prevBlue = {};
                prevOrange = {};
            }
        }
        delete arena;
    }

    double simMinutes = (totalSteps * (tickSkip / 120.0)) / 60.0;
    std::cout << "Simulated " << simMinutes << " minutes (" << totalSteps << " steps) across " << numMatches << " matches:\n"
              << "  Nexto Goals:      " << nextoGoals << " (" << (nextoGoals / simMinutes) << "/min)\n"
              << "  SimpleBot Goals:  " << oppGoals << " (" << (oppGoals / simMinutes) << "/min)\n"
              << "  Nexto Touches:    " << nextoTouches << " (" << (nextoTouches / simMinutes) << "/min)\n"
              << "  SimpleBot Touches:" << oppTouches << " (" << (oppTouches / simMinutes) << "/min)\n"
              << "  Nexto Air Touches:" << nextoAirTouches << "\n"
              << "  Nexto Avg Speed:  " << (speedSum / totalSteps) << " uu/s\n"
              << "  Nexto WaveDashes: " << nextoWaveDashes << " | ZapDashes: " << nextoZapDashes << "\n";

    if (nextoTouches < 20 || nextoGoals <= oppGoals) {
        std::cerr << "WARN/FAIL: Nexto did not clearly outperform SimpleChaseBot! Check obs/action parity.\n";
        return 1;
    }
    std::cout << "PASS: Nexto obs/action/model parity validated in RocketSim!\n";
    return 0;
}
