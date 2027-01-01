#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/DefaultObs.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <GigaLearnCPP/Learner.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "Helpers.h"
#include "NextoAction.h"
#include "NextoModel.h"
#include "NextoObs.h"

using namespace RLGC;
using namespace Freestyle;

static torch::nn::Sequential BuildPolicySeq(int obsDim, int nActions) {
    torch::nn::Sequential seq;
    int sizes[3] = {512, 512, 512};
    int last = obsDim;
    for (int s : sizes) {
        seq->push_back(torch::nn::Linear(last, s));
        seq->push_back(torch::nn::LayerNorm(torch::nn::LayerNormOptions({(int64_t)s})));
        seq->push_back(torch::nn::ReLU());
        last = s;
    }
    seq->push_back(torch::nn::Linear(last, nActions));
    return seq;
}

static Action SimpleChaseAction(const Player& car, const GameState& state) {
    Vec toBall = state.ball.pos - car.pos;
    float dist = SafeNorm2D(toBall);
    float fwdDot = toBall.x * car.rotMat.forward.x + toBall.y * car.rotMat.forward.y;
    float rightDot = toBall.x * car.rotMat.right.x + toBall.y * car.rotMat.right.y;
    float angle = std::atan2(rightDot, fwdDot);
    float steer = std::clamp(angle * 2.5f, -1.0f, 1.0f);
    Action a = {};
    a.throttle = 1.0f;
    a.steer = steer;
    a.yaw = steer;
    a.boost = (std::abs(angle) < 0.25f && dist > 600.0f && car.boost > 5.0f) ? 1.0f : 0.0f;
    return a;
}

static Action InferPolicyAction(torch::nn::Sequential& seq, DefaultObs& obsBuilder, DefaultAction& actionParser, const Player& p, const GameState& state) {
    FList obsVec = obsBuilder.BuildObs(p, state);
    auto maskVec = actionParser.GetActionMask(p, state);
    torch::NoGradGuard ng;
    auto x = torch::from_blob(obsVec.data(), {1, (int64_t)obsVec.size()}, torch::kFloat32).clone();
    auto logits = seq->forward(x).squeeze(0);
    auto masked = logits.clone();
    int nActions = actionParser.GetActionAmount();
    for (int a = 0; a < nActions; ++a) {
        if (!maskVec[a]) masked[a] = -1e9f;
    }
    int idx = (int)masked.argmax().item<int64_t>();
    return actionParser.ParseAction(idx, p, state);
}

static Action InferNextoAction(NextoPolicyModel& model, NextoObsBuilder& obsBuilder, NextoAction& actionParser, const Player& p, const GameState& state) {
    FList obsVec = obsBuilder.BuildObs(p, state);
    torch::NoGradGuard ng;
    auto x = torch::from_blob(obsVec.data(), {1, (int64_t)obsVec.size()}, torch::kFloat32);
    auto logits = model.Forward(x, false).squeeze(0);
    int idx = (int)logits.argmax().item<int64_t>();
    return actionParser.ParseAction(idx, p, state);
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: eval_league <meshes_dir> <candidate_ckpt> <chaser|nexto:model.pt|opp_ckpt> [games] [seconds_per_game]\n";
        return 1;
    }
    torch::set_num_threads(4);
    RocketSim::Init(argv[1]);
    std::filesystem::path candDir = argv[2];
    std::string oppArg = argv[3];
    int numGames = (argc >= 5) ? std::stoi(argv[4]) : 12;
    int matchSeconds = (argc >= 6) ? std::stoi(argv[5]) : 45;

    DefaultObs obsBuilder;
    DefaultAction actionParser;
    KickoffState kickoff;
    int nActions = actionParser.GetActionAmount();

    auto candSeq = BuildPolicySeq(89, nActions);
    {
        std::ifstream in(candDir / "POLICY.lt", std::ios::binary);
        torch::load(candSeq, in, torch::kCPU);
    }
    candSeq->eval();

    bool oppIsChaser = (oppArg == "chaser");
    bool oppIsNexto = (oppArg.rfind("nexto:", 0) == 0);
    bool oppIsPolicy = (!oppIsChaser && !oppIsNexto);

    torch::nn::Sequential oppSeq;
    std::unique_ptr<NextoPolicyModel> nextoModel;
    std::unique_ptr<NextoObsBuilder> nextoObs;
    std::unique_ptr<NextoAction> nextoAction;

    if (oppIsPolicy) {
        oppSeq = BuildPolicySeq(89, nActions);
        std::ifstream in(std::filesystem::path(oppArg) / "POLICY.lt", std::ios::binary);
        torch::load(oppSeq, in, torch::kCPU);
        oppSeq->eval();
    } else if (oppIsNexto) {
        std::string nextoPath = oppArg.substr(6);
        GGL::ModelConfig mcfg(GGL::PartialModelConfig{});
        mcfg.numInputs = 957;
        mcfg.numOutputs = 90;
        mcfg.layerSizes = {128};
        nextoModel = std::make_unique<NextoPolicyModel>("policy", mcfg, torch::kCPU, 37);
        if (std::filesystem::is_directory(nextoPath))
            nextoModel->Load(nextoPath, false, false);
        else
            nextoModel->net->LoadFromTorchScript(nextoPath);
        nextoObs = std::make_unique<NextoObsBuilder>(2);
        nextoAction = std::make_unique<NextoAction>();
    }

    const int tickSkip = 8;
    const float dt = (float)tickSkip / 120.0f;
    const int stepsPerGame = (matchSeconds * 120) / tickSkip;

    int totalSteps = 0, postKSteps = 0;
    int touches = 0, postKTouches = 0;
    int goalsFor = 0, goalsAgainst = 0;
    int wins = 0, losses = 0, draws = 0;
    int flips = 0, wallSteps = 0, towardSteps = 0;
    double distSum = 0.0;

    auto arena = Arena::Create(GameMode::SOCCAR);
    arena->AddCar(Team::BLUE);
    arena->AddCar(Team::ORANGE);

    for (int g = 0; g < numGames; ++g) {
        bool candIsOrange = (g % 2 == 0);
        Team candTeam = candIsOrange ? Team::ORANGE : Team::BLUE;
        kickoff.ResetArena(arena);
        GameState state(arena);
        int gFor = 0, gAgainst = 0;
        int kickoffStep = 0;
        bool prevFlip = false;
        uint64_t lastHitTick = 0;
        std::vector<Action> actions(2);
        Action prevBlue = {}, prevOrange = {};

        for (int step = 0; step < stepsPerGame; ++step) {
            int blueIdx = (state.players[0].team == Team::BLUE) ? 0 : 1;
            int orangeIdx = 1 - blueIdx;
            int candIdx = candIsOrange ? orangeIdx : blueIdx;
            int oppIdx = 1 - candIdx;

            state.players[blueIdx].prevAction = prevBlue;
            state.players[orangeIdx].prevAction = prevOrange;

            actions[candIdx] = InferPolicyAction(candSeq, obsBuilder, actionParser, state.players[candIdx], state);
            if (oppIsChaser) {
                actions[oppIdx] = SimpleChaseAction(state.players[oppIdx], state);
            } else if (oppIsNexto) {
                actions[oppIdx] = InferNextoAction(*nextoModel, *nextoObs, *nextoAction, state.players[oppIdx], state);
            } else {
                actions[oppIdx] = InferPolicyAction(oppSeq, obsBuilder, actionParser, state.players[oppIdx], state);
            }

            for (size_t i = 0; i < state.players.size(); ++i) {
                for (auto* car : arena->_cars) {
                    if (car->id == state.players[i].carId) {
                        car->controls = (CarControls)actions[i];
                        break;
                    }
                }
            }
            bool scored = false;
            Team scoredBy = Team::BLUE;
            state.ResetBeforeStep();
            for (int t = 0; t < tickSkip; ++t) {
                arena->Step(1);
                if (arena->IsBallScored()) {
                    scored = true;
                    scoredBy = (arena->ball->GetState().pos.y > 0) ? Team::BLUE : Team::ORANGE;
                    break;
                }
            }
            GameState nextState;
            nextState.UpdateFromArena(arena, actions, &state);
            state = std::move(nextState);
            prevBlue = actions[blueIdx];
            prevOrange = actions[orangeIdx];

            totalSteps++;
            kickoffStep++;
            const Player& cp = state.players[candIdx];
            bool touched = false;
            for (auto* car : arena->_cars) {
                if (car->id == cp.carId) {
                    auto cs = car->GetState();
                    if (cs.ballHitInfo.isValid && cs.ballHitInfo.tickCountWhenHit != lastHitTick) {
                        touched = true;
                        lastHitTick = cs.ballHitInfo.tickCountWhenHit;
                    }
                    break;
                }
            }
            if (touched) {
                touches++;
                if (kickoffStep > 45) postKTouches++;
            }
            if (kickoffStep > 45) {
                postKSteps++;
                distSum += SafeNorm(cp.pos - state.ball.pos);
                Vec toBall = SafeUnit(state.ball.pos - cp.pos);
                if (cp.vel.Dot(toBall) > 200.0f) towardSteps++;
                if (IsOnWall(cp)) wallSteps++;
            }
            if (cp.isFlipping && !prevFlip) flips++;
            prevFlip = cp.isFlipping;

            if (scored) {
                if (scoredBy == candTeam) { goalsFor++; gFor++; }
                else { goalsAgainst++; gAgainst++; }
                kickoff.ResetArena(arena);
                state = GameState(arena);
                prevBlue = {};
                prevOrange = {};
                prevFlip = false;
                lastHitTick = 0;
                kickoffStep = 0;
            }
        }
        if (gFor > gAgainst) wins++;
        else if (gAgainst > gFor) losses++;
        else draws++;
    }
    delete arena;

    std::string oppName = oppIsChaser ? "chaser" : (oppIsNexto ? "nexto" : std::filesystem::path(oppArg).filename().string());
    double simMin = std::max(0.01, (double)totalSteps * dt / 60.0);
    double pkMin = std::max(0.01, (double)postKSteps * dt / 60.0);
    double winScore = (double)(goalsFor - goalsAgainst) / (double)std::max(1, numGames);
    std::cout << std::fixed << std::setprecision(3)
              << "{\"ckpt\":\"" << candDir.filename().string() << "\""
              << ",\"opponent\":\"" << oppName << "\""
              << ",\"games\":" << numGames
              << ",\"episodes\":" << numGames
              << ",\"goals_for\":" << goalsFor
              << ",\"goals_against\":" << goalsAgainst
              << ",\"wins\":" << wins
              << ",\"losses\":" << losses
              << ",\"draws\":" << draws
              << ",\"goal_diff_per_ep\":" << winScore
              << ",\"touches_per_min\":" << (touches / simMin)
              << ",\"post_kickoff_touches_per_min\":" << (postKTouches / pkMin)
              << ",\"avg_dist_uu\":" << (distSum / std::max(1, postKSteps))
              << ",\"toward_ball_pct\":" << (100.0 * towardSteps / std::max(1, postKSteps))
              << ",\"wall_time_pct\":" << (100.0 * wallSteps / std::max(1, postKSteps))
              << ",\"flips_per_min\":" << (flips / simMin)
              << "}\n";
    return 0;
}
