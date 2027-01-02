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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <torch/cuda.h>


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
              << "  " << prog << " --cand <cand_ckpt_dir> --base <nexto-model.pt_or_dir> --meshes <meshes_dir> [--matches 16] [--seconds 60] [--device cpu|cuda|auto] [--threads 4] [--batch-size 200] [--progress-file path] [--seed N]\n";
}


class EvalWorkers {
public:
    explicit EvalWorkers(int threads) {
        for (int i = 1; i < threads; ++i) {
            workers.emplace_back([this]() {
                int seen = 0;
                std::unique_lock<std::mutex> lock(mu);
                while (true) {
                    cv.wait(lock, [&]() { return stop || generation != seen; });
                    if (stop) return;
                    seen = generation;
                    lock.unlock();
                    Work();
                    lock.lock();
                    if (--busy == 0) doneCv.notify_one();
                }
            });
        }
    }
    ~EvalWorkers() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stop = true;
        }
        cv.notify_all();
        for (auto& w : workers) w.join();
    }
    void Run(int n, const std::function<void(int)>& fn) {
        if (workers.empty()) {
            for (int i = 0; i < n; ++i) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            job = &fn;
            count = n;
            next = 0;
            error = nullptr;
            busy = (int)workers.size();
            ++generation;
        }
        cv.notify_all();
        Work();
        std::unique_lock<std::mutex> lock(mu);
        doneCv.wait(lock, [&]() { return busy == 0; });
        if (error) std::rethrow_exception(error);
    }
private:
    void Work() {
        try {
            while (true) {
                int start = next.fetch_add(4);
                if (start >= count) break;
                int end = std::min(count, start + 4);
                for (int i = start; i < end; ++i) (*job)(i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mu);
            if (!error) error = std::current_exception();
        }
    }
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv, doneCv;
    const std::function<void(int)>* job = nullptr;
    std::atomic<int> next{0};
    int count = 0, generation = 0, busy = 0;
    bool stop = false;
    std::exception_ptr error;
};

struct EvalMatch {
    int index;
    bool candIsBlue;
    Arena* arena = nullptr;
    GameState prevState;
    GameState curState;
    MovementRewards mr{8.0f / 120.0f};
    NextoObsBuilder obsBuilder{2};
    NextoAction actionParser;
    KickoffState kickoffSetter;
    Action prevBlue{}, prevOrange{};
    bool prevCandFlip = false, prevBaseFlip = false;
    int candGoals = 0, baseGoals = 0;
    int candTouches = 0, baseTouches = 0;
    int candAirTouches = 0, baseAirTouches = 0;
    int candFlips = 0, baseFlips = 0;
    int candDashes = 0, totalSteps = 0;

    explicit EvalMatch(int i) : index(i), candIsBlue(i % 2 == 0) {
        arena = Arena::Create(GameMode::SOCCAR);
        arena->AddCar(Team::BLUE);
        arena->AddCar(Team::ORANGE);
        kickoffSetter.ResetArena(arena);
        curState = GameState(arena);
        mr.Reset(curState);
    }
    ~EvalMatch() { delete arena; }
    EvalMatch(const EvalMatch&) = delete;
    EvalMatch& operator=(const EvalMatch&) = delete;
};


int RunEvaluation(int argc, char* argv[]) {
    std::string exportPt, exportDir;
    std::string exportGrownSrc, exportGrownDir;
    int extraBlocks = 0;
    int extraMlpWidth = 0;
    std::string candPath, basePath, meshesPath = "collision_meshes";
    int numMatches = 16;
    int matchSeconds = 60;
    int numThreads = 4;
    int batchSize = 200;
    std::string deviceName = "cpu";
    std::string progressPath;
    bool hasSeed = false;
    uint64_t seed = 0;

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
        else if (a == "--device") deviceName = nextVal();
        else if (a == "--threads") numThreads = std::stoi(nextVal());
        else if (a == "--batch-size") batchSize = std::stoi(nextVal());
        else if (a == "--progress-file") progressPath = nextVal();
        else if (a == "--seed") { seed = std::stoull(nextVal()); hasSeed = true; }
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


    if (numMatches <= 0 || matchSeconds <= 0 || numThreads <= 0 || batchSize <= 0) {
        throw std::runtime_error("--matches, --seconds, --threads and --batch-size must be positive");
    }
    if (deviceName != "cpu" && deviceName != "cuda" && deviceName != "auto") {
        throw std::runtime_error("--device must be cpu, cuda or auto");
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

    torch::InferenceMode inference;
    bool useCuda = false;
    if (deviceName != "cpu") {
        if (torch::cuda::is_available()) {
            useCuda = true;
        } else if (deviceName == "cuda") {
            throw std::runtime_error("CUDA requested but no CUDA device is available");
        } else {
            std::cerr << "EVAL_WARNING: CUDA unavailable; using CPU\n";
        }
    }
    if (useCuda) {
        try {
            // Keep the original evaluator's FP32 precision.
            at::globalContext().setAllowTF32CuBLAS(false);
            at::globalContext().setAllowTF32CuDNN(false);
            candModel.net->to(torch::Device(torch::kCUDA, 0));
            baseModel.net->to(torch::Device(torch::kCUDA, 0));
        } catch (const std::exception& e) {
            if (deviceName == "cuda") throw;
            std::cerr << "EVAL_WARNING: CUDA initialization failed; using CPU: " << e.what() << "\n";
            useCuda = false;
            candModel.net->to(torch::kCPU);
            baseModel.net->to(torch::kCPU);
        }
    }
    torch::Device device = useCuda ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU);
    candModel.net->eval();
    baseModel.net->eval();
    if (hasSeed) torch::manual_seed(seed);

    RocketSim::Init(meshesPath);
    const int tickSkip = 8;
    const int stepsPerMatch = (matchSeconds * 120) / tickSkip;
    if (stepsPerMatch <= 0) throw std::runtime_error("Match duration is too short");

    int candGoals = 0, baseGoals = 0;
    int candWins = 0, baseWins = 0, ties = 0;
    int candTouches = 0, baseTouches = 0;
    int candAirTouches = 0, baseAirTouches = 0;
    int candFlips = 0, baseFlips = 0;
    int candDashes = 0;
    int totalSteps = 0;

    const int threadCount = std::min(numThreads, numMatches);
    EvalWorkers workers(threadCount);
    const auto started = std::chrono::steady_clock::now();
    auto lastReport = started;
    int completedMatches = 0;
    double doneSimSeconds = 0;

    const int obsSize = NextoObsBuilder(2).totalObsSize;
    std::vector<std::unique_ptr<EvalMatch>> matches;
    std::vector<float> candObs, baseObs;

    auto report = [&](bool force) {
        auto now = std::chrono::steady_clock::now();
        if (!force && std::chrono::duration<double>(now - lastReport).count() < 10.0) return;
        lastReport = now;
        double elapsed = std::chrono::duration<double>(now - started).count();
        long long simulated = totalSteps;
        int wu = candWins, lu = baseWins, du = ties, gu = candGoals, gb = baseGoals;
        for (const auto& g : matches) {
            simulated += g->totalSteps;
            gu += g->candGoals;
            gb += g->baseGoals;
        }
        double fraction = (double)simulated / ((double)numMatches * stepsPerMatch);
        double eta = fraction > 0 ? elapsed * (1.0 - fraction) / fraction : 0;
        std::ostringstream line;
        line << std::fixed << std::setprecision(3)
             << "{\"completed_matches\":" << completedMatches
             << ",\"matches\":" << numMatches
             << ",\"progress\":" << fraction
             << ",\"elapsed_seconds\":" << elapsed
             << ",\"eta_seconds\":" << eta
             << ",\"wins\":" << wu << ",\"losses\":" << lu << ",\"draws\":" << du
             << ",\"goals_us\":" << gu << ",\"goals_nexto\":" << gb
             << ",\"device\":\"" << (device.is_cuda() ? "cuda" : "cpu") << "\""
             << ",\"threads\":" << threadCount << "}";
        std::cerr << "EVAL_PROGRESS: " << line.str() << std::endl;
        if (!progressPath.empty()) {
            std::string tmp = progressPath + ".tmp";
            {
                std::ofstream f(tmp);
                f << line.str() << "\n";
                if (!f) throw std::runtime_error("Cannot write evaluation progress file: " + tmp);
            }
            std::filesystem::rename(tmp, progressPath);
        }
    };

    std::cerr << "EVAL_START: matches=" << numMatches << " seconds=" << matchSeconds
              << " device=" << (device.is_cuda() ? "cuda" : "cpu")
              << " threads=" << threadCount << " batch=" << std::min(batchSize, numMatches) << std::endl;
    report(true);

    for (int batchStart = 0; batchStart < numMatches; batchStart += batchSize) {
        int n = std::min(batchSize, numMatches - batchStart);
        for (int i = 0; i < n; ++i) matches.push_back(std::make_unique<EvalMatch>(batchStart + i));
        candObs.resize((size_t)n * obsSize);
        baseObs.resize((size_t)n * obsSize);
        std::vector<int> candActs(n), baseActs(n);

        auto probabilities = [&](NextoPolicyModel& model, std::vector<float>& obs, torch::Device dev) {
            auto input = torch::from_blob(obs.data(), {n, obsSize}, torch::kFloat32).to(dev);
            auto logits = model.net->forward(input).to(torch::kFloat32) / 0.6f;
            return torch::softmax(logits, -1);
        };

        for (int step = 0; step < stepsPerMatch; ++step) {
            workers.Run(n, [&](int i) {
                auto& g = *matches[i];
                int blueIdx = (g.curState.players[0].team == Team::BLUE) ? 0 : 1;
                int orangeIdx = 1 - blueIdx;
                int candIdx = g.candIsBlue ? blueIdx : orangeIdx;
                int baseIdx = g.candIsBlue ? orangeIdx : blueIdx;
                g.curState.players[blueIdx].prevAction = g.prevBlue;
                g.curState.players[orangeIdx].prevAction = g.prevOrange;
                auto oc = g.obsBuilder.BuildObs(g.curState.players[candIdx], g.curState);
                auto ob = g.obsBuilder.BuildObs(g.curState.players[baseIdx], g.curState);
                std::copy(oc.begin(), oc.end(), candObs.begin() + (size_t)i * obsSize);
                std::copy(ob.begin(), ob.end(), baseObs.begin() + (size_t)i * obsSize);
            });

            auto infer = [&](torch::Device dev) {
                auto pc = probabilities(candModel, candObs, dev);
                auto pb = probabilities(baseModel, baseObs, dev);
                // Stochastic softmax sampling (temp=0.6), as in the original evaluator.
                auto probs = torch::cat({pc, pb}, 0);
                return torch::multinomial(probs, 1).to(torch::kCPU).contiguous();
            };
            torch::Tensor sampled;
            try {
                sampled = infer(device);
            } catch (const std::exception& e) {
                if (deviceName != "auto" || !device.is_cuda()) throw;
                std::cerr << "EVAL_WARNING: CUDA inference failed; continuing on CPU: " << e.what() << std::endl;
                device = torch::Device(torch::kCPU);
                candModel.net->to(device);
                baseModel.net->to(device);
                sampled = infer(device);
            }
            const int64_t* sampledData = sampled.data_ptr<int64_t>();
            for (int i = 0; i < n; ++i) {
                candActs[i] = (int)sampledData[i];
                baseActs[i] = (int)sampledData[n + i];
            }

            workers.Run(n, [&](int i) {
                auto& g = *matches[i];
                auto arena = g.arena;
                auto& curState = g.curState;
                int blueIdx = (curState.players[0].team == Team::BLUE) ? 0 : 1;
                int orangeIdx = 1 - blueIdx;
                int candIdx = g.candIsBlue ? blueIdx : orangeIdx;
                int baseIdx = g.candIsBlue ? orangeIdx : blueIdx;

                Action actCand = g.actionParser.ParseAction(candActs[i], curState.players[candIdx], curState);
                Action actBase = g.actionParser.ParseAction(baseActs[i], curState.players[baseIdx], curState);
                Action blueAct = g.candIsBlue ? actCand : actBase;
                Action orangeAct = g.candIsBlue ? actBase : actCand;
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

            g.prevState = curState;
            curState.UpdateFromArena(arena, stepActions, &g.prevState);
            g.prevBlue = blueAct;
            g.prevOrange = orangeAct;
            g.totalSteps++;

            const auto& cP = curState.players[candIdx];
            const auto& bP = curState.players[baseIdx];
            if (cP.ballTouchedStep) {
                g.candTouches++;
                if (!cP.isOnGround && curState.ball.pos.z > 200.0f) g.candAirTouches++;
            }
            if (bP.ballTouchedStep) {
                g.baseTouches++;
                if (!bP.isOnGround && curState.ball.pos.z > 200.0f) g.baseAirTouches++;
            }
            if (cP.isFlipping && !g.prevCandFlip) g.candFlips++;
            if (bP.isFlipping && !g.prevBaseFlip) g.baseFlips++;
            g.prevCandFlip = cP.isFlipping;
            g.prevBaseFlip = bP.isFlipping;

            std::unordered_map<uint32_t, MovementTerms> mt;
            std::unordered_map<uint32_t, MovementEvents> me;
            g.mr.Compute(curState, mt, me);
            g.candDashes += me[cP.carId].wave_dash + me[cP.carId].zap_dash + me[cP.carId].wall_dash;

            if (scored) {
                bool candScored = (g.candIsBlue && scoredBy == Team::BLUE) || (!g.candIsBlue && scoredBy == Team::ORANGE);
                if (candScored) { g.candGoals++; }
                else { g.baseGoals++; }
                g.kickoffSetter.ResetArena(arena);
                curState = GameState(arena);
                g.mr.Reset(curState);
                g.prevBlue = {};
                g.prevOrange = {};
                g.prevCandFlip = g.prevBaseFlip = false;
            }

            });
            report(false);
        }

        for (const auto& gp : matches) {
            const auto& g = *gp;
            if (g.candGoals > g.baseGoals) candWins++;
            else if (g.baseGoals > g.candGoals) baseWins++;
            else ties++;
            candGoals += g.candGoals; baseGoals += g.baseGoals;
            candTouches += g.candTouches; baseTouches += g.baseTouches;
            candAirTouches += g.candAirTouches; baseAirTouches += g.baseAirTouches;
            candFlips += g.candFlips; baseFlips += g.baseFlips;
            candDashes += g.candDashes; totalSteps += g.totalSteps;
            completedMatches++;
        }
        matches.clear();
    }
    report(true);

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

int main(int argc, char* argv[]) {
    try {
        return RunEvaluation(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "EVAL_ERROR: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "EVAL_ERROR: unknown exception" << std::endl;
    }
    return 1;
}
