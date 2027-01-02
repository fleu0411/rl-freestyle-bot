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
#include <map>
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


// ---- Goal-type breakdown heuristics (RocketSim state, action step = 8/120 s) ----
// Tags are multi-label: one goal can be e.g. aerial and counterattack.
// kickoff: goal within 5.0 s after the kickoff that started the play.
// aerial: last touch by a car that was off the ground, with the ball above 300 uu.
// wall_ceiling: last touch by a car off the ground and on a wall/ceiling
//   (world contact normal pointing mostly sideways/down, normal.z < 0.5, or car above 1700 uu),
//   and not already counted as aerial unless the car was on the wall/ceiling.
// dribble_flick: the last toucher carried the ball (ball within 180 uu horizontally, 90-260 uu above the car,
//   relative speed < 600) for at least 0.4 s in the last 1.0 s, and the scoring touch was a flip/flick.
// counterattack: ball was in the scoring team's defensive half within the 4.0 s before the goal.
// rebound_followup: the scoring team's previous touch was within 2.5 s before the last touch,
//   and the last touch was by the scoring team (second-chance / follow-up).
// demo_assisted: a defending car became demolished within 3.0 s before the goal.
// own_goal: last touch was by a player of the team that conceded.
// open_net: at the last touch, the defending car was more than 3000 uu from its own goal center,
//   or was upfield of the ball (ball between the defender and the goal it defends).
// ground_shot: last touch was not aerial, not wall/ceiling, not a dribble/flick, and not an own goal.
// shot: a touch that sends the ball toward the opponent goal at > 900 uu/s, predicted (with gravity)
//   to cross the goal line inside the goal mouth within 4 s.
// save: a defender touches the ball within 3 s after an opponent shot, before a goal.
enum GoalTag { GT_KICKOFF, GT_AERIAL, GT_WALL, GT_GROUND, GT_DRIBBLE, GT_COUNTER, GT_REBOUND, GT_DEMO, GT_OWN, GT_OPEN, GT_COUNT };
static const char* kGoalTagNames[GT_COUNT] = {"kickoff","aerial","wall_ceiling","ground_shot","dribble_flick","counterattack","rebound_followup","demo_assisted","own_goal","open_net"};

struct SideBreak {
    int goals = 0;
    int tags[GT_COUNT] = {};
    int shots = 0, saves = 0, demos = 0;
    double boostUsed = 0;
    double defHalfSteps = 0, offHalfSteps = 0;
    double goalSpeedSum = 0;
};

struct GoalTracker {
    float t = 0;            // seconds since last kickoff
    float lastTouchT = -1e9f;
    int lastTouchTeam = -1; // 0 blue, 1 orange
    bool lastOnGround = true;
    bool lastAir = false;
    bool lastWall = false;
    bool lastFlick = false;
    float prevTeamTouchT[2] = {-1e9f, -1e9f};
    float carry[2] = {0, 0};
    float lastCarryEndT[2] = {-1e9f, -1e9f};
    bool prevDemoed[2] = {false, false};
    float lastDemoedT[2] = {-1e9f, -1e9f}; // when team index became demoed
    float lastBallInDefHalfT[2] = {-1e9f, -1e9f};
    float lastShotT[2] = {-1e9f, -1e9f};
    float prevBoost[2] = {33, 33};
    bool boostInit = false;
    float snapDefDist[2] = {0, 0};   // defender distance to own goal at last touch, index = defending team
    bool snapDefUpfield[2] = {false, false}; // defender was upfield of the ball at last touch
    bool haveSnap = false;

    void ResetKickoff(const GameState& st) {
        t = 0;
        lastTouchT = -1e9f;
        lastTouchTeam = -1;
        prevTeamTouchT[0] = prevTeamTouchT[1] = -1e9f;
        carry[0] = carry[1] = 0;
        lastCarryEndT[0] = lastCarryEndT[1] = -1e9f;
        lastShotT[0] = lastShotT[1] = -1e9f;
        lastBallInDefHalfT[0] = lastBallInDefHalfT[1] = -1e9f;
        boostInit = false;
        for (const auto& p : st.players) {
            int ti = p.team == Team::BLUE ? 0 : 1;
            prevDemoed[ti] = p.isDemoed;
        }
    }
};

static bool ShotOnTarget(const GameState& st, int attackTeam) {
    const Vec& bp = st.ball.pos;
    const Vec& bv = st.ball.vel;
    float goalY = attackTeam == 0 ? 5120.f : -5120.f;
    float vy = bv.y;
    if (attackTeam == 0 ? vy < 200.f : vy > -200.f) return false;
    float tt = (goalY - bp.y) / vy;
    if (tt <= 0.f || tt > 4.f) return false;
    float x = bp.x + bv.x * tt;
    float z = bp.z + bv.z * tt - 0.5f * 650.f * tt * tt;
    float speed = std::sqrt(bv.Dot(bv));
    return speed > 900.f && std::fabs(x) < 893.f && z > 0.f && z < 642.f;
}

static void UpdateTracker(GoalTracker& tr, SideBreak& blue, SideBreak& orange, const GameState& st, float dt) {
    tr.t += dt;
    int bi = -1, oi = -1;
    for (int i = 0; i < (int)st.players.size(); ++i) {
        if (st.players[i].team == Team::BLUE) bi = i; else oi = i;
    }
    const Player* ps[2] = {&st.players[bi], &st.players[oi]};
    SideBreak* sb[2] = {&blue, &orange};
    const Vec& bp = st.ball.pos;

    if (bp.y < 0) tr.lastBallInDefHalfT[0] = tr.t;
    if (bp.y > 0) tr.lastBallInDefHalfT[1] = tr.t;

    for (int ti = 0; ti < 2; ++ti) {
        const Player& p = *ps[ti];
        // boost used
        if (tr.boostInit && p.boost < tr.prevBoost[ti]) sb[ti]->boostUsed += tr.prevBoost[ti] - p.boost;
        tr.prevBoost[ti] = p.boost;
        // halves: blue defends negative y
        bool defHalf = ti == 0 ? p.pos.y < 0 : p.pos.y > 0;
        if (defHalf) sb[ti]->defHalfSteps += 1; else sb[ti]->offHalfSteps += 1;
        // demos
        if (p.isDemoed && !tr.prevDemoed[ti]) {
            tr.lastDemoedT[ti] = tr.t;
            sb[1 - ti]->demos += 1;
        }
        tr.prevDemoed[ti] = p.isDemoed;

        // carry detection
        float dx = bp.x - p.pos.x, dy = bp.y - p.pos.y;
        float hd = std::sqrt(dx * dx + dy * dy);
        float dz = bp.z - p.pos.z;
        float rel = std::sqrt((st.ball.vel - p.vel).Dot(st.ball.vel - p.vel));
        bool carrying = hd < 180.f && dz > 90.f && dz < 260.f && rel < 600.f;
        if (carrying) tr.carry[ti] += dt;
        else {
            if (tr.carry[ti] >= 0.4f) tr.lastCarryEndT[ti] = tr.t;
            tr.carry[ti] = 0;
        }

        if (p.ballTouchedStep) {
            // save: defender touches within 3 s of opponent shot
            if (tr.t - tr.lastShotT[1 - ti] <= 3.0f) {
                sb[ti]->saves += 1;
                tr.lastShotT[1 - ti] = -1e9f;
            }
            bool shot = ShotOnTarget(st, ti);
            if (shot) {
                sb[ti]->shots += 1;
                tr.lastShotT[ti] = tr.t;
            }
            tr.prevTeamTouchT[ti] = tr.lastTouchTeam == ti ? tr.lastTouchT : tr.prevTeamTouchT[ti];
            // previous touch by same team before this one
            if (tr.lastTouchTeam == ti) tr.prevTeamTouchT[ti] = tr.lastTouchT;
            tr.lastTouchT = tr.t;
            tr.lastTouchTeam = ti;
            tr.lastOnGround = p.isOnGround;
            tr.lastAir = !p.isOnGround && bp.z > 300.f;
            bool wallContact = p.worldContact.hasContact && p.worldContact.contactNormal.z < 0.5f;
            tr.lastWall = !p.isOnGround && (wallContact || p.pos.z > 1700.f || std::fabs(p.pos.x) > 3900.f);
            bool carried = tr.carry[ti] >= 0.4f || (tr.t - tr.lastCarryEndT[ti] <= 1.0f);
            tr.lastFlick = carried && p.isFlipping;
            // Snapshot both defenders relative to the ball at this touch, for open-net.
            for (int d = 0; d < 2; ++d) {
                const Player& dp = *ps[d];
                float goalY = d == 0 ? -5120.f : 5120.f;
                float ddy = dp.pos.y - goalY;
                tr.snapDefDist[d] = std::sqrt(dp.pos.x * dp.pos.x + ddy * ddy + dp.pos.z * dp.pos.z);
                // Upfield of the ball: defender is farther from the goal it defends than the ball is.
                tr.snapDefUpfield[d] = d == 0 ? dp.pos.y > bp.y : dp.pos.y < bp.y;
            }
            tr.haveSnap = true;
        }
    }
    tr.boostInit = true;
}

static void ClassifyGoal(GoalTracker& tr, SideBreak& scorer, const GameState& st, int scoringTeam, int defendIdx, const Player& defender) {
    scorer.goals++;
    scorer.goalSpeedSum += std::sqrt(st.ball.vel.Dot(st.ball.vel));
    bool own = tr.lastTouchTeam >= 0 && tr.lastTouchTeam != scoringTeam;
    if (tr.t <= 5.0f) scorer.tags[GT_KICKOFF]++;
    if (tr.lastAir) scorer.tags[GT_AERIAL]++;
    if (tr.lastWall) scorer.tags[GT_WALL]++;
    if (tr.lastFlick && !own) scorer.tags[GT_DRIBBLE]++;
    if (tr.t - tr.lastBallInDefHalfT[scoringTeam] <= 4.0f) scorer.tags[GT_COUNTER]++;
    if (!own && tr.lastTouchTeam == scoringTeam && tr.t - tr.prevTeamTouchT[scoringTeam] <= 2.5f && tr.prevTeamTouchT[scoringTeam] > -1e8f)
        scorer.tags[GT_REBOUND]++;
    if (tr.t - tr.lastDemoedT[defendIdx] <= 3.0f) scorer.tags[GT_DEMO]++;
    if (own) scorer.tags[GT_OWN]++;
    // Open net is judged at the last touch, not at the goal frame: once the ball is in the net,
    // every defender is upfield of it.
    if (tr.haveSnap && (tr.snapDefDist[defendIdx] > 3000.f || tr.snapDefUpfield[defendIdx]))
        scorer.tags[GT_OPEN]++;
    if (!tr.lastAir && !tr.lastWall && !tr.lastFlick && !own) scorer.tags[GT_GROUND]++;
}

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
    GoalTracker tracker;
    SideBreak candBreak, baseBreak;
    int regCand = 0, regBase = 0;
    bool overtime = false, overtimeCap = false, finished = false;
    int otSteps = 0;

    void ResetToKickoff() {
        kickoffSetter.ResetArena(arena);
        curState = GameState(arena);
        mr.Reset(curState);
        tracker.ResetKickoff(curState);
        prevBlue = {};
        prevOrange = {};
        prevCandFlip = prevBaseFlip = false;
    }

    explicit EvalMatch(int i) : index(i), candIsBlue(i % 2 == 0) {
        arena = Arena::Create(GameMode::SOCCAR);
        arena->AddCar(Team::BLUE);
        arena->AddCar(Team::ORANGE);
        kickoffSetter.ResetArena(arena);
        curState = GameState(arena);
        mr.Reset(curState);
        tracker.ResetKickoff(curState);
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
    std::string gamesFile;
    int overtimeSeconds = 300;  // golden-goal overtime cap; 0 disables overtime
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
        else if (a == "--games-file") gamesFile = nextVal();
        else if (a == "--overtime-seconds") overtimeSeconds = std::stoi(nextVal());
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
    if (overtimeSeconds < 0) throw std::runtime_error("--overtime-seconds must be >= 0");
    const int overtimeSteps = (overtimeSeconds * 120) / tickSkip;
    if (stepsPerMatch <= 0) throw std::runtime_error("Match duration is too short");

    int candGoals = 0, baseGoals = 0;
    int candWins = 0, baseWins = 0, ties = 0;
    SideBreak totCand, totBase;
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
    int otGames = 0, otWins = 0, otLosses = 0, otCapped = 0;
    long long otTotalSteps = 0;
    std::map<int, int> regDrawDist;
    std::ostringstream perGame;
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
        double fraction = std::min(1.0, (double)simulated / ((double)numMatches * stepsPerMatch));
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
        // Only active matches are simulated; finished matches drop out during overtime.
        std::vector<int> active(n);
        for (int i = 0; i < n; ++i) active[i] = i;
        int activeN = n;
        std::vector<int> candActs(n), baseActs(n);

        auto probabilities = [&](NextoPolicyModel& model, std::vector<float>& obs, torch::Device dev) {
            auto input = torch::from_blob(obs.data(), {activeN, obsSize}, torch::kFloat32).to(dev);
            auto logits = model.net->forward(input).to(torch::kFloat32) / 0.6f;
            return torch::softmax(logits, -1);
        };

        for (int step = 0; step < stepsPerMatch + overtimeSteps; ++step) {
            if (step >= stepsPerMatch) {
                if (step == stepsPerMatch) {
                    for (auto& gp : matches) {
                        auto& g = *gp;
                        g.regCand = g.candGoals;
                        g.regBase = g.baseGoals;
                        if (overtimeSteps > 0 && g.candGoals == g.baseGoals) {
                            g.overtime = true;
                            g.ResetToKickoff();
                        } else {
                            g.finished = true;
                        }
                    }
                }
                active.clear();
                for (int i = 0; i < n; ++i) if (!matches[i]->finished) active.push_back(i);
                activeN = (int)active.size();
                if (step == stepsPerMatch)
                    std::cerr << "EVAL_OVERTIME: tied games=" << activeN << " cap_seconds=" << overtimeSeconds << std::endl;
                if (activeN == 0) break;
            }
            const int batchN = activeN;
            workers.Run(batchN, [&](int j) {
                auto& g = *matches[active[j]];
                int blueIdx = (g.curState.players[0].team == Team::BLUE) ? 0 : 1;
                int orangeIdx = 1 - blueIdx;
                int candIdx = g.candIsBlue ? blueIdx : orangeIdx;
                int baseIdx = g.candIsBlue ? orangeIdx : blueIdx;
                g.curState.players[blueIdx].prevAction = g.prevBlue;
                g.curState.players[orangeIdx].prevAction = g.prevOrange;
                auto oc = g.obsBuilder.BuildObs(g.curState.players[candIdx], g.curState);
                auto ob = g.obsBuilder.BuildObs(g.curState.players[baseIdx], g.curState);
                std::copy(oc.begin(), oc.end(), candObs.begin() + (size_t)j * obsSize);
                std::copy(ob.begin(), ob.end(), baseObs.begin() + (size_t)j * obsSize);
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
            for (int j = 0; j < batchN; ++j) {
                int i = active[j];
                candActs[i] = (int)sampledData[j];
                baseActs[i] = (int)sampledData[batchN + j];
            }

            workers.Run(batchN, [&](int j) {
                int i = active[j];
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
            if (g.overtime) g.otSteps++;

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

            {
                SideBreak& blueB = g.candIsBlue ? g.candBreak : g.baseBreak;
                SideBreak& orangeB = g.candIsBlue ? g.baseBreak : g.candBreak;
                UpdateTracker(g.tracker, blueB, orangeB, curState, tickSkip / 120.0f);
            }

            if (scored) {
                bool candScored = (g.candIsBlue && scoredBy == Team::BLUE) || (!g.candIsBlue && scoredBy == Team::ORANGE);
                {
                    int scoringTeam = scoredBy == Team::BLUE ? 0 : 1;
                    int defendIdx = 1 - scoringTeam;
                    const Player* defender = nullptr;
                    for (const auto& pl : curState.players) {
                        int ti = pl.team == Team::BLUE ? 0 : 1;
                        if (ti == defendIdx) defender = &pl;
                    }
                    SideBreak& sb = candScored ? g.candBreak : g.baseBreak;
                    if (defender) ClassifyGoal(g.tracker, sb, curState, scoringTeam, defendIdx, *defender);
                }
                if (candScored) { g.candGoals++; }
                else { g.baseGoals++; }
                if (g.overtime) g.finished = true;  // golden goal
                else g.ResetToKickoff();
            }

            });
            report(false);
        }

        for (const auto& gp : matches) {
            const auto& g = *gp;
            int regC = overtimeSteps > 0 ? g.regCand : g.candGoals;
            int regB = overtimeSteps > 0 ? g.regBase : g.baseGoals;
            // The regulation score is captured when the overtime phase starts. With overtime enabled
            // the loop always enters that phase once, even if no game is tied.
            bool capped = g.overtime && g.candGoals == g.baseGoals;
            if (regC == regB) regDrawDist[regC]++;
            if (g.overtime) {
                otGames++;
                otTotalSteps += g.otSteps;
                if (g.candGoals > g.baseGoals) otWins++;
                else if (g.baseGoals > g.candGoals) otLosses++;
                else otCapped++;
            }
            if (!gamesFile.empty()) {
                perGame << "{\"game\": " << g.index
                        << ", \"overtime\": " << (g.overtime ? "true" : "false")
                        << ", \"overtime_seconds\": " << std::setprecision(2) << std::fixed << (g.otSteps * (tickSkip / 120.0))
                        << ", \"regulation_us\": " << regC
                        << ", \"regulation_nexto\": " << regB
                        << ", \"final_us\": " << g.candGoals
                        << ", \"final_nexto\": " << g.baseGoals
                        << ", \"capped\": " << (capped ? "true" : "false")
                        << "}\n";
            }
            if (g.candGoals > g.baseGoals) candWins++;
            else if (g.baseGoals > g.candGoals) baseWins++;
            else ties++;
            candGoals += g.candGoals; baseGoals += g.baseGoals;
            candTouches += g.candTouches; baseTouches += g.baseTouches;
            candAirTouches += g.candAirTouches; baseAirTouches += g.baseAirTouches;
            candFlips += g.candFlips; baseFlips += g.baseFlips;
            candDashes += g.candDashes; totalSteps += g.totalSteps;
            auto addSide = [](SideBreak& d, const SideBreak& src) {
                d.goals += src.goals;
                for (int k = 0; k < GT_COUNT; ++k) d.tags[k] += src.tags[k];
                d.shots += src.shots; d.saves += src.saves; d.demos += src.demos;
                d.boostUsed += src.boostUsed;
                d.defHalfSteps += src.defHalfSteps; d.offHalfSteps += src.offHalfSteps;
                d.goalSpeedSum += src.goalSpeedSum;
            };
            addSide(totCand, g.candBreak);
            addSide(totBase, g.baseBreak);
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
              << ", \"goal_breakdown\": {";
    auto emitSide = [&](const char* name, const SideBreak& b) {
        double half = b.defHalfSteps + b.offHalfSteps;
        std::cout << "\"" << name << "\": {\"goals\": " << b.goals;
        for (int k = 0; k < GT_COUNT; ++k)
            std::cout << ", \"" << kGoalTagNames[k] << "\": " << b.tags[k];
        std::cout << ", \"shots\": " << b.shots
                  << ", \"saves\": " << b.saves
                  << ", \"demos\": " << b.demos
                  << ", \"boost_used_per_min\": " << (simMin > 0 ? b.boostUsed / simMin : 0)
                  << ", \"defensive_half_frac\": " << (half > 0 ? b.defHalfSteps / half : 0)
                  << ", \"offensive_half_frac\": " << (half > 0 ? b.offHalfSteps / half : 0)
                  << ", \"avg_ball_speed_at_goal\": " << (b.goals > 0 ? b.goalSpeedSum / b.goals : 0)
                  << "}";
    };
    emitSide("us", totCand);
    std::cout << ", ";
    emitSide("nexto", totBase);
    std::cout << "}";
    {
        double avgOt = otGames > 0 ? (otTotalSteps * (tickSkip / 120.0)) / otGames : 0.0;
        std::cout << ", \"overtime\": {"
                  << "\"enabled\": " << (overtimeSteps > 0 ? "true" : "false")
                  << ", \"cap_seconds\": " << overtimeSeconds
                  << ", \"games\": " << otGames
                  << ", \"wins_us\": " << otWins
                  << ", \"wins_nexto\": " << otLosses
                  << ", \"capped_draws\": " << otCapped
                  << ", \"avg_seconds\": " << avgOt
                  << ", \"total_seconds\": " << (otTotalSteps * (tickSkip / 120.0))
                  << ", \"regulation_draw_scores\": {";
        bool first = true;
        for (const auto& kv : regDrawDist) {
            if (!first) std::cout << ", ";
            first = false;
            std::cout << "\"" << kv.first << "-" << kv.first << "\": " << kv.second;
        }
        std::cout << "}}";
    }
    std::cout << "}\n";
    if (!gamesFile.empty()) {
        std::ofstream gf(gamesFile);
        gf << perGame.str();
        if (!gf) throw std::runtime_error("Cannot write games file: " + gamesFile);
    }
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
