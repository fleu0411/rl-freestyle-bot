#include <GigaLearnCPP/Learner.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/TerminalConditions/GoalScoreCondition.h>
#include <RLGymCPP/ThreadPool.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace GGL { class PPOLearner { public: void SetLearningRates(float policyLR, float criticLR); }; }

#include "Config.h"
#include "TimeoutCondition.h"
#include "WallFreestyleObs.h"
#include "WallFreestyleRewards.h"
#include "WallFreestyleStateSetter.h"
#include "WallFreestyleTerminal.h"

using namespace GGL;
using namespace RLGC;
using namespace Freestyle;

namespace {

KitConfig g_cfg;
WallFreestyleConfig g_wfCfg;
WallFreestyleStats g_stats;
std::filesystem::path g_dataDir = "data_freestyle";
std::filesystem::path g_checkpointsDir = "checkpoints_freestyle";
int64_t g_tsLimitOverride = -1;
std::atomic<uint64_t> g_lastReportedIter{0};
std::atomic<bool> g_stopRequested{false};
std::chrono::steady_clock::time_point g_startTime;
int64_t g_startTs = 0;

void SignalHandler(int) {
    g_stopRequested.store(true, std::memory_order_relaxed);
}

std::string FindLatestCheckpointLabel(const std::filesystem::path& ckptDir) {
    if (!std::filesystem::exists(ckptDir)) return "None yet";
    int64_t highest = -1;
    std::string bestName;
    for (const auto& entry : std::filesystem::directory_iterator(ckptDir)) {
        if (!entry.is_directory()) continue;
        try {
            int64_t ts = std::stoll(entry.path().filename().string());
            if (ts > highest) {
                highest = ts;
                bestName = entry.path().filename().string();
            }
        } catch (...) {}
    }
    return (highest < 0) ? "None yet" : bestName;
}

EnvCreateResult EnvCreateFunc(int index) {
    auto arena = Arena::Create(GameMode::SOCCAR);
    // Solo training: 1 Blue car attacking Orange net (+Y), 89-dim obs via PaddedDefaultObs.
    arena->AddCar(Team::BLUE);

    uint32_t seed = (uint32_t)(g_cfg.random_seed > 0 ? g_cfg.random_seed : 42) + (uint32_t)(index * 1009 + 31);

    EnvCreateResult result = {};
    result.arena = arena;
    result.actionParser = new DefaultAction();
    result.obsBuilder = new PaddedDefaultObs();
    auto* setter = new WallFreestyleStateSetter(seed, &g_stats.curriculum_stage);
    setter->startWeights = g_wfCfg.start_weights;
    result.stateSetter = setter;
    result.terminalConditions = {
        new GoalScoreCondition(),
        new BallHitGroundCondition(112.0f, 240.0f, 1.4f),
        new CarLandedNoTouchCondition(1.5f),
        new GameTimeoutCondition(9.0f),
    };
    auto* reward = new WallFreestyleRewardSystem(g_wfCfg, &g_stats);
    reward->startVariantPtr = &setter->current_variant;
    reward->startWallPtr = &setter->current_wall;
    result.rewards = {
        { reward, 1.0f }
    };
    return result;
}

void StepCallback(Learner* learner, const std::vector<GameState>& states, Report& report) {
    (void)states;
    (void)report;
    int64_t ts = (int64_t)learner->totalTimesteps;
    g_stats.total_timesteps.store(ts, std::memory_order_relaxed);
    g_stats.MaybeAdvanceStage(g_wfCfg, ts);

    uint64_t iter = learner->totalIterations;

    // Cosine LR decay across each 1B cycle
    if (g_cfg.cosine_lr_enabled && learner->ppo) {
        int64_t period = std::max<int64_t>(1, g_cfg.cosine_lr_period_ts);
        double pos = (double)(learner->totalTimesteps % (uint64_t)period) / (double)period;
        double cos_f = 0.5 * (1.0 + std::cos(3.14159265358979323846 * pos));
        float lr_pol = (float)(g_cfg.cosine_lr_min + (g_cfg.policy_lr - g_cfg.cosine_lr_min) * cos_f);
        float lr_crt = (float)(g_cfg.cosine_lr_min + (g_cfg.critic_lr - g_cfg.cosine_lr_min) * cos_f);
        static uint64_t lastLrIter = 0;
        if (iter != lastLrIter) {
            lastLrIter = iter;
            learner->SetScheduledLearningRates(lr_pol, lr_crt);
        }
    }

    uint64_t prev = g_lastReportedIter.load(std::memory_order_relaxed);
    if (iter > prev && g_lastReportedIter.compare_exchange_strong(prev, iter)) {
        double elapsedSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_startTime).count();
        double sps = (elapsedSec > 0.5) ? ((double)(ts - g_startTs) / elapsedSec) : 0.0;

        bool stopping = (g_tsLimitOverride > 0 && ts >= g_tsLimitOverride) || g_stopRequested.load(std::memory_order_relaxed);
        // Write stats every 5 iterations (~1M steps) or on stop
        if (stopping || (iter % 5 == 0) || iter <= 2) {
            std::string latest = FindLatestCheckpointLabel(g_checkpointsDir);
            g_stats.WriteStats(g_dataDir, ts, sps, latest);
        }
        if (stopping) {
            std::cout << "[WallFreestyleTrainer] Stopping at " << ts << " timesteps. Saving checkpoint...\n";
            if (!learner->config.checkpointFolder.empty()) learner->Save();
            std::string latest = FindLatestCheckpointLabel(g_checkpointsDir);
            g_stats.WriteStats(g_dataDir, ts, sps, latest);
            std::exit(0);
        }
    }
}

} // namespace

int main(int argc, char* argv[]) {
    std::string configPath = "config_freestyle.yaml";
    std::string meshesOverride;
    std::string ckptOverride = "checkpoints_freestyle";
    std::string dataOverride = "data_freestyle";
    std::string deviceOverride = "cuda";
    int numGamesOverride = -1;
    int numThreadsOverride = -1;
    int64_t tsPerItrOverride = -1;
    int64_t batchOverride = -1;
    int64_t minibatchOverride = -1;
    int64_t saveEveryOverride = -1;
    int startStage = 0;
    bool stageOverridden = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nextVal = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--config") configPath = nextVal();
        else if (a == "--meshes") meshesOverride = nextVal();
        else if (a == "--checkpoints") ckptOverride = nextVal();
        else if (a == "--data") dataOverride = nextVal();
        else if (a == "--device") deviceOverride = nextVal();
        else if (a == "--num-games") numGamesOverride = std::stoi(nextVal());
        else if (a == "--threads") numThreadsOverride = std::stoi(nextVal());
        else if (a == "--ts-per-itr") tsPerItrOverride = std::stoll(nextVal());
        else if (a == "--batch-size") batchOverride = std::stoll(nextVal());
        else if (a == "--minibatch-size") minibatchOverride = std::stoll(nextVal());
        else if (a == "--save-every") saveEveryOverride = std::stoll(nextVal());
        else if (a == "--ts-limit") g_tsLimitOverride = std::stoll(nextVal());
        else if (a == "--stage") { startStage = std::stoi(nextVal()); stageOverridden = true; }
    }

    if (std::filesystem::exists(configPath)) {
        g_cfg.LoadFromYaml(configPath);
    } else {
        std::cerr << "Config file not found: " << configPath << "; using default curriculum gates." << std::endl;
    }
    try {
        if (std::filesystem::exists(configPath)) LoadWallCurriculumConfig(configPath, g_wfCfg);
    } catch (const std::exception& e) {
        std::cerr << "Invalid curriculum config: " << e.what() << std::endl;
        return 1;
    }
    g_stats.stats_cfg = g_wfCfg;
    g_stats.active_rolling_window = g_wfCfg.rolling_window_steps;
    std::cout << "[Curriculum] Gates: A " << g_wfCfg.gate_a1_rate << "/" << g_wfCfg.gate_a2_rate
              << ", B chain given control " << g_wfCfg.gate_b_chain5_rate << " goal given control " << g_wfCfg.gate_b_nobounce_goal_rate
              << " placement " << g_wfCfg.gate_b_placement
              << ", C reset " << g_wfCfg.gate_c_reset_touch_rate << " goal " << g_wfCfg.gate_c_nobounce_goal_rate
              << "; " << g_wfCfg.gate_required_checks << " checks spanning " << g_wfCfg.gate_required_span
              << " steps; window " << g_wfCfg.rolling_window_steps << std::endl;
    std::cout << "[Curriculum] Starts excluded from gates:";
    for (int v = 0; v < START_VARIANT_COUNT; ++v)
        if (g_wfCfg.gate_excluded_starts[v]) std::cout << " " << StartVariantName(v);
    std::cout << std::endl;
    if (!meshesOverride.empty()) g_cfg.collision_meshes = meshesOverride;
    g_cfg.checkpoints_dir = ckptOverride;
    g_cfg.data_dir = dataOverride;
    g_cfg.device = deviceOverride;
    if (numGamesOverride > 0) g_cfg.num_games = numGamesOverride;
    if (numThreadsOverride >= 0) g_cfg.num_threads = numThreadsOverride;
    if (tsPerItrOverride > 0) g_cfg.ts_per_iteration = tsPerItrOverride;
    if (batchOverride > 0) g_cfg.ppo_batch_size = batchOverride;
    if (minibatchOverride > 0) g_cfg.ppo_minibatch_size = minibatchOverride;
    if (saveEveryOverride > 0) g_cfg.save_every_ts = saveEveryOverride;

    g_wfCfg.start_stage = std::clamp(startStage, 0, 3);
    g_stats.curriculum_stage.store(g_wfCfg.start_stage, std::memory_order_relaxed);
    g_dataDir = std::filesystem::path(g_cfg.data_dir);
    g_checkpointsDir = std::filesystem::path(g_cfg.checkpoints_dir);
    g_stats.data_dir = g_dataDir;
    std::filesystem::create_directories(g_dataDir);
    std::filesystem::create_directories(g_checkpointsDir);

    if (g_cfg.num_threads > 0) {
        delete RLGC::g_ThreadPool._tp;
        RLGC::g_ThreadPool._tp = new dp::thread_pool((size_t)g_cfg.num_threads);
    }

    std::cout << "==============================================================\n";
    std::cout << " WallFreestyleTrainer (Solo Wall-to-Air Freestyle Bot)\n";
    std::cout << "  Config:      " << configPath << "\n";
    std::cout << "  Meshes:      " << g_cfg.collision_meshes << "\n";
    std::cout << "  Checkpoints: " << g_checkpointsDir.string() << "\n";
    std::cout << "  Data dir:    " << g_dataDir.string() << "\n";
    std::cout << "  Arenas:      " << g_cfg.num_games << " | Threads: " << RLGC::g_ThreadPool.GetNumThreads() << "\n";
    std::cout << "  Obs/Actions: 89 (padded solo) / 90 (DefaultAction)\n";
    std::cout << "  Start Stage: " << WallFreestyleStats::StageName(g_wfCfg.start_stage) << "\n";
    std::cout << "==============================================================\n";

    std::signal(SIGINT, SignalHandler);
    std::signal(SIGTERM, SignalHandler);

    RocketSim::Init(g_cfg.collision_meshes);

    LearnerConfig lcfg = {};
    lcfg.deviceType = (g_cfg.device == "cpu") ? LearnerDeviceType::CPU : LearnerDeviceType::GPU_CUDA;
    lcfg.numGames = g_cfg.num_games;
    lcfg.tickSkip = g_cfg.action_repeat;
    lcfg.actionDelay = g_cfg.rlbot_delay ? std::max(0, g_cfg.action_repeat - 1) : 0;
    lcfg.randomSeed = g_cfg.random_seed;

    lcfg.checkpointFolder = g_checkpointsDir;
    lcfg.tsPerSave = g_cfg.save_every_ts;
    lcfg.checkpointsToKeep = g_cfg.n_checkpoints_to_keep;

    lcfg.standardizeObs = g_cfg.standardize_obs;
    lcfg.standardizeReturns = g_cfg.standardize_returns;
    lcfg.sendMetrics = false;
    lcfg.renderMode = false;
    lcfg.addRewardsToMetrics = false;

    lcfg.savePolicyVersions = false;
    lcfg.trainAgainstOldVersions = false;

    lcfg.ppo.tsPerItr = g_cfg.ts_per_iteration;
    lcfg.ppo.batchSize = g_cfg.ppo_batch_size;
    lcfg.ppo.miniBatchSize = g_cfg.ppo_minibatch_size;
    lcfg.ppo.epochs = g_cfg.ppo_epochs;
    lcfg.ppo.entropyScale = g_cfg.ppo_ent_coef;
    lcfg.ppo.clipRange = g_cfg.ppo_clip_range;
    lcfg.ppo.gaeGamma = g_cfg.gae_gamma;
    lcfg.ppo.gaeLambda = g_cfg.gae_lambda;
    lcfg.ppo.policyLR = g_cfg.policy_lr;
    lcfg.ppo.criticLR = g_cfg.critic_lr;
    lcfg.ppo.maxEpisodeDuration = 9.0;

    lcfg.ppo.sharedHead.layerSizes = g_cfg.shared_head_layer_sizes;
    lcfg.ppo.policy.layerSizes = g_cfg.policy_layer_sizes;
    lcfg.ppo.critic.layerSizes = g_cfg.critic_layer_sizes;

    auto optim = ModelOptimType::ADAM;
    auto act = ModelActivationType::RELU;
    lcfg.ppo.sharedHead.optimType = optim;
    lcfg.ppo.policy.optimType = optim;
    lcfg.ppo.critic.optimType = optim;
    lcfg.ppo.sharedHead.activationType = act;
    lcfg.ppo.policy.activationType = act;
    lcfg.ppo.critic.activationType = act;
    lcfg.ppo.sharedHead.addLayerNorm = g_cfg.add_layer_norm;
    lcfg.ppo.policy.addLayerNorm = g_cfg.add_layer_norm;
    lcfg.ppo.critic.addLayerNorm = g_cfg.add_layer_norm;

    auto* learner = new Learner(EnvCreateFunc, lcfg, StepCallback);
    g_startTime = std::chrono::steady_clock::now();
    g_startTs = (int64_t)learner->totalTimesteps;
    g_lastReportedIter.store(learner->totalIterations, std::memory_order_relaxed);
    g_stats.stage_enter_ts = g_startTs;
    g_stats.total_timesteps.store(g_startTs, std::memory_order_relaxed);
    if (!stageOverridden && g_stats.LoadCurriculum(g_startTs)) {
        std::cout << "[Curriculum] Restored stage " << WallFreestyleStats::StageName(g_stats.curriculum_stage.load())
                  << " (entered at " << g_stats.stage_enter_ts << " timesteps)\n";
    }

    // Start the rolling window at the resume point so initial episodes are included.
    g_stats.GetRolling(g_startTs, g_wfCfg.rolling_window_steps);
    // Keep synchronous, on-policy collection by default: the asynchronous benchmark
    // was faster but reduced air touches and chain length. Set GGL_ASYNC_COLLECTION=1
    // to enable asynchronous collection experimentally.
    setenv("GGL_ASYNC_COLLECTION", "0", 0);
    setenv("GGL_DEFER_PPO_METRICS", "1", 0);
    setenv("GGL_KEEP_CUDA_CACHE", "1", 0);
    learner->Start();
    delete learner;
    return 0;
}
