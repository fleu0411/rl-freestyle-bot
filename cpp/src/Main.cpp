#include <GigaLearnCPP/Learner.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/DefaultObs.h>
#include <RLGymCPP/TerminalConditions/GoalScoreCondition.h>
#include <RLGymCPP/TerminalConditions/NoTouchCondition.h>
#include <RLGymCPP/ThreadPool.h>

#include <atomic>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <private/GigaLearnCPP/PPO/PPOLearner.h>
#include "CombinedReward.h"
#include "NextoAction.h"
#include "NextoModel.h"
#include "NextoObs.h"
#include "NextoReward.h"
#include "ZeroSumSoccerRewards.h"
#include "Config.h"
#include "CurriculumStateSetter.h"
#include "StatsTracker.h"
#include "TimeoutCondition.h"

using namespace GGL;
using namespace RLGC;
using namespace Freestyle;

namespace {

KitConfig g_cfg;
StatsTracker g_stats;
int g_forcedStage = 0;
int64_t g_tsLimitOverride = -1;
std::filesystem::path g_dataDir;
std::filesystem::path g_checkpointsDir;
std::atomic<uint64_t> g_lastReportedIter{0};
std::atomic<bool> g_stopRequested{false};
std::atomic<bool> g_policyUnfrozen{false};
std::mutex g_metaMutex;
std::vector<std::unique_ptr<ArenaEpisodeMeta>> g_arenaMetas;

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
    if (highest < 0) return "None yet";
    return std::to_string(highest) + " (" + bestName + ")";
}

EnvCreateResult EnvCreateFunc(int index) {
    auto meta = std::make_unique<ArenaEpisodeMeta>();
    ArenaEpisodeMeta* metaPtr = meta.get();
    {
        std::lock_guard<std::mutex> lock(g_metaMutex);
        g_arenaMetas.push_back(std::move(meta));
    }

    auto arena = Arena::Create(GameMode::SOCCAR);
    for (int i = 0; i < g_cfg.team_size; ++i) {
        arena->AddCar(Team::BLUE);
        if (g_cfg.spawn_opponents)
            arena->AddCar(Team::ORANGE);
    }

    uint32_t seed = (uint32_t)(g_cfg.random_seed > 0 ? g_cfg.random_seed : 42) + (uint32_t)(index * 1009 + 17);

    EnvCreateResult result = {};
    result.arena = arena;
    if (g_cfg.nexto_mode) {
        int limPlayers = g_cfg.team_size * (g_cfg.spawn_opponents ? 2 : 1);
        result.actionParser = new NextoAction();
        result.obsBuilder = new NextoObsBuilder(limPlayers);
    } else {
        result.actionParser = new DefaultAction();
        result.obsBuilder = new DefaultObs();
    }
    result.stateSetter = new FreestyleCurriculumSetter(g_cfg, &g_stats, metaPtr, g_forcedStage, seed);
    result.terminalConditions = {
        new GoalScoreCondition(),
        new NoTouchCondition(g_cfg.no_touch_timeout_seconds),
        new GameTimeoutCondition(g_cfg.game_timeout_seconds),
    };
    if (g_cfg.nexto_mode && g_cfg.reward_mode == "coconut_style") {
        result.rewards = { { new ZeroSumSoccerRewardSystem(g_cfg, &g_stats, metaPtr), 1.0f } };
    } else if (g_cfg.nexto_mode) {
        result.rewards = {
            { new NextoFineTuneReward(g_cfg, &g_stats, metaPtr), 1.0f }
        };
    } else {
        result.rewards = {
            { new FreestyleRewardSystem(g_cfg, &g_stats, metaPtr), 1.0f }
        };
    }
    return result;
}

void StepCallback(Learner* learner, const std::vector<GameState>& states, Report& report) {
    g_stats.cumulative_timesteps.store((int64_t)learner->totalTimesteps, std::memory_order_relaxed);

    // Lightweight 1/8 sampling for avg car speed and ball height
    static std::atomic<uint64_t> stepCalls{0};
    uint64_t sc = stepCalls.fetch_add(1, std::memory_order_relaxed);
    if ((sc & 7ULL) == 0) {
        double speedSum = 0.0;
        double ballZSum = 0.0;
        int64_t samples = 0;
        for (const auto& s : states) {
            for (const auto& p : s.players) {
                speedSum += (double)SafeNorm(p.vel);
                ballZSum += (double)s.ball.pos.z;
                samples++;
            }
        }
        if (samples > 0) {
            g_stats.AddAtomicDouble(g_stats.speed_sum, speedSum);
            g_stats.AddAtomicDouble(g_stats.ball_z_sum, ballZSum);
            g_stats.speed_samples.fetch_add(samples, std::memory_order_relaxed);
        }
    }

    // Nexto critic warmup: keep policy frozen until critic_warmup_steps, then unfreeze cleanly
    if (g_cfg.nexto_mode && g_cfg.critic_warmup_steps > 0 && !g_policyUnfrozen.load(std::memory_order_relaxed)) {
        if ((int64_t)learner->totalTimesteps >= g_cfg.critic_warmup_steps) {
            bool expected = false;
            if (g_policyUnfrozen.compare_exchange_strong(expected, true)) {
                std::cout << "[NextoFineTune] Critic warmup complete at " << learner->totalTimesteps
                          << " steps! Unfreezing policy: policyLR=" << g_cfg.policy_lr
                          << " criticLR=" << g_cfg.critic_lr << "\n";
                learner->ppo->SetLearningRates(g_cfg.policy_lr, g_cfg.critic_lr);
            }
        }
    }

    uint64_t iter = learner->totalIterations;
    uint64_t prev = g_lastReportedIter.load(std::memory_order_relaxed);
    if (iter > prev && g_lastReportedIter.compare_exchange_strong(prev, iter)) {
        int64_t limit = (g_tsLimitOverride > 0) ? g_tsLimitOverride : g_cfg.timestep_limit;
        bool stopping = (limit > 0 && (int64_t)learner->totalTimesteps >= limit) || g_stopRequested.load(std::memory_order_relaxed);
        if (stopping) {
            std::cout << "[FreestyleTrainer] Target/stop reached at " << learner->totalTimesteps
                      << " timesteps. Saving checkpoint and exiting cleanly...\n";
            if (!learner->config.checkpointFolder.empty()) {
                learner->Save();
            }
            std::string latest = FindLatestCheckpointLabel(g_checkpointsDir);
            g_stats.WriteJson(g_dataDir, g_cfg, (int64_t)learner->totalTimesteps, g_forcedStage, latest, "completed");
            std::exit(0);
        } else {
            std::string latest = FindLatestCheckpointLabel(g_checkpointsDir);
            g_stats.WriteJson(g_dataDir, g_cfg, (int64_t)learner->totalTimesteps, g_forcedStage, latest, "running");
        }
    }
}

void PrintUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --config <path>         Path to config.yaml (default: config.yaml)\n"
              << "  --meshes <path>         Path to collision_meshes folder\n"
              << "  --checkpoints <path>    Path to checkpoints folder (default: checkpoints_cpp)\n"
              << "  --data <path>           Path to data folder for training_stats.json (default: data)\n"
              << "  --num-games <N>         Number of parallel arenas (default: 256)\n"
              << "  --threads <N>           Worker thread count (0 = hardware_concurrency)\n"
              << "  --device <auto|cpu|cuda> Compute device (default: auto)\n"
              << "  --ts-per-itr <N>        Timesteps per PPO iteration\n"
              << "  --batch-size <N>        PPO batch size\n"
              << "  --minibatch-size <N>    PPO minibatch size\n"
              << "  --save-every <N>        Save checkpoint every N timesteps\n"
              << "  --ts-limit <N>          Stop cleanly after N timesteps (0 = unlimited)\n"
              << "  --stage <1|2|3|4>       Force a specific curriculum stage\n"
              << "  --no-resume             Start fresh without loading previous checkpoint\n"
              << "  --old-versions          Enable training against past policy versions\n"
              << "  --nexto                 Enable Nexto fine-tuning mode (EARLPerceiver + Nexto obs/actions)\n"
              << "  --nexto-weights <path>  Path to pretrained nexto-model.pt\n"
              << "  --critic-warmup <N>     Steps to train critic with frozen policy before unfreezing\n"
              << "  --target-kl <val>       PPO KL early-stop threshold per iteration (0 = disabled)\n";
}

} // namespace

int main(int argc, char* argv[]) {
    std::string configPath = "config.yaml";
    std::string meshesOverride;
    std::string ckptOverride;
    std::string dataOverride;
    std::string deviceOverride;
    int numGamesOverride = -1;
    int numThreadsOverride = -1;
    int64_t tsPerItrOverride = -1;
    int64_t batchOverride = -1;
    int64_t minibatchOverride = -1;
    int64_t saveEveryOverride = -1;
    bool noResume = false;
    bool oldVersionsOverride = false;
    bool nextoOverride = false;
    std::string nextoWeightsOverride;
    int64_t criticWarmupOverride = -1;
    float targetKLOverride = -1.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nextVal = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << a << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { PrintUsage(argv[0]); return 0; }
        else if (a == "--config") configPath = nextVal();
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
        else if (a == "--stage") g_forcedStage = std::stoi(nextVal());
        else if (a == "--no-resume") noResume = true;
        else if (a == "--old-versions") oldVersionsOverride = true;
        else if (a == "--nexto") nextoOverride = true;
        else if (a == "--nexto-weights") nextoWeightsOverride = nextVal();
        else if (a == "--critic-warmup") criticWarmupOverride = std::stoll(nextVal());
        else if (a == "--target-kl") targetKLOverride = std::stof(nextVal());
        else {
            std::cerr << "Unknown option: " << a << "\n";
            PrintUsage(argv[0]);
            return 1;
        }
    }

    g_cfg.LoadFromYaml(configPath);
    if (!meshesOverride.empty()) g_cfg.collision_meshes = meshesOverride;
    if (!ckptOverride.empty()) g_cfg.checkpoints_dir = ckptOverride;
    if (!dataOverride.empty()) g_cfg.data_dir = dataOverride;
    if (!deviceOverride.empty()) g_cfg.device = deviceOverride;
    if (numGamesOverride > 0) g_cfg.num_games = numGamesOverride;
    if (numThreadsOverride >= 0) g_cfg.num_threads = numThreadsOverride;
    if (tsPerItrOverride > 0) g_cfg.ts_per_iteration = tsPerItrOverride;
    if (batchOverride > 0) g_cfg.ppo_batch_size = batchOverride;
    if (minibatchOverride > 0) g_cfg.ppo_minibatch_size = minibatchOverride;
    if (saveEveryOverride > 0) g_cfg.save_every_ts = saveEveryOverride;
    if (oldVersionsOverride) g_cfg.train_against_old_versions = true;
    if (nextoOverride) g_cfg.nexto_mode = true;
    if (!nextoWeightsOverride.empty()) g_cfg.nexto_weights_path = nextoWeightsOverride;
    if (criticWarmupOverride >= 0) g_cfg.critic_warmup_steps = criticWarmupOverride;
    if (targetKLOverride >= 0.0f) g_cfg.target_kl = targetKLOverride;

    g_dataDir = std::filesystem::path(g_cfg.data_dir);
    g_checkpointsDir = std::filesystem::path(g_cfg.checkpoints_dir);
    std::filesystem::create_directories(g_dataDir);
    std::filesystem::create_directories(g_checkpointsDir);

    if (!noResume) {
        g_stats.LoadPreviousIfExists(g_dataDir);
    }

    // Configure RLGymCPP global thread pool before creating Learner
    if (g_cfg.num_threads > 0) {
        delete RLGC::g_ThreadPool._tp;
        RLGC::g_ThreadPool._tp = new dp::thread_pool((size_t)g_cfg.num_threads);
    }

    std::cout << "==============================================================\n";
    std::cout << " FreestyleRL GigaLearnCPP Trainer\n";
    std::cout << "  Config:      " << configPath << "\n";
    std::cout << "  Meshes:      " << g_cfg.collision_meshes << "\n";
    std::cout << "  Checkpoints: " << g_checkpointsDir.string() << "\n";
    std::cout << "  Data dir:    " << g_dataDir.string() << "\n";
    std::cout << "  Arenas:      " << g_cfg.num_games << " | Threads: " << RLGC::g_ThreadPool.GetNumThreads() << "\n";
    std::cout << "  Device:      " << g_cfg.device << " | TickSkip: " << g_cfg.action_repeat << "\n";
    std::cout << "  PPO:         tsPerItr=" << g_cfg.ts_per_iteration
              << " batch=" << g_cfg.ppo_batch_size
              << " minibatch=" << g_cfg.ppo_minibatch_size
              << " epochs=" << g_cfg.ppo_epochs
              << " gamma=" << g_cfg.gae_gamma << "\n";
    std::cout << "==============================================================\n";

    if (!std::filesystem::exists(g_cfg.collision_meshes)) {
        std::cerr << "[ERROR] Collision meshes folder not found: " << g_cfg.collision_meshes << "\n";
        std::cerr << "Dump collision meshes from your own Rocket League install using scripts/dump_meshes.py.\n";
        return 1;
    }

    std::signal(SIGINT, SignalHandler);
    std::signal(SIGTERM, SignalHandler);

    RocketSim::Init(g_cfg.collision_meshes);

    LearnerConfig lcfg = {};
    if (g_cfg.device == "cpu" || g_cfg.device == "CPU")
        lcfg.deviceType = LearnerDeviceType::CPU;
    else if (g_cfg.device == "cuda" || g_cfg.device == "gpu" || g_cfg.device == "GPU")
        lcfg.deviceType = LearnerDeviceType::GPU_CUDA;
    else
        lcfg.deviceType = LearnerDeviceType::AUTO;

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

    lcfg.savePolicyVersions = g_cfg.train_against_old_versions;
    lcfg.trainAgainstOldVersions = g_cfg.train_against_old_versions;
    lcfg.trainAgainstOldChance = g_cfg.train_against_old_chance;
    lcfg.tsPerVersion = g_cfg.ts_per_version;

    lcfg.ppo.tsPerItr = g_cfg.ts_per_iteration;
    lcfg.ppo.batchSize = g_cfg.ppo_batch_size;
    lcfg.ppo.miniBatchSize = g_cfg.ppo_minibatch_size;
    lcfg.ppo.epochs = g_cfg.ppo_epochs;
    lcfg.ppo.entropyScale = g_cfg.ppo_ent_coef;
    lcfg.ppo.clipRange = g_cfg.ppo_clip_range;
    lcfg.ppo.targetKL = g_cfg.target_kl;
    lcfg.ppo.gaeGamma = g_cfg.gae_gamma;
    lcfg.ppo.gaeLambda = g_cfg.gae_lambda;
    lcfg.ppo.policyLR = g_cfg.policy_lr;
    lcfg.ppo.criticLR = g_cfg.critic_lr;
    if (g_cfg.nexto_mode && g_cfg.nexto_kl_anchor && g_cfg.nexto_kl_coef > 0.0f) {
        lcfg.ppo.useGuidingPolicy = true;
        lcfg.ppo.guidingPolicyPath = g_cfg.nexto_kl_anchor_path;
        lcfg.ppo.guidingStrength = g_cfg.nexto_kl_coef;
        std::cout << "[NextoKL] Anchor KL penalty enabled: coef=" << g_cfg.nexto_kl_coef
                  << " anchor=" << g_cfg.nexto_kl_anchor_path << std::endl;
    }
    lcfg.ppo.maxEpisodeDuration = (double)g_cfg.game_timeout_seconds;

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

    if (noResume && std::filesystem::exists(g_checkpointsDir)) {
        // Don't delete user checkpoints; just warn if directory has existing checkpoints
        std::cout << "[FreestyleTrainer] --no-resume set; use a fresh --checkpoints path to avoid loading existing checkpoints.\n";
    }

    if (g_cfg.nexto_mode) {
        // Nexto uses its own EARLPerceiver policy (no shared head) and an MLP critic
        lcfg.ppo.sharedHead.layerSizes = {};
        lcfg.ppo.useHalfPrecision = false;
        lcfg.standardizeObs = false; // Nexto obs is already normalized to exact training scale

        // Check if we are resuming from an existing checkpoint or starting from pretrained nexto-model.pt
        bool hasExistingCkpt = (FindLatestCheckpointLabel(g_checkpointsDir) != "None yet");
        int limPlayers = g_cfg.team_size * (g_cfg.spawn_opponents ? 2 : 1);
        int nEntities = limPlayers + 1 + RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT;
        std::filesystem::path weightsPath = g_cfg.nexto_weights_path;

        // If starting with critic warmup, freeze policy initially
        if (g_cfg.critic_warmup_steps > 0) {
            lcfg.ppo.policyLR = 0.0f;
            lcfg.ppo.criticLR = g_cfg.critic_warmup_lr;
            g_policyUnfrozen.store(false);
        } else {
            g_policyUnfrozen.store(true);
        }

        GGL::PPOLearner::customModelFactory = [=](
            bool makeCritic,
            int obsSize, int numActions,
            GGL::PartialModelConfig /*sharedHeadConfig*/,
            GGL::PartialModelConfig policyConfig,
            GGL::PartialModelConfig criticConfig,
            torch::Device device,
            GGL::ModelSet& outModels
        ) -> bool {
            GGL::ModelConfig fullPolicyCfg = policyConfig;
            fullPolicyCfg.numInputs = obsSize;
            fullPolicyCfg.numOutputs = numActions;
            auto* policyModel = new NextoPolicyModel("policy", fullPolicyCfg, device, nEntities, g_cfg.nexto_extra_blocks, g_cfg.nexto_extra_mlp_width);
            if (!hasExistingCkpt) {
                float maxDiff = policyModel->net->LoadFromTorchScript(weightsPath);
                std::cout << "[NextoFineTune] Loaded pretrained Nexto weights from " << weightsPath.string()
                          << " (parity maxDiff=" << maxDiff << ")\n";
            }
            outModels.Add(policyModel);

            if (makeCritic) {
                GGL::ModelConfig fullCriticCfg = criticConfig;
                fullCriticCfg.numInputs = obsSize;
                fullCriticCfg.numOutputs = 1;
                outModels.Add(new GGL::Model("critic", fullCriticCfg, device));
            }
            return true;
        };

        std::cout << "[NextoFineTune] Mode ENABLED | weights=" << weightsPath.string()
                  << " | criticWarmup=" << g_cfg.critic_warmup_steps
                  << " | policyLR=" << g_cfg.policy_lr
                  << " | criticLR=" << g_cfg.critic_lr
                  << " | targetKL=" << g_cfg.target_kl
                  << " | extraBlocks=" << g_cfg.nexto_extra_blocks
                  << " | extraMlpWidth=" << g_cfg.nexto_extra_mlp_width << "\n";
    }

    if (g_cfg.replay_start_share > 0.0f) {
        if (g_cfg.replay_states_path.empty())
            throw std::runtime_error("replay_start_share is set but replay_states_path is empty");
        LoadReplayStates(g_cfg.replay_states_path);
        std::cout << "[ReplayStarts] mix kickoff=" << g_cfg.kickoff_start_share
                  << " replay=" << g_cfg.replay_start_share
                  << " drills=" << g_cfg.drill_start_share << std::endl;
    }

    auto* learner = new Learner(EnvCreateFunc, lcfg, StepCallback);
    if (g_cfg.nexto_mode && g_cfg.critic_warmup_steps > 0 && (int64_t)learner->totalTimesteps >= g_cfg.critic_warmup_steps) {
        g_policyUnfrozen.store(true);
        learner->ppo->SetLearningRates(g_cfg.policy_lr, g_cfg.critic_lr);
        std::cout << "[NextoFineTune] Resumed past critic warmup (" << learner->totalTimesteps
                  << " >= " << g_cfg.critic_warmup_steps << "); policy active with policyLR="
                  << g_cfg.policy_lr << "\n";
    }
    g_stats.cumulative_timesteps.store((int64_t)learner->totalTimesteps, std::memory_order_relaxed);
    g_lastReportedIter.store(learner->totalIterations, std::memory_order_relaxed);
    g_stats.last_write_ts = (int64_t)learner->totalTimesteps;

    learner->Start();
    delete learner;
    return 0;
}
