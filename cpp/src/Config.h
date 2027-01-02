#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace Freestyle {

struct WallTakeoffConfig {
    float window_seconds = 1.0f;
    float jump_after_touch_seconds = 0.5f;
    float follow_seconds = 0.4f;
    float follow_distance_uu = 400.0f;
    float cooldown_seconds = 1.5f;
    float empty_jump_distance_uu = 800.0f;
    float empty_jump_grace_seconds = 0.6f;
    float empty_jump_min_height_uu = 350.0f;
};

struct SpaceAwarenessConfig {
    bool enabled = true;
    float pressure_dist_uu = 1100.0f;
    float free_space_dist_uu = 2600.0f;
    float min_freestyle_mult = 0.25f;
    float max_freestyle_mult = 1.50f;
    float pressure_safe_mult = 1.60f;
};

struct RewardScheduleConfig {
    float zero_sum_opponent_weight = 0.35f;
    bool anneal_enabled = true;
    int64_t anneal_start_ts = 50000000;
    int64_t anneal_end_ts = 500000000;
    float shaping_min_factor = 0.35f;
};

struct CurriculumStageProbs {
    float kickoff = 1.0f;
    float ground_dribble_recovery = 0.0f;
    float wall_roll_setup = 0.0f;
    float wall_under_ball = 0.0f;
    float air_dribble_setup = 0.0f;
    float high_aerial_reset = 0.0f;
};

struct CurriculumConfig {
    bool enabled = true;
    int64_t stage_2_start_ts = 25000000;
    int64_t stage_3_start_ts = 100000000;
    int64_t stage_4_start_ts = 350000000;
    CurriculumStageProbs stages[4];

    CurriculumConfig() {
        // Stage 1: ground_and_movement
        stages[0] = {0.55f, 0.30f, 0.15f, 0.00f, 0.00f, 0.00f};
        // Stage 2: aerials_and_walls
        stages[1] = {0.35f, 0.15f, 0.25f, 0.15f, 0.10f, 0.00f};
        // Stage 3: freestyle_focus
        stages[2] = {0.25f, 0.05f, 0.20f, 0.15f, 0.20f, 0.15f};
        // Stage 4: ssl_complete
        stages[3] = {0.65f, 0.05f, 0.10f, 0.05f, 0.08f, 0.07f};
    }

    int GetStage(int64_t ts, int forced_stage = 0) const {
        if (forced_stage >= 1 && forced_stage <= 4)
            return forced_stage;
        if (ts < stage_2_start_ts) return 1;
        if (ts < stage_3_start_ts) return 2;
        if (ts < stage_4_start_ts) return 3;
        return 4;
    }

    static std::string StageLabel(int stage) {
        switch (stage) {
            case 1: return "Stage 1: Ground Play, Recoveries & Dashes";
            case 2: return "Stage 2: Aerials & Wall Takeoffs";
            case 3: return "Stage 3: Freestyle, Multi-Resets & Mustys";
            default: return "Stage 4: SSL 1v1 + Space-Aware Freestyle";
        }
    }
};

struct KitConfig {
    // Paths
    std::string collision_meshes = "collision_meshes";
    std::string checkpoints_dir = "checkpoints_cpp";
    std::string data_dir = "data";

    // Environment
    int team_size = 1;
    bool spawn_opponents = true;
    int action_repeat = 8;
    float no_touch_timeout_seconds = 25.0f;
    float game_timeout_seconds = 180.0f;
    bool rlbot_delay = true;

    // PPO & GigaLearnCPP
    int num_games = 256;
    int num_threads = 0; // 0 = auto (hardware_concurrency)
    std::string device = "auto";
    int64_t timestep_limit = 5000000000LL;
    int64_t ts_per_iteration = 100000;
    int64_t ppo_batch_size = 50000;
    int64_t ppo_minibatch_size = 25000;
    int ppo_epochs = 3;
    float ppo_ent_coef = 0.018f; // GigaLearn normalized entropy scale
    float ppo_clip_range = 0.2f;
    float target_kl = 0.0f; // 0 = disabled
    float gae_gamma = 0.992f;
    float gae_lambda = 0.95f;
    float policy_lr = 0.0002f;
    float critic_lr = 0.0002f;
    std::vector<int> policy_layer_sizes = {512, 512, 512};
    std::vector<int> critic_layer_sizes = {512, 512, 512};
    std::vector<int> shared_head_layer_sizes = {}; // Empty = direct 3x512 policy/critic matching Python
    bool add_layer_norm = true;
    bool standardize_obs = false;
    bool standardize_returns = true;
    int64_t save_every_ts = 2000000;
    int n_checkpoints_to_keep = 15;
    int64_t random_seed = 42;
    bool train_against_old_versions = false;
    float train_against_old_chance = 0.15f;
    int64_t ts_per_version = 25000000;

    // Nexto fine-tuning mode
    bool nexto_mode = false;
    std::string reward_mode = "nexto";
    float frozen_nexto_opponent_chance = 0.0f;
    int64_t freestyle_ramp_steps = 1000000000LL;
    float freestyle_start_scale = 0.15f;
    std::string nexto_weights_path = "models/nexto/nexto-model.pt";
    int64_t critic_warmup_steps = 100000000;
    float critic_warmup_lr = 3e-4f;
    int nexto_extra_blocks = 0;
    int nexto_extra_mlp_width = 0;
    // KL penalty toward frozen original Nexto, so fine-tuning cannot drift away from good play.
    bool nexto_kl_anchor = false;
    float nexto_kl_coef = 0.0f;
    std::string nexto_kl_anchor_path = "frozen_nexto_original";

    // Nexto fine-tune reward weights (defaults = original Necto port values).
    std::unordered_map<std::string, float> nexto_reward = {
        {"goal_w", 10.0f}, {"concede_w", 0.0f}, {"win_prob_w", 10.0f}, {"goal_dist_w", 10.0f},
        {"goal_speed_bonus_w", 2.5f}, {"goal_dist_bonus_w", 2.5f}, {"demo_w", 8.0f},
        {"dist_w", 0.25f}, {"align_w", 0.25f}, {"boost_gain_w", 1.5f}, {"boost_lose_w", 0.8f},
        {"touch_grass_w", 0.005f}, {"touch_height_w", 3.0f}, {"touch_accel_w", 0.5f},
        {"flip_reset_w", 10.0f}, {"fs_air_dribble_touch_w", 0.25f}, {"fs_reset_followup_touch_w", 1.5f},
        {"fs_flick_or_musty_touch_w", 1.0f}, {"fs_wall_takeoff_touch_w", 0.4f},
    };

    // Replay starting positions. Shares are absolute episode probabilities.
    // 0 replay share keeps the previous kickoff/drill curriculum unchanged.
    float replay_start_share = 0.0f;
    float kickoff_start_share = 0.65f;
    float drill_start_share = 0.10f;
    std::string replay_states_path;

    CurriculumConfig curriculum;
    RewardScheduleConfig reward_schedule;
    SpaceAwarenessConfig space_awareness;
    WallTakeoffConfig wall_takeoff_detection;

    // Reward weights (all defaults match config.yaml)
    std::unordered_map<std::string, float> rewards = {
        {"goal_scored", 12.0f},
        {"velocity_ball_to_goal", 0.35f},
        {"touch_quality", 0.45f},
        {"boost_pickup", 0.25f},
        {"boost_discipline", 0.04f},
        {"demo_opponent", 2.5f},
        {"bump_opponent", 0.30f},
        {"kickoff_speedflip", 0.40f},
        {"shadow_positioning", 0.06f},
        {"safe_clear_under_pressure", 0.65f},
        {"idle_penalty", -0.05f},

        {"wave_dash", 1.50f},
        {"zap_dash", 1.50f},
        {"wall_dash", 1.40f},
        {"chain_dash", 1.80f},
        {"half_flip", 0.90f},
        {"fast_recovery", 0.35f},
        {"supersonic_speed", 0.04f},

        {"wall_takeoff", 1.60f},
        {"wall_takeoff_air_touch", 1.20f},
        {"empty_wall_jump", -0.25f},
        {"air_touch", 0.70f},
        {"air_dribble", 0.30f},
        {"flip_reset", 6.00f},
        {"multi_reset_bonus", 5.00f},
        {"flip_after_reset", 2.20f},
        {"musty_flick", 3.50f},
        {"maktuf_reset", 4.00f},
        {"arsenal_reset", 3.20f},
        {"combo_dribble_reset", 3.00f},
        {"combo_takeoff_dribble", 0.80f},
        {"combo_takeoff_chain", 4.00f},
        {"freestyle_goal_bonus", 8.00f},
    };

    float GetWeight(const std::string& key, float fallback = 0.0f) const {
        auto it = rewards.find(key);
        return (it != rewards.end()) ? it->second : fallback;
    }

    static std::string Trim(const std::string& s) {
        size_t start = 0;
        while (start < s.size() && std::isspace((unsigned char)s[start])) start++;
        size_t end = s.size();
        while (end > start && std::isspace((unsigned char)s[end - 1])) end--;
        return s.substr(start, end - start);
    }

    static std::string StripCommentAndQuotes(const std::string& raw) {
        std::string s;
        bool inQuotes = false;
        char quoteChar = 0;
        for (size_t i = 0; i < raw.size(); ++i) {
            char c = raw[i];
            if (!inQuotes && (c == '"' || c == '\'')) {
                inQuotes = true;
                quoteChar = c;
                continue;
            }
            if (inQuotes && c == quoteChar) {
                inQuotes = false;
                continue;
            }
            if (!inQuotes && c == '#') {
                break;
            }
            s.push_back(c);
        }
        return Trim(s);
    }

    static bool ParseBool(const std::string& v) {
        std::string lo = v;
        std::transform(lo.begin(), lo.end(), lo.begin(), ::tolower);
        return lo == "true" || lo == "yes" || lo == "1";
    }

    static std::vector<int> ParseIntList(const std::string& v) {
        std::vector<int> res;
        std::string s = v;
        for (char& c : s) {
            if (c == '[' || c == ']' || c == ',') c = ' ';
        }
        std::istringstream iss(s);
        int x;
        while (iss >> x) res.push_back(x);
        return res;
    }

    bool LoadFromYaml(const std::string& path) {
        std::ifstream f(path);
        if (!f.good()) {
            std::cerr << "[Config] Warning: could not open " << path << ", using built-in defaults.\n";
            return false;
        }

        std::string line;
        std::string sec0, sec1, sec2;
        while (std::getline(f, line)) {
            // Strip CR
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::string trimmed = Trim(line);
            if (trimmed.empty() || trimmed[0] == '#') continue;

            int indent = 0;
            while (indent < (int)line.size() && line[indent] == ' ') indent++;

            auto colon = trimmed.find(':');
            if (colon == std::string::npos) continue;

            std::string key = Trim(trimmed.substr(0, colon));
            std::string val = StripCommentAndQuotes(trimmed.substr(colon + 1));

            if (indent == 0) {
                sec0 = key;
                sec1.clear();
                sec2.clear();
                continue;
            }
            if (val.empty()) {
                if (indent <= 2) { sec1 = key; sec2.clear(); }
                else { sec2 = key; }
                continue;
            }

            try {
                if (sec0 == "paths") {
                    if (key == "collision_meshes") collision_meshes = val;
                    else if (key == "checkpoints_cpp_dir") checkpoints_dir = val;
                    else if (key == "data_dir") data_dir = val;
                } else if (sec0 == "environment") {
                    if (key == "team_size") team_size = std::stoi(val);
                    else if (key == "spawn_opponents") spawn_opponents = ParseBool(val);
                    else if (key == "action_repeat") action_repeat = std::stoi(val);
                    else if (key == "no_touch_timeout_seconds") no_touch_timeout_seconds = std::stof(val);
                    else if (key == "game_timeout_seconds") game_timeout_seconds = std::stof(val);
                    else if (key == "rlbot_delay") rlbot_delay = ParseBool(val);
                } else if (sec0 == "ppo" || sec0 == "cpp") {
                    if (key == "num_games") num_games = std::stoi(val);
                    else if (key == "num_threads") num_threads = std::stoi(val);
                    else if (key == "device") device = val;
                    else if (key == "timestep_limit") timestep_limit = std::stoll(val);
                    else if (key == "ts_per_iteration") ts_per_iteration = std::stoll(val);
                    else if (key == "ppo_batch_size") ppo_batch_size = std::stoll(val);
                    else if (key == "ppo_minibatch_size") ppo_minibatch_size = std::stoll(val);
                    else if (key == "ppo_epochs") ppo_epochs = std::stoi(val);
                    else if (key == "ppo_ent_coef") ppo_ent_coef = std::stof(val);
                    else if (key == "ppo_clip_range") ppo_clip_range = std::stof(val);
                    else if (key == "gae_gamma") gae_gamma = std::stof(val);
                    else if (key == "gae_lambda") gae_lambda = std::stof(val);
                    else if (key == "policy_lr") policy_lr = std::stof(val);
                    else if (key == "critic_lr") critic_lr = std::stof(val);
                    else if (key == "policy_layer_sizes") { auto v = ParseIntList(val); if (!v.empty()) policy_layer_sizes = v; }
                    else if (key == "critic_layer_sizes") { auto v = ParseIntList(val); if (!v.empty()) critic_layer_sizes = v; }
                    else if (key == "shared_head_layer_sizes") shared_head_layer_sizes = ParseIntList(val);
                    else if (key == "add_layer_norm") add_layer_norm = ParseBool(val);
                    else if (key == "standardize_obs") standardize_obs = ParseBool(val);
                    else if (key == "standardize_returns") standardize_returns = ParseBool(val);
                    else if (key == "save_every_ts") save_every_ts = std::stoll(val);
                    else if (key == "n_checkpoints_to_keep") n_checkpoints_to_keep = std::stoi(val);
                    else if (key == "random_seed") random_seed = std::stoll(val);
                    else if (key == "train_against_old_versions") train_against_old_versions = ParseBool(val);
                    else if (key == "train_against_old_chance") train_against_old_chance = std::stof(val);
                    else if (key == "ts_per_version") ts_per_version = std::stoll(val);
                    else if (key == "target_kl") target_kl = std::stof(val);
                } else if (sec0 == "nexto") {
                    if (key == "enabled") nexto_mode = ParseBool(val);
                    else if (key == "weights_path") nexto_weights_path = val;
                    else if (key == "critic_warmup_steps") critic_warmup_steps = std::stoll(val);
                    else if (key == "critic_warmup_lr") critic_warmup_lr = std::stof(val);
                    else if (key == "reward_mode") reward_mode = val;
                    else if (key == "frozen_nexto_opponent_chance") frozen_nexto_opponent_chance = std::stof(val);
                    else if (key == "freestyle_ramp_steps") freestyle_ramp_steps = std::stoll(val);
                    else if (key == "freestyle_start_scale") freestyle_start_scale = std::stof(val);
                    else if (key == "extra_blocks") nexto_extra_blocks = std::stoi(val);
                    else if (key == "extra_mlp_width") nexto_extra_mlp_width = std::stoi(val);
                    else if (key == "kl_anchor") nexto_kl_anchor = ParseBool(val);
                    else if (key == "kl_coef") nexto_kl_coef = std::stof(val);
                    else if (key == "kl_anchor_path") nexto_kl_anchor_path = val;
                    else if (nexto_reward.count(key)) nexto_reward[key] = std::stof(val);
                } else if (sec0 == "curriculum") {
                    if (sec1.empty()) {
                        if (key == "enabled") curriculum.enabled = ParseBool(val);
                        else if (key == "replay_start_share") replay_start_share = std::stof(val);
                        else if (key == "kickoff_start_share") kickoff_start_share = std::stof(val);
                        else if (key == "drill_start_share") drill_start_share = std::stof(val);
                        else if (key == "replay_states_path") replay_states_path = val;
                        else if (key == "stage_2_start_ts") curriculum.stage_2_start_ts = std::stoll(val);
                        else if (key == "stage_3_start_ts") curriculum.stage_3_start_ts = std::stoll(val);
                        else if (key == "stage_4_start_ts") curriculum.stage_4_start_ts = std::stoll(val);
                    } else if (sec1 == "stages" && !sec2.empty()) {
                        int sIdx = -1;
                        if (sec2.find("stage_1") != std::string::npos) sIdx = 0;
                        else if (sec2.find("stage_2") != std::string::npos) sIdx = 1;
                        else if (sec2.find("stage_3") != std::string::npos) sIdx = 2;
                        else if (sec2.find("stage_4") != std::string::npos) sIdx = 3;
                        if (sIdx >= 0) {
                            float p = std::stof(val);
                            auto& st = curriculum.stages[sIdx];
                            if (key == "kickoff") st.kickoff = p;
                            else if (key == "ground_dribble_recovery") st.ground_dribble_recovery = p;
                            else if (key == "wall_roll_setup") st.wall_roll_setup = p;
                            else if (key == "wall_under_ball") st.wall_under_ball = p;
                            else if (key == "air_dribble_setup") st.air_dribble_setup = p;
                            else if (key == "high_aerial_reset") st.high_aerial_reset = p;
                        }
                    }
                } else if (sec0 == "reward_schedule") {
                    if (key == "zero_sum_opponent_weight") reward_schedule.zero_sum_opponent_weight = std::stof(val);
                    else if (key == "anneal_enabled") reward_schedule.anneal_enabled = ParseBool(val);
                    else if (key == "anneal_start_ts") reward_schedule.anneal_start_ts = std::stoll(val);
                    else if (key == "anneal_end_ts") reward_schedule.anneal_end_ts = std::stoll(val);
                    else if (key == "shaping_min_factor") reward_schedule.shaping_min_factor = std::stof(val);
                } else if (sec0 == "space_awareness") {
                    if (key == "enabled") space_awareness.enabled = ParseBool(val);
                    else if (key == "pressure_dist_uu") space_awareness.pressure_dist_uu = std::stof(val);
                    else if (key == "free_space_dist_uu") space_awareness.free_space_dist_uu = std::stof(val);
                    else if (key == "min_freestyle_mult") space_awareness.min_freestyle_mult = std::stof(val);
                    else if (key == "max_freestyle_mult") space_awareness.max_freestyle_mult = std::stof(val);
                    else if (key == "pressure_safe_mult") space_awareness.pressure_safe_mult = std::stof(val);
                } else if (sec0 == "wall_takeoff_detection") {
                    if (key == "window_seconds") wall_takeoff_detection.window_seconds = std::stof(val);
                    else if (key == "jump_after_touch_seconds") wall_takeoff_detection.jump_after_touch_seconds = std::stof(val);
                    else if (key == "follow_seconds") wall_takeoff_detection.follow_seconds = std::stof(val);
                    else if (key == "follow_distance_uu") wall_takeoff_detection.follow_distance_uu = std::stof(val);
                    else if (key == "cooldown_seconds") wall_takeoff_detection.cooldown_seconds = std::stof(val);
                    else if (key == "empty_jump_distance_uu") wall_takeoff_detection.empty_jump_distance_uu = std::stof(val);
                    else if (key == "empty_jump_grace_seconds") wall_takeoff_detection.empty_jump_grace_seconds = std::stof(val);
                    else if (key == "empty_jump_min_height_uu") wall_takeoff_detection.empty_jump_min_height_uu = std::stof(val);
                } else if (sec0 == "rewards") {
                    rewards[key] = std::stof(val);
                }
            } catch (...) {
                std::cerr << "[Config] Skipped unparseable entry: " << sec0 << "." << key << " = " << val << "\n";
            }
        }
        return true;
    }
};

} // namespace Freestyle
