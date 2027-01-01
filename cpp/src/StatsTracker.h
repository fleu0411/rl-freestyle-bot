#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <unordered_map>

#include <nlohmann/json.hpp>
#include "Config.h"

namespace Freestyle {

enum class ScenarioKind : int {
    Kickoff = 0,
    GroundDribbleRecovery = 1,
    WallRollSetup = 2,
    WallUnderBall = 3,
    AirDribbleSetup = 4,
    HighAerialReset = 5,
    DefendRollToNet = 6,
    OpponentDribble = 7,
    FiftyFifty = 8,
    LooseMidfield = 9,
    Count = 10
};

inline const char* ScenarioName(ScenarioKind k) {
    switch (k) {
        case ScenarioKind::Kickoff: return "kickoff";
        case ScenarioKind::GroundDribbleRecovery: return "ground_dribble_recovery";
        case ScenarioKind::WallRollSetup: return "wall_roll_setup";
        case ScenarioKind::WallUnderBall: return "wall_under_ball";
        case ScenarioKind::AirDribbleSetup: return "air_dribble_setup";
        case ScenarioKind::HighAerialReset: return "high_aerial_reset";
        case ScenarioKind::DefendRollToNet: return "defend_roll_to_net";
        case ScenarioKind::OpponentDribble: return "opponent_dribble";
        case ScenarioKind::FiftyFifty: return "fifty_fifty";
        case ScenarioKind::LooseMidfield: return "loose_midfield";
        default: return "kickoff";
    }
}

struct ArenaEpisodeMeta {
    ScenarioKind scenario = ScenarioKind::Kickoff;
    int stage = 1;
};

struct StatsTracker {
    std::atomic<int64_t> cumulative_timesteps{0};

    // Core totals
    std::atomic<int64_t> flip_resets{0};
    std::atomic<int64_t> multi_reset{0};
    std::atomic<int64_t> air_touches{0};
    std::atomic<int64_t> wall_takeoffs{0};
    std::atomic<int64_t> wall_takeoff_air_touch{0};
    std::atomic<int64_t> empty_wall_jump{0};
    std::atomic<int64_t> wave_dash{0};
    std::atomic<int64_t> zap_dash{0};
    std::atomic<int64_t> wall_dash{0};
    std::atomic<int64_t> chain_dash{0};
    std::atomic<int64_t> half_flip{0};
    std::atomic<int64_t> musty{0};
    std::atomic<int64_t> maktuf{0};
    std::atomic<int64_t> arsenal{0};
    std::atomic<int64_t> combo_dribble_reset{0};
    std::atomic<int64_t> combo_takeoff_dribble{0};
    std::atomic<int64_t> combo_takeoff_chain{0};
    std::atomic<int64_t> freestyle_goal{0};
    std::atomic<int64_t> goals{0};
    std::atomic<int64_t> ball_touches{0};
    std::atomic<int64_t> ground_dribbles{0};
    std::atomic<int64_t> roof_dribbles{0};
    std::atomic<int64_t> roof_dribble_steps{0};
    std::atomic<int64_t> ground_pushes{0};
    std::atomic<int64_t> flicks{0};
    std::atomic<int64_t> saves_clears{0};
    std::atomic<int64_t> wall_touches{0};
    std::atomic<int64_t> aerial_touches{0};
    std::atomic<int64_t> air_dribble_touches{0};
    std::atomic<int64_t> speed_flips{0};
    std::atomic<int64_t> kickoff_speedflips{0};
    std::atomic<int64_t> kickoff_first_touch_count{0};
    std::atomic<double> kickoff_first_touch_time_sum{0.0};
    std::atomic<double> current_lr{0.0002};
    static constexpr int kRewardShareTerms = 25;
    std::atomic<double> reward_abs_sum[kRewardShareTerms] = {};
    int64_t prev_ball_touches = 0;
    int64_t prev_empty_wall_jump = 0;

    void AddRewardShareSample(int idx, double absVal) {
        if (idx >= 0 && idx < kRewardShareTerms && absVal > 0.0) {
            AddAtomicDouble(reward_abs_sum[idx], absVal);
        }
    }

    // Game counters
    std::atomic<int64_t> games{0};
    std::atomic<int64_t> games_1v1{0};
    std::atomic<int64_t> games_drills{0};
    std::atomic<int64_t> games_goal{0};
    std::atomic<int64_t> games_timeout{0};
    std::atomic<int64_t> games_stage[4] = {{0}, {0}, {0}, {0}};
    std::atomic<int64_t> games_scenario[10] = {{0}, {0}, {0}, {0}, {0}, {0}};

    // Running averages (per reporting window)
    std::atomic<int64_t> speed_samples{0};
    std::atomic<double> speed_sum{0.0};
    std::atomic<double> ball_z_sum{0.0};
    std::atomic<double> reward_sum{0.0};
    std::atomic<int64_t> reward_samples{0};

    std::chrono::steady_clock::time_point start_time = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last_write_time = std::chrono::steady_clock::now();
    int64_t last_write_ts = 0;

    // Last snapshot for computing deltas
    int64_t prev_flip_resets = 0;
    int64_t prev_air_touches = 0;
    int64_t prev_wall_takeoffs = 0;
    int64_t prev_dashes = 0;
    int64_t prev_goals = 0;

    std::mutex io_mutex;

    void RecordGameEnd(ScenarioKind scenario, int stage, bool goal_ended) {
        games.fetch_add(1, std::memory_order_relaxed);
        if (scenario == ScenarioKind::Kickoff)
            games_1v1.fetch_add(1, std::memory_order_relaxed);
        else
            games_drills.fetch_add(1, std::memory_order_relaxed);

        if (goal_ended)
            games_goal.fetch_add(1, std::memory_order_relaxed);
        else
            games_timeout.fetch_add(1, std::memory_order_relaxed);

        if (stage >= 1 && stage <= 4)
            games_stage[stage - 1].fetch_add(1, std::memory_order_relaxed);
        int sc = (int)scenario;
        if (sc >= 0 && sc < (int)ScenarioKind::Count)
            games_scenario[sc].fetch_add(1, std::memory_order_relaxed);
    }

    void AddAtomicDouble(std::atomic<double>& target, double delta) {
        double old = target.load(std::memory_order_relaxed);
        while (!target.compare_exchange_weak(old, old + delta, std::memory_order_relaxed)) {}
    }

    void LoadPreviousIfExists(const std::filesystem::path& data_dir) {
        std::filesystem::path stats_path = data_dir / "training_stats.json";
        if (!std::filesystem::exists(stats_path)) return;
        try {
            std::ifstream f(stats_path);
            auto j = nlohmann::json::parse(f);
            if (j.value("detector_version", "") != "1.0.1-cpp") return;
            if (j.contains("totals")) {
                auto& t = j["totals"];
                flip_resets.store(t.value("flip_resets", 0LL));
                air_touches.store(t.value("air_touches", 0LL));
                wall_takeoffs.store(t.value("wall_takeoffs", 0LL));
                goals.store(t.value("goals", 0LL));
            }
            if (j.contains("extra_totals")) {
                auto& e = j["extra_totals"];
                multi_reset.store(e.value("multi_reset", 0LL));
                wall_takeoff_air_touch.store(e.value("wall_takeoff_air_touch", 0LL));
                empty_wall_jump.store(e.value("empty_wall_jump", 0LL));
                wave_dash.store(e.value("wave_dash", 0LL));
                zap_dash.store(e.value("zap_dash", 0LL));
                wall_dash.store(e.value("wall_dash", 0LL));
                chain_dash.store(e.value("chain_dash", 0LL));
                half_flip.store(e.value("half_flip", 0LL));
                musty.store(e.value("musty", 0LL));
                maktuf.store(e.value("maktuf", 0LL));
                arsenal.store(e.value("arsenal", 0LL));
                combo_dribble_reset.store(e.value("combo_dribble_reset", 0LL));
                combo_takeoff_dribble.store(e.value("combo_takeoff_dribble", 0LL));
                combo_takeoff_chain.store(e.value("combo_takeoff_chain", 0LL));
                freestyle_goal.store(e.value("freestyle_goal", 0LL));
                ball_touches.store(e.value("ball_touches", 0LL));
                ground_dribbles.store(e.value("ground_dribbles", 0LL));
                roof_dribbles.store(e.value("roof_dribbles", 0LL));
                roof_dribble_steps.store(e.value("roof_dribble_steps", 0LL));
                ground_pushes.store(e.value("ground_pushes", 0LL));
                flicks.store(e.value("flicks", 0LL));
                saves_clears.store(e.value("saves_clears", 0LL));
            }
            if (j.contains("games")) {
                auto& g = j["games"];
                games.store(g.value("games", 0LL));
                games_1v1.store(g.value("games_1v1", 0LL));
                games_drills.store(g.value("games_drills", 0LL));
                games_goal.store(g.value("games_goal", 0LL));
                games_timeout.store(g.value("games_timeout", 0LL));
                for (int i = 0; i < 4; ++i)
                    games_stage[i].store(g.value("games_stage_" + std::to_string(i + 1), 0LL));
                for (int i = 0; i < (int)ScenarioKind::Count; ++i)
                    games_scenario[i].store(g.value(std::string("games_") + ScenarioName((ScenarioKind)i), 0LL));
            }
            prev_flip_resets = flip_resets.load();
            prev_air_touches = air_touches.load();
            prev_wall_takeoffs = wall_takeoffs.load();
            prev_dashes = wave_dash.load() + wall_dash.load() + chain_dash.load();
            prev_goals = goals.load();
        } catch (...) {}
    }

    void WriteJson(
        const std::filesystem::path& data_dir,
        const KitConfig& cfg,
        int64_t total_ts,
        int forced_stage,
        const std::string& latest_ckpt,
        const std::string& status = "running"
    ) {
        std::lock_guard<std::mutex> lock(io_mutex);
        std::filesystem::create_directories(data_dir);

        auto now = std::chrono::steady_clock::now();
        double dt = std::max(1e-3, std::chrono::duration<double>(now - last_write_time).count());
        double elapsed_s = std::chrono::duration<double>(now - start_time).count();
        int64_t delta_ts = std::max<int64_t>(0, total_ts - last_write_ts);
        double sps = (double)delta_ts / dt;
        double avg_sps = elapsed_s > 0.1 ? (double)total_ts / elapsed_s : sps;
        double ingame_hours = ((double)total_ts * (double)cfg.action_repeat) / (120.0 * 3600.0);

        last_write_time = now;
        last_write_ts = total_ts;

        int stage = cfg.curriculum.GetStage(total_ts, forced_stage);

        int64_t sp_n = speed_samples.exchange(0, std::memory_order_relaxed);
        double avg_speed = sp_n > 0 ? speed_sum.exchange(0.0, std::memory_order_relaxed) / (double)sp_n : 0.0;
        double avg_ball_z = sp_n > 0 ? ball_z_sum.exchange(0.0, std::memory_order_relaxed) / (double)sp_n : 0.0;
        int64_t rw_n = reward_samples.exchange(0, std::memory_order_relaxed);
        double avg_reward = rw_n > 0 ? reward_sum.exchange(0.0, std::memory_order_relaxed) / (double)rw_n : 0.0;

        int64_t tot_resets = flip_resets.load(std::memory_order_relaxed);
        int64_t tot_air = air_touches.load(std::memory_order_relaxed);
        int64_t tot_wall = wall_takeoffs.load(std::memory_order_relaxed);
        int64_t tot_wave = wave_dash.load(std::memory_order_relaxed);
        int64_t tot_zap = zap_dash.load(std::memory_order_relaxed);
        int64_t tot_wdash = wall_dash.load(std::memory_order_relaxed);
        int64_t tot_chain = chain_dash.load(std::memory_order_relaxed);
        int64_t tot_dashes = tot_wave + tot_wdash + tot_chain;
        int64_t tot_goals = goals.load(std::memory_order_relaxed);
        int64_t tot_games = games.load(std::memory_order_relaxed);

        int64_t d_resets = tot_resets - prev_flip_resets; prev_flip_resets = tot_resets;
        int64_t d_air = tot_air - prev_air_touches; prev_air_touches = tot_air;
        int64_t d_wall = tot_wall - prev_wall_takeoffs; prev_wall_takeoffs = tot_wall;
        int64_t d_dashes = tot_dashes - prev_dashes; prev_dashes = tot_dashes;
        int64_t d_goals = tot_goals - prev_goals; prev_goals = tot_goals;
        int64_t tot_touches = ball_touches.load(std::memory_order_relaxed);
        int64_t d_touches = tot_touches - prev_ball_touches; prev_ball_touches = tot_touches;
        int64_t tot_ewj = empty_wall_jump.load(std::memory_order_relaxed);
        int64_t d_ewj = tot_ewj - prev_empty_wall_jump; prev_empty_wall_jump = tot_ewj;

        static constexpr const char* kTermNames[kRewardShareTerms] = {
            "goal", "goal_potential", "vel_ball_to_goal", "contact_quality",
            "speed_toward_ball", "face_ball", "possession_carry", "boost_economy",
            "demo_attack", "shadow_defense", "recover_1v1", "aerial_touch",
            "air_dribble", "flip_reset_gated", "flick", "pressure_flick",
            "musty_flick", "wall_pop_setup", "chain_dash_progress", "empty_wall_jump",
            "shot_on_target", "defensive_clear", "kickoff", "roof_dribble",
            "speed_flip"
        };
        double term_vals[kRewardShareTerms];
        double total_abs = 0.0;
        for (int k = 0; k < kRewardShareTerms; ++k) {
            term_vals[k] = reward_abs_sum[k].exchange(0.0, std::memory_order_relaxed);
            total_abs += term_vals[k];
        }
        nlohmann::json reward_shares = nlohmann::json::object();
        nlohmann::json reward_alarms = nlohmann::json::array();
        if (total_abs > 1e-9) {
            for (int k = 0; k < kRewardShareTerms; ++k) {
                double pct = (term_vals[k] / total_abs) * 100.0;
                reward_shares[kTermNames[k]] = std::round(pct * 100.0) / 100.0;
                // Alarm if any single non-goal reward exceeds 30% of total absolute reward
                if (k != 0 && pct > 30.0) {
                    reward_alarms.push_back(
                        std::string("non_goal_share_over_30pct:") + kTermNames[k] + "=" + std::to_string((int)std::round(pct)) + "%"
                    );
                }
            }
        }
        double dm = std::max(0.001, (double)delta_ts / 1e6);
        if (delta_ts >= 500000 && (double)d_dashes / dm > 500.0 && (double)d_touches / dm < 200.0) {
            reward_alarms.push_back("dash_explosion_without_touches");
        }
        if (delta_ts >= 500000 && (double)d_ewj / dm > 500.0 && (double)d_touches / dm < 200.0) {
            reward_alarms.push_back("empty_wall_jump_explosion_without_touches");
        }

        double epoch_now = std::chrono::duration<double>(
            std::chrono::system_clock::now().time_since_epoch()
        ).count();

        nlohmann::json games_obj = {
            {"games", tot_games},
            {"games_1v1", games_1v1.load(std::memory_order_relaxed)},
            {"games_drills", games_drills.load(std::memory_order_relaxed)},
            {"games_goal", games_goal.load(std::memory_order_relaxed)},
            {"games_timeout", games_timeout.load(std::memory_order_relaxed)},
        };
        for (int i = 0; i < 4; ++i)
            games_obj["games_stage_" + std::to_string(i + 1)] = games_stage[i].load(std::memory_order_relaxed);
        for (int i = 0; i < (int)ScenarioKind::Count; ++i)
            games_obj[std::string("games_") + ScenarioName((ScenarioKind)i)] = games_scenario[i].load(std::memory_order_relaxed);

        nlohmann::json payload = {
            {"updated_at", epoch_now},
            {"backend", "gigalearncpp"},
            {"status", status},
            {"cumulative_timesteps", total_ts},
            {"sps", std::round(sps * 10.0) / 10.0},
            {"avg_sps", std::round(avg_sps * 10.0) / 10.0},
            {"ingame_hours", std::round(ingame_hours * 100.0) / 100.0},
            {"elapsed_seconds", std::round(elapsed_s * 10.0) / 10.0},
            {"curriculum_stage", stage},
            {"curriculum_label", CurriculumConfig::StageLabel(stage)},
            {"avg_reward", std::round(avg_reward * 10000.0) / 10000.0},
            {"current_lr", current_lr.load(std::memory_order_relaxed)},
            {"reward_mode", cfg.reward_mode},
            {"reward_shares", reward_shares},
            {"reward_alarms", reward_alarms},
            {"avg_car_speed", std::round(avg_speed * 10.0) / 10.0},
            {"avg_ball_height", std::round(avg_ball_z * 10.0) / 10.0},
            {"latest_checkpoint", latest_ckpt},
            {"totals", {
                {"flip_resets", tot_resets},
                {"air_touches", tot_air},
                {"wall_takeoffs", tot_wall},
                {"dashes", tot_dashes},
                {"goals", tot_goals},
            }},
            {"extra_totals", {
                {"multi_reset", multi_reset.load(std::memory_order_relaxed)},
                {"wall_takeoff_air_touch", wall_takeoff_air_touch.load(std::memory_order_relaxed)},
                {"empty_wall_jump", empty_wall_jump.load(std::memory_order_relaxed)},
                {"wave_dash", tot_wave},
                {"zap_dash", tot_zap},
                {"wall_dash", tot_wdash},
                {"chain_dash", tot_chain},
                {"half_flip", half_flip.load(std::memory_order_relaxed)},
                {"musty", musty.load(std::memory_order_relaxed)},
                {"maktuf", maktuf.load(std::memory_order_relaxed)},
                {"arsenal", arsenal.load(std::memory_order_relaxed)},
                {"combo_dribble_reset", combo_dribble_reset.load(std::memory_order_relaxed)},
                {"combo_takeoff_dribble", combo_takeoff_dribble.load(std::memory_order_relaxed)},
                {"combo_takeoff_chain", combo_takeoff_chain.load(std::memory_order_relaxed)},
                {"freestyle_goal", freestyle_goal.load(std::memory_order_relaxed)},
                {"ball_touches", ball_touches.load(std::memory_order_relaxed)},
                {"ground_dribbles", ground_dribbles.load(std::memory_order_relaxed)},
                {"roof_dribbles", roof_dribbles.load(std::memory_order_relaxed)},
                {"roof_dribble_steps", roof_dribble_steps.load(std::memory_order_relaxed)},
                {"ground_pushes", ground_pushes.load(std::memory_order_relaxed)},
                {"flicks", flicks.load(std::memory_order_relaxed)},
                {"saves_clears", saves_clears.load(std::memory_order_relaxed)},
                {"wall_touches", wall_touches.load(std::memory_order_relaxed)},
                {"aerial_touches", aerial_touches.load(std::memory_order_relaxed)},
                {"air_dribble_touches", air_dribble_touches.load(std::memory_order_relaxed)},
                {"speed_flips", speed_flips.load(std::memory_order_relaxed)},
                {"kickoff_speedflips", kickoff_speedflips.load(std::memory_order_relaxed)},
                {"kickoff_avg_first_touch_s", kickoff_first_touch_count.load() > 0 ? std::round(kickoff_first_touch_time_sum.load() / (double)kickoff_first_touch_count.load() * 1000.0) / 1000.0 : 0.0},
                {"flip_resets", flip_resets.load(std::memory_order_relaxed)},
            }},
            {"persistent_counters", true},
            {"games", games_obj},
            {"games_played", tot_games},
            {"tracked_goals", tot_goals},
            {"goals_per_game", tot_games > 0 ? std::round(((double)tot_goals / (double)tot_games) * 1000.0) / 1000.0 : 0.0},
            {"detector_version", "2.0.0-coconut-cpp"},
            {"recent", {
                {"flip_resets", d_resets},
                {"air_touches", d_air},
                {"wall_takeoffs", d_wall},
                {"dashes", d_dashes},
                {"goals", d_goals},
            }},
        };

        try {
            std::filesystem::path prog_path = data_dir / "progress.json";
            std::ofstream pf(prog_path);
            pf << nlohmann::json{{"cumulative_timesteps", total_ts}, {"stage", stage}}.dump();

            std::filesystem::path tmp_path = data_dir / "training_stats.json.tmp";
            std::filesystem::path stats_path = data_dir / "training_stats.json";
            {
                std::ofstream sf(tmp_path);
                sf << payload.dump(2);
            }
            std::filesystem::rename(tmp_path, stats_path);
        } catch (...) {}

        std::cout << "[Stage " << stage << "] Steps: " << total_ts
                  << " | SPS: " << (int64_t)sps
                  << " | Sim: " << (std::round(ingame_hours * 10.0) / 10.0) << "h"
                  << " | Games: " << tot_games
                  << " | Goals: " << tot_goals
                  << " | AirTouches: " << tot_air
                  << " | WallTakeoffs: " << tot_wall
                  << " | Resets: " << tot_resets
                  << " | Mustys: " << musty.load(std::memory_order_relaxed)
                  << " | Touches: " << ball_touches.load(std::memory_order_relaxed)
                  << " | Dribbles: " << ground_dribbles.load(std::memory_order_relaxed)
                  << " | Flicks: " << flicks.load(std::memory_order_relaxed)
                  << " | Dashes: " << tot_dashes
                  << std::endl;
    }
};

} // namespace Freestyle
