#pragma once
#include <iterator>
// Staged solo wall-freestyle reward system with:
// - Stage A: controlled air touches, air proximity, boost efficiency, ground-hit penalty
// - Stage B: air dribble chains, ball-to-net air progress, chain-scaled goal bonus
// - Stage C: flip resets (gated by flip-use followup), musty flicks (air & ground),
//            directional air flicks, and ballistic shot-quality scoring
// - Stage D hooks (counters & detectors active in all stages; reward weights default 0 in A-C):
//            multi flip resets (2x/3x/4x quad rapid resets), Arsenal-style musty,
//            TKO-style resets, and pogos (under-ball reset -> flip-touch -> reset chains)
// - Shot quality: ballistic goal-line crossing prediction (corner + top-shelf placement,
//   shot speed, mechanic finisher bonus, smaller on-target near-miss reward, zero for weak rollers).
// - Anti-exploit guards: zero reward for spinning/hovering, empty wall jump & far-flip penalties,
//   hard per-touch and per-episode caps.

#include <RLGymCPP/Rewards/Reward.h>
#include <RLGymCPP/CommonValues.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <stdexcept>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <unordered_map>
#include <iostream>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "Helpers.h"
#include "WallFreestyleStarts.h"

namespace Freestyle {

// ---- Ballistic goal-line crossing predictor (Blue attacking Orange net at y = +5120) ----
struct ShotPrediction {
    bool headingToNet = false;
    bool onTarget = false;
    bool nearMiss = false;       // Crossbar / post / just-wide high-quality shot
    bool isWeakRoller = false;
    float timeToGoalLine = 0.0f;
    float crossX = 0.0f;
    float crossZ = 0.0f;
    float speed = 0.0f;
    float placementScore = 0.0f; // 0 = low center (goalie zone), 1 = top corner
    float speedScore = 0.0f;     // 0 at 650 uu/s, 1 at 2150+ uu/s
};

inline ShotPrediction PredictGoalLineCrossing(const Vec& ballPos, const Vec& ballVel) {
    ShotPrediction p{};
    constexpr float GOAL_Y = 5120.0f;
    constexpr float GOAL_HALF_W = 892.755f;
    constexpr float GOAL_H = 642.775f;
    constexpr float GRAVITY = 650.0f;

    p.speed = SafeNorm(ballVel);
    if (ballVel.y <= 320.0f || ballPos.y >= GOAL_Y + 200.0f) {
        return p;
    }

    float dy = std::max(0.0f, GOAL_Y - ballPos.y);
    float t = dy / ballVel.y;
    if (t < 0.0f || t > 3.6f) {
        return p;
    }

    p.headingToNet = true;
    p.timeToGoalLine = t;
    p.crossX = ballPos.x + ballVel.x * t;
    p.crossZ = ballPos.z + ballVel.z * t - 0.5f * GRAVITY * t * t;

    // Detect weak rollers: ball hugging the floor with low speed.
    if (p.speed < 650.0f || (ballPos.z < 135.0f && std::fabs(ballVel.z) < 90.0f && p.speed < 900.0f)) {
        p.isWeakRoller = true;
    }

    // Placement: reward corners (|x| -> post) and top shelf (z -> crossbar), away from low center.
    float xFrac = std::clamp(std::fabs(p.crossX) / 820.0f, 0.0f, 1.0f);
    float zFrac = std::clamp((p.crossZ - 110.0f) / 470.0f, 0.0f, 1.0f);
    p.placementScore = std::clamp(0.50f * xFrac + 0.45f * zFrac + 0.25f * (xFrac * zFrac), 0.0f, 1.0f);
    p.speedScore = std::clamp((p.speed - 650.0f) / 1500.0f, 0.0f, 1.0f);

    bool inWidth = std::fabs(p.crossX) <= (GOAL_HALF_W - 45.0f);
    bool inHeight = (p.crossZ >= 55.0f && p.crossZ <= (GOAL_H - 40.0f));
    p.onTarget = inWidth && inHeight && !p.isWeakRoller;

    // Near miss: hits post/crossbar/just outside frame, still non-roller and fast.
    bool nearWidth = std::fabs(p.crossX) <= (GOAL_HALF_W + 180.0f);
    bool nearHeight = (p.crossZ >= 90.0f && p.crossZ <= (GOAL_H + 150.0f));
    p.nearMiss = (!p.onTarget) && nearWidth && nearHeight && !p.isWeakRoller && (p.speed >= 800.0f);

    return p;
}

// ---- Configuration for Wall Freestyle Rewards & Curriculum ----
struct WallFreestyleConfig {
    // Curriculum auto-advance (0=A, 1=B, 2=C, 3=D)
    int start_stage = 0;
    bool auto_advance = true;
    int64_t min_steps_stage_a = 40000000;
    int64_t min_steps_stage_b = 120000000;
    int64_t min_steps_stage_c = 400000000;

    // Stage A weights
    float w_air_touch = 4.5f;
    float w_air_proximity = 0.035f;
    float w_boost_waste = -0.025f;
    float w_ball_ground = -3.0f;
    float w_empty_wall_jump = -0.6f;
    float w_far_flip_penalty = -0.15f;

    // Stage B weights
    float w_air_dribble_chain = 3.0f;     // Per touch in chain, scaled by min(chain, 8)
    float w_ball_to_net_air = 1.8f;       // Controlled air touch moving ball toward net
    float w_no_bounce_dribble_goal = 12.0f; // Per chain touch (3..6), once per episode, scaled by placement

    // Rolling curriculum gates (config_freestyle.yaml: curriculum_gates)
    int64_t rolling_window_steps = 40000000;
    int64_t rolling_min_observed_steps = 20000000;
    int64_t curriculum_check_interval = 10000000;
    int64_t gate_min_episodes = 500;
    double gate_a1_rate = 0.70;
    double gate_a2_rate = 0.70;
    // Conditional B -> C thresholds: only attempts with 2+ controlled close air touches.
    double gate_b_controlled_attempt_rate = 0.70;
    int64_t gate_b_min_controlled_attempts = 20000;
    double gate_b_chain5_rate = 0.70;
    double gate_b_nobounce_goal_rate = 0.70;
    double gate_b_placement = 0.50;
    double gate_c_reset_touch_rate = 0.70;
    double gate_c_nobounce_goal_rate = 0.70;
    double gate_d_advanced_rate = 0.70;
    // 0: no-bounce goals with average placement >= gate_b_placement (preferred)
    // 1: each counted goal must individually be no-bounce and well placed
    // 2: goals that are no-bounce or well placed
    int gate_b_goal_mode = 0;
    float close_distance = 380.0f;       // Existing air-dribble chain proximity gate
    float chain_max_touch_interval = 1.15f;
    float lost_ball_distance = 650.0f;   // Existing continuous proximity limit
    int gate_a2_touches = 2;
    int gate_b_chain_touches = 5;
    int gate_required_checks = 3;
    int64_t gate_required_span = 20000000;
    float w_long_close_chain = 1.75f;
    int long_chain_cap = 10;

    // Shot quality & goal weights
    float w_goal_base = 25.0f;
    float w_goal_chain_bonus = 10.0f;     // Per chain touch up to 6
    float w_goal_placement = 35.0f;       // Corner + top-shelf bonus
    float w_goal_speed = 25.0f;           // Fast shot bonus
    float w_goal_mechanic_dribble = 12.0f;
    float w_goal_mechanic_reset = 25.0f;
    float w_goal_mechanic_musty = 30.0f;
    float w_shot_on_target = 10.0f;       // Controlled aerial on-target shot (scaled by placement/speed)
    float w_shot_near_miss = 4.0f;        // Controlled high-corner post/crossbar near miss

    // Stage C weights
    float w_flip_reset_gain = 3.0f;       // Small confirmation on 4-wheel air reset
    float w_flip_reset_followup = 18.0f;  // Main payout only when regained flip hits ball!
    float w_musty_flick = 16.0f;          // Air or ground musty flick
    float w_directional_air_flick = 10.0f;// Air dribble flip shot toward net

    // Stage D hooks (default 0.0 in stages A-C; auto-activated in stage D or via config)
    float w_multi_reset_hook = 0.0f;      // Multi-reset 2x/3x/4x quad rapid resets
    float w_arsenal_musty_hook = 0.0f;    // Flip reset -> musty flick
    float w_tko_reset_hook = 0.0f;        // Reset -> rapid flip touch -> next reset
    float w_pogo_hook = 0.0f;             // Under-ball reset -> flip touch -> reset chain

    // Anti-exploit caps
    StartWeights start_weights = DefaultStartWeights();
    // Practice starts still train and report their own stats, but do not count toward stage gates.
    std::array<bool, START_VARIANT_BUCKETS> gate_excluded_starts = [] {
        std::array<bool, START_VARIANT_BUCKETS> x{};
        x[(int)WallDrillVariant::BallOnCarWall] = true;
        x[(int)WallDrillVariant::AirDribbleMid] = true;
        x[(int)WallDrillVariant::ResetReady] = true;
        return x;
    }();

    float dodge_touch_window = 0.25f;
    float wasted_flip_penalty = 0.60f;
    float w_close_momentum = 0.08f;
    float w_soft_first_touch = 1.0f;
    float max_touch_reward_per_ep = 55.0f;
    int max_paid_resets_per_ep = 4;
};

// A scoring episode counts as a clean air-dribble goal only if the final touch
// belonged to an air chain of at least 3 touches, the ball never bounced after
// becoming airborne, and the goal followed that touch within 3.5 s.
inline bool IsNoBounceDribbleGoal(bool scored, bool bounced, int finalAirChain, float secondsSinceFinalTouch) {
    return scored && !bounced && finalAirChain >= 3 && secondsSinceFinalTouch >= 0.0f && secondsSinceFinalTouch <= 3.5f;
}

inline float CrossingPlacement(float x, float z) {
    float xFrac = std::clamp(std::fabs(x) / 820.0f, 0.0f, 1.0f);
    float zFrac = std::clamp((z - 110.0f) / 470.0f, 0.0f, 1.0f);
    return std::clamp(0.50f * xFrac + 0.45f * zFrac + 0.25f * (xFrac * zFrac), 0.0f, 1.0f);
}

inline float NoBounceDribbleGoalBonus(const WallFreestyleConfig& cfg, int stage, bool qualifies, bool weakRoller, int chain, float placement) {
    if (stage < 1 || !qualifies || weakRoller || chain < 3) return 0.0f;
    int capped = std::min(chain, cfg.long_chain_cap);
    return cfg.w_no_bounce_dribble_goal * (float)capped * (0.35f + 0.65f * std::clamp(placement, 0.0f, 1.0f));
}

inline float LongCloseChainReward(const WallFreestyleConfig& cfg, int chain) {
    if (chain < 2 || chain > cfg.long_chain_cap) return 0.0f;
    float units = chain < 5 ? 0.5f + 0.5f * (float)(chain - 1)
                            : 3.5f + 1.0f * (float)(chain - 5);
    return cfg.w_long_close_chain * units;
}

// Reads the top-level curriculum_gates section. Unknown keys or invalid values
// stop training so a typo cannot silently leave the defaults in place.
inline void LoadWallCurriculumConfig(const std::string& path, WallFreestyleConfig& cfg) {
    std::ifstream in(path);
    if (!in.is_open()) throw std::runtime_error("Cannot open curriculum config: " + path);
    auto trim = [](std::string x) {
        size_t a = x.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return std::string();
        size_t b = x.find_last_not_of(" \t\r\n");
        return x.substr(a, b - a + 1);
    };

    std::unordered_map<std::string, std::function<void(const std::string&)>> fields;
    auto number = [](const std::string& v) {
        size_t used = 0;
        double d = std::stod(v, &used);
        if (used != v.size() || !std::isfinite(d)) throw std::runtime_error("Invalid number: " + v);
        return d;
    };
    auto rate = [&](const char* k, double& dst) {
        fields[k] = [&, k](const std::string& v) {
            double d = number(v);
            if (d < 0.0 || d > 1.0) throw std::runtime_error(std::string(k) + " must be between 0 and 1");
            dst = d;
        };
    };
    auto integer = [&](const char* k, int64_t& dst, int64_t lo) {
        fields[k] = [&, k, lo](const std::string& v) {
            double d = number(v);
            if (d < (double)lo || d > 1e15 || std::floor(d) != d)
                throw std::runtime_error(std::string(k) + " has an invalid integer value");
            dst = (int64_t)d;
        };
    };
    auto small = [&](const char* k, int& dst, int lo, int hi) {
        fields[k] = [&, k, lo, hi](const std::string& v) {
            double d = number(v);
            if (d < lo || d > hi || std::floor(d) != d)
                throw std::runtime_error(std::string(k) + " has an invalid integer value");
            dst = (int)d;
        };
    };
    auto real = [&](const char* k, float& dst) {
        fields[k] = [&, k](const std::string& v) {
            double d = number(v);
            if (d < 0.0 || d > 100000.0) throw std::runtime_error(std::string(k) + " is out of range");
            dst = (float)d;
        };
    };

    rate("a_controlled_touch", cfg.gate_a1_rate);
    rate("a_two_close_touches", cfg.gate_a2_rate);
    rate("b_controlled_attempt", cfg.gate_b_controlled_attempt_rate);
    integer("b_min_controlled_attempts", cfg.gate_b_min_controlled_attempts, 1);
    rate("b_chain5_given_control", cfg.gate_b_chain5_rate);
    rate("b_nobounce_goal_given_control", cfg.gate_b_nobounce_goal_rate);
    // Legacy names remain accepted; the explicit conditional names take precedence.
    double legacyChain = cfg.gate_b_chain5_rate, legacyGoal = cfg.gate_b_nobounce_goal_rate;
    rate("b_chain5", legacyChain);
    rate("b_nobounce_goal", legacyGoal);
    rate("b_placement", cfg.gate_b_placement);
    rate("c_reset_touch", cfg.gate_c_reset_touch_rate);
    rate("c_nobounce_goal", cfg.gate_c_nobounce_goal_rate);
    rate("d_advanced_move", cfg.gate_d_advanced_rate);
    integer("rolling_window_steps", cfg.rolling_window_steps, 2000000);
    integer("min_observed_steps", cfg.rolling_min_observed_steps, 1);
    integer("check_interval_steps", cfg.curriculum_check_interval, 1);
    integer("min_episodes", cfg.gate_min_episodes, 1);
    integer("required_span_steps", cfg.gate_required_span, 0);
    integer("min_steps_stage_a", cfg.min_steps_stage_a, 0);
    integer("min_steps_stage_b", cfg.min_steps_stage_b, 0);
    integer("min_steps_stage_c", cfg.min_steps_stage_c, 0);
    small("required_checks", cfg.gate_required_checks, 1, 1000);
    small("a_close_chain_touches", cfg.gate_a2_touches, 2, 100);
    small("b_close_chain_touches", cfg.gate_b_chain_touches, 2, 100);
    small("long_chain_cap", cfg.long_chain_cap, 3, 100);
    real("close_distance", cfg.close_distance);
    real("chain_max_touch_interval", cfg.chain_max_touch_interval);
    real("lost_ball_distance", cfg.lost_ball_distance);
    real("long_close_chain_reward", cfg.w_long_close_chain);
    real("no_bounce_dribble_goal_reward", cfg.w_no_bounce_dribble_goal);
    real("dodge_touch_window", cfg.dodge_touch_window);
    real("wasted_flip_penalty", cfg.wasted_flip_penalty);
    real("close_momentum_reward", cfg.w_close_momentum);
    real("soft_first_touch_reward", cfg.w_soft_first_touch);
    fields["b_goal_mode"] = [&](const std::string& v) {
        if (v == "nobounce_and_average_placement") cfg.gate_b_goal_mode = 0;
        else if (v == "nobounce_and_each_placed") cfg.gate_b_goal_mode = 1;
        else if (v == "nobounce_or_placed") cfg.gate_b_goal_mode = 2;
        else throw std::runtime_error("Invalid b_goal_mode: " + v);
    };
    std::unordered_map<std::string, std::function<void(const std::string&)>> startFields;
    for (int stage = 0; stage < 4; ++stage) {
        for (int v = 0; v < START_VARIANT_COUNT; ++v) {
            std::string key = std::string(1, "abcd"[stage]) + "_" + StartVariantName(v);
            startFields[key] = [&, stage, v, key](const std::string& value) {
                double d = number(value);
                if (d < 0.0 || d > 1000000.0)
                    throw std::runtime_error(key + " must be a start weight between 0 and 1000000");
                cfg.start_weights[stage][v] = d;
            };
        }
    }
    fields["gate_excluded_starts"] = [&](const std::string& value) {
        if (value.size() < 2 || value.front() != '[' || value.back() != ']')
            throw std::runtime_error("gate_excluded_starts must be a list like [BallOnCarWall, AirDribbleMid, ResetReady]");
        std::array<bool, START_VARIANT_BUCKETS> excluded{};
        std::string body = trim(value.substr(1, value.size() - 2));
        if (!body.empty()) {
            size_t start = 0;
            while (true) {
                size_t comma = body.find(',', start);
                std::string name = trim(body.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
                if (name.size() >= 2 && ((name.front() == '"' && name.back() == '"') ||
                                         (name.front() == '\'' && name.back() == '\'')))
                    name = trim(name.substr(1, name.size() - 2));
                int foundVariant = -1;
                for (int v = 0; v < START_VARIANT_COUNT; ++v)
                    if (name == StartVariantName(v)) foundVariant = v;
                if (foundVariant < 0)
                    throw std::runtime_error("Unknown start variant in gate_excluded_starts: " + name);
                if (excluded[foundVariant])
                    throw std::runtime_error("Duplicate start variant in gate_excluded_starts: " + name);
                excluded[foundVariant] = true;
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
        cfg.gate_excluded_starts = excluded;
    };
    fields["auto_advance"] = [&](const std::string& v) {
        if (v == "true") cfg.auto_advance = true;
        else if (v == "false") cfg.auto_advance = false;
        else throw std::runtime_error("auto_advance must be true or false");
    };

    bool inSection = false, found = false;
    bool inStarts = false, foundStarts = false;
    std::unordered_set<std::string> seen;
    std::string line;
    int lineNo = 0;
    while (std::getline(in, line)) {
        ++lineNo;
        size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::string t = trim(line);
        if (t.empty()) continue;
        if (!std::isspace((unsigned char)line[0])) {
            inSection = (t == "curriculum_gates:");
            inStarts = (t == "start_weights:");
            if (inStarts) {
                if (foundStarts) throw std::runtime_error("Duplicate start_weights section");
                foundStarts = true;
            } else if (t.rfind("start_weights", 0) == 0) {
                throw std::runtime_error("start_weights must be a YAML block section");
            }
            if (inSection) {
                if (found) throw std::runtime_error("Duplicate curriculum_gates section");
                found = true;
            } else if (t.rfind("curriculum_gates", 0) == 0) {
                throw std::runtime_error("curriculum_gates must be a YAML block section");
            }
            continue;
        }
        if (!inSection && !inStarts) continue;
        try {
            size_t colon = t.find(':');
            if (colon == std::string::npos) throw std::runtime_error("Expected key: value");
            std::string k = trim(t.substr(0, colon)), v = trim(t.substr(colon + 1));
            if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\'')))
                v = v.substr(1, v.size() - 2);
            auto& active = inStarts ? startFields : fields;
            std::string section = inStarts ? "start_weights" : "curriculum_gates";
            auto it = active.find(k);
            if (it == active.end()) throw std::runtime_error("Unknown " + section + " key: " + k);
            if (!seen.insert(section + "." + k).second) throw std::runtime_error("Duplicate " + section + " key: " + k);
            // Also accept gate_excluded_starts written as an indented YAML list.
            if (!inStarts && k == "gate_excluded_starts" && v.empty()) {
                std::string items;
                while (in.peek() != std::char_traits<char>::eof()) {
                    std::streampos pos = in.tellg();
                    std::string next;
                    std::getline(in, next);
                    size_t h = next.find('#');
                    if (h != std::string::npos) next.resize(h);
                    std::string nt = trim(next);
                    if (nt.empty()) { ++lineNo; continue; }
                    if (!std::isspace((unsigned char)next[0]) || nt.rfind("- ", 0) != 0) {
                        in.clear();
                        in.seekg(pos);
                        break;
                    }
                    ++lineNo;
                    if (!items.empty()) items += ", ";
                    items += trim(nt.substr(2));
                }
                v = "[" + items + "]";
            }
            it->second(v);
        } catch (const std::exception& e) {
            throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": " + e.what());
        }
    }
    if (seen.count("curriculum_gates.b_chain5") && !seen.count("curriculum_gates.b_chain5_given_control"))
        cfg.gate_b_chain5_rate = legacyChain;
    if (seen.count("curriculum_gates.b_nobounce_goal") && !seen.count("curriculum_gates.b_nobounce_goal_given_control"))
        cfg.gate_b_nobounce_goal_rate = legacyGoal;
    for (int stage = 0; stage < 4; ++stage) {
        double total = 0.0;
        for (double w : cfg.start_weights[stage]) {
            if (!std::isfinite(w) || w < 0.0) throw std::runtime_error("Invalid start weight");
            total += w;
        }
        if (total <= 0.0)
            throw std::runtime_error(path + ": start_weights for stage " + std::string(1, "ABCD"[stage]) + " must not all be zero");
        if (stage < 3) {
            double counted = 0.0;
            for (int v = 0; v < START_VARIANT_COUNT; ++v)
                if (!cfg.gate_excluded_starts[v]) counted += cfg.start_weights[stage][v];
            if (counted <= 0.0)
                throw std::runtime_error(path + ": stage " + std::string(1, "ABCD"[stage]) +
                                         " must have at least one start variant that counts toward its gates");
        }
    }
}

enum GateMetric : int {
    GM_EPISODES = 0,
    GM_A1,
    GM_A2,
    GM_CHAIN5,
    GM_NOBOUNCE,
    GM_GOOD_PLACEMENT,
    GM_NOBOUNCE_PLACED,
    GM_NOBOUNCE_OR_PLACED,
    GM_RESET_TOUCH,
    GM_GOALS,
    GM_GOAL_PLACEMENT,
    GM_NOBOUNCE_PLACEMENT,
    GM_MULTI2,
    GM_MULTI3,
    GM_MULTI4,
    GM_ARSENAL,
    GM_TKO,
    GM_POGO,
    GM_MUSTY_AIR,
    GM_MUSTY_GROUND,
    GM_CTRL_CHAIN5,
    GM_CTRL_NOBOUNCE,
    GM_CTRL_NOBOUNCE_PLACED,
    GM_CTRL_NOBOUNCE_OR_PLACED,
    GM_CTRL_NOBOUNCE_PLACEMENT,
    GM_RESET_ATTEMPT,
    GM_COUNT
};

inline const char* GateMetricKey(int m) {
    static const char* keys[GM_COUNT] = {
        "episodes", "gate_a1_rate", "gate_a2_rate", "chain5_rate",
        "nobounce_goal_rate", "good_placement_goal_rate",
        "nobounce_placed_goal_rate", "nobounce_or_placed_goal_rate",
        "reset_touch_rate", "goal_rate", "", "",
        "advanced_multi_reset_2_rate", "advanced_multi_reset_3_rate",
        "advanced_multi_reset_4_rate", "advanced_arsenal_musty_rate",
        "advanced_tko_rate", "advanced_pogo_rate",
        "advanced_musty_air_rate", "advanced_musty_ground_rate",
        "", "", "", "", "", "reset_attempt_rate"
    };
    return keys[m];
}

inline bool IsBaseGateMetric(int k) {
    return k >= 1 && k <= GM_RESET_ATTEMPT && k != GM_GOAL_PLACEMENT &&
           k != GM_NOBOUNCE_PLACEMENT && (k < GM_CTRL_CHAIN5 || k == GM_RESET_ATTEMPT);
}
// Last bucket is reserved for unknown starts.
// Additional buckets after the start variants duplicate original-start episodes by wall.
using GateCounts = std::array<std::array<int64_t, GM_COUNT>, ALL_GATE_BUCKETS>;

inline double GateRatio(int64_t n, int64_t d) {
    return d > 0 ? (double)n / (double)d : 0.0;
}

// Conditional rates for either one start variant or the sum of all variants.
inline std::string ConditionalGateJson(const WallFreestyleConfig& cfg, const std::array<int64_t, GM_COUNT>& c) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    int64_t ctrl = c[GM_A2];
    int goalMetric = cfg.gate_b_goal_mode == 1 ? GM_CTRL_NOBOUNCE_PLACED :
                     cfg.gate_b_goal_mode == 2 ? GM_CTRL_NOBOUNCE_OR_PLACED : GM_CTRL_NOBOUNCE;
    double placement = c[GM_CTRL_NOBOUNCE] > 0
        ? (double)c[GM_CTRL_NOBOUNCE_PLACEMENT] / (1000.0 * (double)c[GM_CTRL_NOBOUNCE]) : 0.0;
    o << "\"controlled_attempts\":" << ctrl << ","
      << "\"controlled_attempt_rate\":" << GateRatio(ctrl, c[GM_EPISODES]) << ","
      << "\"chain5_given_control_rate\":" << GateRatio(c[GM_CTRL_CHAIN5], ctrl) << ","
      << "\"nobounce_goal_given_control_rate\":" << GateRatio(c[GM_CTRL_NOBOUNCE], ctrl) << ","
      << "\"placed_goal_given_control_rate\":" << GateRatio(c[GM_CTRL_NOBOUNCE_PLACED], ctrl) << ","
      << "\"gate_b_goal_given_control_rate\":" << GateRatio(c[goalMetric], ctrl) << ","
      << "\"rolling_avg_nobounce_goal_placement_given_control\":" << placement << ","
      << "\"reset_attempts\":" << c[GM_RESET_ATTEMPT] << ","
      << "\"reset_touch_given_reset_rate\":" << GateRatio(c[GM_RESET_TOUCH], c[GM_RESET_ATTEMPT]);
    return o.str();
}




// ---- Thread-safe Stats Tracker for Wall Freestyle ----
struct WallFreestyleStats {
    std::atomic<int> curriculum_stage{0}; // 0=A, 1=B, 2=C, 3=D
    std::atomic<int64_t> total_timesteps{0};
    std::atomic<int64_t> total_episodes{0};
    std::atomic<int64_t> total_air_touches{0};
    std::atomic<int64_t> total_chain_sum{0};
    std::atomic<int64_t> max_air_dribble_chain{0};
    std::atomic<int64_t> total_flip_resets{0};
    std::atomic<int64_t> total_flip_reset_followups{0};
    std::atomic<int64_t> total_goals{0};
    std::atomic<int64_t> goals_off_chains{0};
    std::atomic<int64_t> mechanic_goals{0};
    std::atomic<int64_t> shots_on_target{0};
    std::atomic<int64_t> shots_near_miss{0};

    // Long-run freestyle moves
    std::atomic<int64_t> multi_resets_2{0};
    std::atomic<int64_t> multi_resets_3{0};
    std::atomic<int64_t> multi_resets_4{0};
    std::atomic<int64_t> best_reset_chain{0};
    std::atomic<int64_t> arsenal_mustys{0};
    std::atomic<int64_t> tko_resets{0};
    std::atomic<int64_t> best_tko_chain{0};
    std::atomic<int64_t> pogo_chains{0};
    std::atomic<int64_t> best_pogo_chain{0};
    std::atomic<int64_t> musty_air{0};
    std::atomic<int64_t> musty_ground{0};

    // Lock-free atomic fixed-point (*1000) accumulators (zero mutex contention across 64 threads)
    std::mutex acc_mutex; // Only used in WriteStats (once per ~1M steps)
    std::atomic<int64_t> ep_len_ms_sum{0};
    std::atomic<int64_t> shot_placement_milli{0};
    std::atomic<int64_t> shot_speed_milli{0};
    std::atomic<int64_t> shot_samples{0};
    std::atomic<int64_t> goal_placement_milli{0};
    std::atomic<int64_t> goal_speed_milli{0};
    std::atomic<int64_t> goal_samples{0};

    // Reward term sums (*1000 fixed-point, flushed once per episode)
    std::atomic<int64_t> rew_air_touch_milli{0};
    std::atomic<int64_t> rew_air_proximity_milli{0};
    std::atomic<int64_t> rew_air_dribble_chain_milli{0};
    std::atomic<int64_t> rew_ball_to_net_air_milli{0};
    std::atomic<int64_t> rew_shot_quality_milli{0};
    std::atomic<int64_t> rew_goal_milli{0};
    std::atomic<int64_t> rew_flip_reset_milli{0};
    std::atomic<int64_t> rew_musty_milli{0};
    std::atomic<int64_t> rew_penalties_milli{0};
    std::atomic<int64_t> atomic_chain_record{1};

    // Milestone "firsts" & consistency tracking -> data_freestyle/milestones.jsonl
    std::filesystem::path data_dir;
    std::mutex milestone_mutex;
    std::unordered_set<std::string> logged_milestones;
    int64_t last_logged_chain_record = 1; // Next record fires at >= 3, then +2 each time

    void RecordMilestone(const std::string& event, const std::string& detailsJson) {
        std::lock_guard<std::mutex> lock(milestone_mutex);
        if (event != "longest_air_dribble_chain_record") {
            if (!logged_milestones.insert(event).second) return;
        }
        if (data_dir.empty()) return;
        std::filesystem::create_directories(data_dir);
        auto now = std::chrono::system_clock::now();
        std::time_t nowT = std::chrono::system_clock::to_time_t(now);
        char timeBuf[64];
        std::strftime(timeBuf, sizeof(timeBuf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&nowT));
        int64_t step = total_timesteps.load(std::memory_order_relaxed);
        if (step < 200000) return;
        std::ofstream f(data_dir / "milestones.jsonl", std::ios::app);
        if (f.is_open()) {
            f << "{\"step\":" << step
              << ",\"timestamp\":\"" << timeBuf << "\""
              << ",\"event\":\"" << event << "\""
              << ",\"details\":" << detailsJson << "}\n";
        }
    }

    void MaybeRecordChainRecord(int64_t chainLen) {
        if (chainLen < 3) return;
        if (chainLen < atomic_chain_record.load(std::memory_order_relaxed) + 2) return;
        std::lock_guard<std::mutex> lock(milestone_mutex);
        if (chainLen >= last_logged_chain_record + 2) {
            last_logged_chain_record = chainLen;
            atomic_chain_record.store(chainLen, std::memory_order_relaxed);
            if (data_dir.empty()) return;
            std::filesystem::create_directories(data_dir);
            auto now = std::chrono::system_clock::now();
            std::time_t nowT = std::chrono::system_clock::to_time_t(now);
            char timeBuf[64];
            std::strftime(timeBuf, sizeof(timeBuf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&nowT));
            int64_t step = total_timesteps.load(std::memory_order_relaxed);
            if (step < 200000) return;
            std::ofstream f(data_dir / "milestones.jsonl", std::ios::app);
            if (f.is_open()) {
                f << "{\"step\":" << step
                  << ",\"timestamp\":\"" << timeBuf << "\""
                  << ",\"event\":\"longest_air_dribble_chain_record\""
                  << ",\"details\":{\"chain_touches\":" << chainLen << "}}\n";
            }
        }
    }

    void CheckConsistentRates(int64_t ts) {
        if (ts < 1000000) return; // Require at least 1M steps before calling anything consistent
        double mSteps = (double)ts / 1e6;
        auto check = [&](const char* name, int64_t count) {
            double rate = (double)count / mSteps;
            if (rate >= 1.0) {
                std::ostringstream d;
                d << std::fixed << std::setprecision(2) << "{\"rate_per_m\":" << rate << ",\"count\":" << count << "}";
                RecordMilestone(std::string("consistent_") + name, d.str());
            }
        };
        check("air_dribble_goal_no_bounce", no_bounce_chain_goals.load(std::memory_order_relaxed));
        check("flip_reset", total_flip_resets.load(std::memory_order_relaxed));
        check("flip_reset_touch", total_flip_reset_followups.load(std::memory_order_relaxed));
        check("reset_goal", reset_goals.load(std::memory_order_relaxed));
        check("double_reset_chain", multi_resets_2.load(std::memory_order_relaxed));
        check("triple_reset_chain", multi_resets_3.load(std::memory_order_relaxed));
        check("quad_reset_chain", multi_resets_4.load(std::memory_order_relaxed));
        check("musty", musty_air.load(std::memory_order_relaxed) + musty_ground.load(std::memory_order_relaxed));
        check("arsenal_musty", arsenal_mustys.load(std::memory_order_relaxed));
        check("tko_reset", tko_resets.load(std::memory_order_relaxed));
        check("pogo_chain", pogo_chains.load(std::memory_order_relaxed));
        check("corner_freestyle_goal", corner_freestyle_goals.load(std::memory_order_relaxed));
    }

    std::atomic<int64_t> no_bounce_chain_goals{0};
    std::atomic<int64_t> reset_goals{0};
    std::atomic<int64_t> corner_freestyle_goals{0};

    // Rolling window for stage advancement & interval reporting
    int64_t prev_snap_ts = 0;
    double prev_snap_time = 0.0;
    int64_t stage_enter_ts = 0;

    std::atomic<int64_t> no_bounce_dribble_goals{0};
    std::atomic<int64_t> rew_no_bounce_milli{0};

    std::array<std::array<std::atomic<int64_t>, GM_COUNT>, ALL_GATE_BUCKETS> gate_counts{};

    // Cumulative since this trainer process started.
    std::atomic<int64_t> dodge_air_touches{0}, normal_air_touches{0}, reset_dodge_air_touches{0};
    std::atomic<int64_t> first_air_touches{0}, first_air_dodge_touches{0}, wasted_flips{0};

    struct RollSnap {
        int64_t ts = 0, episodes = 0, air = 0, chain = 0, noBounce = 0, chainGoals = 0, resetFollowups = 0;
        GateCounts gates{};
    };
    struct RollingMetrics {
        int64_t episodes = 0, span = 0;
        double airTouches = 0, chain = 0, noBounceRate = 0, goalChainRate = 0, resetFollowRate = 0;
        GateCounts gates{};

        int64_t Count(int m) const {
            int64_t n = 0;
            for (int v = 0; v < START_VARIANT_BUCKETS; ++v) n += gates[v][m];
            return n;
        }
        double Rate(int m) const {
            int64_t n = Count(GM_EPISODES);
            return n > 0 ? (double)Count(m) / (double)n : 0.0;
        }
        std::array<int64_t, GM_COUNT> Totals() const {
            std::array<int64_t, GM_COUNT> c{};
            for (int k = 0; k < GM_COUNT; ++k) c[k] = Count(k);
            return c;
        }
        double ControlledRate(int metric) const { return GateRatio(Count(metric), Count(GM_A2)); }
        double ControlledNoBouncePlacement() const {
            int64_t n = Count(GM_CTRL_NOBOUNCE);
            return n > 0 ? (double)Count(GM_CTRL_NOBOUNCE_PLACEMENT) / (1000.0 * (double)n) : 0.0;
        }
        double NoBouncePlacement() const {
            int64_t n = Count(GM_NOBOUNCE);
            return n > 0 ? (double)Count(GM_NOBOUNCE_PLACEMENT) / (1000.0 * (double)n) : 0.0;
        }
    };
    int64_t active_rolling_window = 40000000;
    std::mutex roll_mutex;
    std::deque<RollSnap> roll_snaps;
    int64_t last_check_ts = -1;
    int bc_consecutive_checks = 0;
    int64_t bc_first_pass_ts = -1;

    RollSnap CurrentSnap(int64_t ts) const {
        RollSnap c;
        c.ts = ts;
        c.episodes = total_episodes.load(std::memory_order_relaxed);
        c.air = total_air_touches.load(std::memory_order_relaxed);
        c.chain = total_chain_sum.load(std::memory_order_relaxed);
        c.noBounce = no_bounce_dribble_goals.load(std::memory_order_relaxed);
        c.chainGoals = goals_off_chains.load(std::memory_order_relaxed);
        c.resetFollowups = total_flip_reset_followups.load(std::memory_order_relaxed);
        for (int v = 0; v < ALL_GATE_BUCKETS; ++v)
            for (int k = 0; k < GM_COUNT; ++k)
                c.gates[v][k] = gate_counts[v][k].load(std::memory_order_relaxed);
        return c;
    }

    // Caller holds roll_mutex. Snapshots every ~2M steps; episodes only update atomics.
    RollingMetrics RollingLocked(int64_t ts, int64_t windowSteps = 40000000) {
        RollSnap now = CurrentSnap(ts);
        if (roll_snaps.empty()) {
            RollSnap base = now;
            // At process start the counters may already hold a few episodes; use them only if none existed.
            if (ts == 0) { base = RollSnap{}; }
            roll_snaps.push_back(base);
        } else if (ts - roll_snaps.back().ts >= 2000000) {
            roll_snaps.push_back(now);
        }
        // Drop snapshots older than needed, keeping one that is at or before the window start.
        while (roll_snaps.size() >= 2 && roll_snaps[1].ts <= ts - windowSteps) {
            roll_snaps.pop_front();
        }
        const RollSnap& base = roll_snaps.front();
        RollingMetrics m;
        m.span = ts - base.ts;
        m.episodes = now.episodes - base.episodes;
        for (int v = 0; v < ALL_GATE_BUCKETS; ++v)
            for (int k = 0; k < GM_COUNT; ++k)
                m.gates[v][k] = now.gates[v][k] - base.gates[v][k];
        if (m.episodes > 0) {
            double e = (double)m.episodes;
            m.airTouches = (double)(now.air - base.air) / e;
            m.chain = (double)(now.chain - base.chain) / e;
            m.noBounceRate = (double)(now.noBounce - base.noBounce) / e;
            m.goalChainRate = (double)(now.chainGoals - base.chainGoals) / e;
            m.resetFollowRate = (double)(now.resetFollowups - base.resetFollowups) / e;
        }
        return m;
    }

    RollingMetrics GetRolling(int64_t ts, int64_t windowSteps = 40000000) {
        std::lock_guard<std::mutex> lock(roll_mutex);
        return RollingLocked(ts, windowSteps);
    }

    void SaveCurriculumLocked() {
        if (data_dir.empty()) return;
        std::filesystem::create_directories(data_dir);
        auto tmp = data_dir / "curriculum_state.txt.tmp";
        {
            std::ofstream f(tmp, std::ios::trunc);
            if (!f.is_open()) return;
            f << curriculum_stage.load(std::memory_order_relaxed) << " " << stage_enter_ts << " " << 71
              << " " << (pendingFlipDemotionCheck ? 1 : 0) << "\n";
        }
        std::error_code ec;
        std::filesystem::rename(tmp, data_dir / "curriculum_state.txt", ec);
    }

    bool LoadCurriculum(int64_t currentTs) {
        std::lock_guard<std::mutex> lock(roll_mutex);
        if (data_dir.empty()) return false;
        std::ifstream f(data_dir / "curriculum_state.txt");
        int st = 0;
        int64_t entered = 0;
        if (!(f >> st >> entered)) return false;
        if (st < 0 || st > 3 || entered < 0) return false;
        int version = 0;
        if (!(f >> version)) version = 0;
        curriculum_stage.store(st, std::memory_order_relaxed);
        stage_enter_ts = std::min(entered, currentTs);
        if (version != 71) {
            bool demote = st > 0 && version != 70;
            if (st > 0 && version == 70) {
                // One-time reassessment when practice starts and original-flip touches stop counting.
                demote = true;
                std::ifstream statsFile(data_dir / "training_stats.json");
                std::string text((std::istreambuf_iterator<char>(statsFile)), std::istreambuf_iterator<char>());
                auto objectAt = [&](const std::string& src, const std::string& key) -> std::string {
                    size_t pos = src.find("\"" + key + "\"");
                    if (pos == std::string::npos) return "";
                    size_t begin = src.find('{', pos + key.size() + 2);
                    if (begin == std::string::npos) return "";
                    int depth = 0;
                    for (size_t i = begin; i < src.size(); ++i) {
                        if (src[i] == '{') ++depth;
                        else if (src[i] == '}' && --depth == 0) return src.substr(begin, i - begin + 1);
                    }
                    return "";
                };
                auto numberOf = [&](const std::string& src, const std::string& key) -> double {
                    size_t pos = src.find("\"" + key + "\"");
                    if (pos == std::string::npos) return 0.0;
                    pos = src.find(':', pos);
                    if (pos == std::string::npos) return 0.0;
                    try { return std::stod(src.substr(pos + 1)); } catch (...) { return 0.0; }
                };
                std::string variants = objectAt(text, "start_variants");
                double n = 0.0, a1 = 0.0, a2 = 0.0;
                for (int v = 0; v < START_VARIANT_COUNT; ++v) {
                    if (stats_cfg.gate_excluded_starts[v]) continue;
                    std::string obj = objectAt(variants, StartVariantName(v));
                    double e = numberOf(obj, "episodes");
                    n += e;
                    a1 += e * numberOf(obj, "gate_a1_rate");
                    a2 += e * numberOf(obj, "gate_a2_rate");
                }
                double share = std::clamp(numberOf(text, "dodge_air_touch_share"), 0.0, 1.0);
                if (n >= (double)stats_cfg.gate_min_episodes && n > 0.0) {
                    // Older logs do not separate dodge touches. Use the recorded share when available.
                    double r1 = (a1 / n) * (1.0 - share);
                    double r2 = (a2 / n) * (1.0 - share);
                    demote = r1 < stats_cfg.gate_a1_rate || r2 < stats_cfg.gate_a2_rate;
                    std::cout << "[Curriculum] Reassessing counted starts: a1 " << r1 << ", a2 " << r2
                              << " over " << (int64_t)n << " episodes." << std::endl;
                }
                // If the saved log is from before flip touches were measured, verify again after
                // collecting a fresh sample under the new rules.
                if (!demote && text.find("\"dodge_air_touch_share\"") == std::string::npos)
                    pendingFlipDemotionCheck = true;
            }
            if (demote) {
                std::cout << "[Curriculum] Saved stage " << StageName(st)
                          << " does not meet the current gates; returning to stage A. Training weights are unchanged."
                          << std::endl;
                curriculum_stage.store(0, std::memory_order_relaxed);
                stage_enter_ts = currentTs;
            }
            SaveCurriculumLocked();
        } else {
            int pending = 0;
            if (f >> pending) pendingFlipDemotionCheck = pending != 0;
        }
        return true;
    }

    void EnterStageLocked(int next, int64_t ts) {
        curriculum_stage.store(next, std::memory_order_relaxed);
        stage_enter_ts = ts;
        roll_snaps.clear();
        roll_snaps.push_back(CurrentSnap(ts));
        last_check_ts = ts;
        bc_consecutive_checks = 0;
        bc_first_pass_ts = -1;
        std::cout << "[Curriculum] Advanced to stage " << StageName(next) << " at " << ts << " timesteps" << std::endl;
        SaveCurriculumLocked();
    }

    static void UpdateMax(std::atomic<int64_t>& target, int64_t val) {
        int64_t cur = target.load(std::memory_order_relaxed);
        while (val > cur && !target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
    }

    static const char* StageName(int s) {
        switch (s) {
            case 0: return "A";
            case 1: return "B";
            case 2: return "C";
            default: return "D";
        }
    }

    static double BGoalRate(const WallFreestyleConfig& cfg, const RollingMetrics& m) {
        if (cfg.gate_b_goal_mode == 1) return m.Rate(GM_NOBOUNCE_PLACED);
        if (cfg.gate_b_goal_mode == 2) return m.Rate(GM_NOBOUNCE_OR_PLACED);
        return m.Rate(GM_NOBOUNCE);
    }
    // Sum only included starts; pooling counts weights each start by its actual episode count.
    static RollingMetrics CountedMetrics(const WallFreestyleConfig& cfg, const RollingMetrics& m) {
        RollingMetrics out = m;
        for (int v = 0; v < START_VARIANT_COUNT; ++v)
            if (cfg.gate_excluded_starts[v]) out.gates[v].fill(0);
        return out;
    }

    static bool GatePasses(const WallFreestyleConfig& cfg, int stage, const RollingMetrics& all) {
        const RollingMetrics m = CountedMetrics(cfg, all);
        if (m.Count(GM_EPISODES) < cfg.gate_min_episodes || m.span < cfg.rolling_min_observed_steps) return false;
        switch (stage) {
            case 0:
                return m.Rate(GM_A1) >= cfg.gate_a1_rate && m.Rate(GM_A2) >= cfg.gate_a2_rate;
            case 1: {
                int goalMetric = cfg.gate_b_goal_mode == 1 ? GM_CTRL_NOBOUNCE_PLACED :
                                 cfg.gate_b_goal_mode == 2 ? GM_CTRL_NOBOUNCE_OR_PLACED : GM_CTRL_NOBOUNCE;
                return m.Count(GM_A2) >= cfg.gate_b_min_controlled_attempts &&
                       m.Count(GM_A2) > 0 &&
                       m.Rate(GM_A2) >= cfg.gate_b_controlled_attempt_rate &&
                       m.ControlledRate(GM_CTRL_CHAIN5) >= cfg.gate_b_chain5_rate &&
                       m.ControlledRate(goalMetric) >= cfg.gate_b_nobounce_goal_rate &&
                       (cfg.gate_b_goal_mode != 0 ||
                        m.ControlledNoBouncePlacement() + 1e-9 >= cfg.gate_b_placement);
            }
            case 2:
                return m.Rate(GM_RESET_TOUCH) >= cfg.gate_c_reset_touch_rate &&
                       m.Rate(GM_NOBOUNCE) >= cfg.gate_c_nobounce_goal_rate;
            default:
                return false;
        }
    }

    bool pendingFlipDemotionCheck = false;

    void MaybeAdvanceStage(const WallFreestyleConfig& cfg, int64_t ts) {
        std::lock_guard<std::mutex> lock(roll_mutex);
        active_rolling_window = cfg.rolling_window_steps;
        int cur = curriculum_stage.load(std::memory_order_relaxed);
        // Cheap early exit between checks, while still recording snapshots.
        if (!roll_snaps.empty() && ts - roll_snaps.back().ts < 2000000 &&
            last_check_ts >= 0 && ts - last_check_ts < cfg.curriculum_check_interval) return;
        RollingMetrics m = RollingLocked(ts, cfg.rolling_window_steps);
        if (last_check_ts < 0) {
            last_check_ts = ts;
            return;
        }
        if (ts - last_check_ts < cfg.curriculum_check_interval) return;
        last_check_ts = ts;
        if (pendingFlipDemotionCheck) {
            const RollingMetrics counted = CountedMetrics(cfg, m);
            if (counted.Count(GM_EPISODES) >= cfg.gate_min_episodes) {
                pendingFlipDemotionCheck = false;
                if (cur > 0 && (counted.Rate(GM_A1) < cfg.gate_a1_rate ||
                                counted.Rate(GM_A2) < cfg.gate_a2_rate)) {
                    std::cout << "[Curriculum] Counted starts without original-flip touches: a1 "
                              << counted.Rate(GM_A1) << ", a2 " << counted.Rate(GM_A2)
                              << "; returning from stage " << StageName(cur) << " to stage A." << std::endl;
                    curriculum_stage.store(0, std::memory_order_relaxed);
                    stage_enter_ts = ts;
                    roll_snaps.clear();
                    roll_snaps.push_back(CurrentSnap(ts));
                    bc_consecutive_checks = 0;
                    bc_first_pass_ts = -1;
                    SaveCurriculumLocked();
                    return;
                }
                SaveCurriculumLocked();
            }
        }
        if (!cfg.auto_advance || cur >= 3) return;

        if (GatePasses(cfg, cur, m)) {
            if (bc_consecutive_checks == 0) bc_first_pass_ts = ts;
            bc_consecutive_checks++;
        } else {
            bc_consecutive_checks = 0;
            bc_first_pass_ts = -1;
        }
        bool minimum = cur == 0 ? ts >= cfg.min_steps_stage_a
                     : cur == 1 ? (ts - stage_enter_ts) >= cfg.min_steps_stage_b
                                : (ts - stage_enter_ts) >= cfg.min_steps_stage_c;
        if (minimum && bc_consecutive_checks >= cfg.gate_required_checks &&
            (ts - bc_first_pass_ts) >= cfg.gate_required_span) {
            EnterStageLocked(cur + 1, ts);
        }
    }

    // The stats tracker keeps only the values needed for JSON thresholds.
    WallFreestyleConfig stats_cfg;

    std::string GateJson(const RollingMetrics& allMetrics, int checks) const {
        // Exported top-level gate statistics use exactly the same starts as advancement.
        const RollingMetrics m = CountedMetrics(stats_cfg, allMetrics);
        std::ostringstream o;
        o << std::fixed << std::setprecision(4);
        for (int k = 1; k < GM_COUNT; ++k) {
            if (!IsBaseGateMetric(k)) continue;
            o << "\"" << GateMetricKey(k) << "\":" << m.Rate(k) << ",";
        }
        int64_t goals = m.Count(GM_GOALS);
        o << ConditionalGateJson(stats_cfg, m.Totals()) << ",";
        o << "\"gate_b_goal_rate\":" << BGoalRate(stats_cfg, m) << ",";
        o << "\"rolling_avg_nobounce_goal_placement\":" << m.NoBouncePlacement() << ",";
        o << "\"rolling_avg_goal_placement\":" << (goals > 0 ? m.Count(GM_GOAL_PLACEMENT) / (1000.0 * goals) : 0.0) << ",";
        // Aggregates over every start, including practice starts; informational only.
        {
            const RollingMetrics& all = allMetrics;
            for (int k = 1; k < GM_COUNT; ++k) {
                if (!IsBaseGateMetric(k)) continue;
                o << "\"" << GateMetricKey(k) << "_all_starts\":" << all.Rate(k) << ",";
            }
            auto c = all.Totals();
            int goalMetric = stats_cfg.gate_b_goal_mode == 1 ? GM_CTRL_NOBOUNCE_PLACED :
                             stats_cfg.gate_b_goal_mode == 2 ? GM_CTRL_NOBOUNCE_OR_PLACED : GM_CTRL_NOBOUNCE;
            o << "\"gate_episodes\":" << m.Count(GM_EPISODES) << ","
              << "\"gate_episodes_all_starts\":" << all.Count(GM_EPISODES) << ","
              << "\"controlled_attempts_all_starts\":" << c[GM_A2] << ","
              << "\"controlled_attempt_rate_all_starts\":" << GateRatio(c[GM_A2], c[GM_EPISODES]) << ","
              << "\"chain5_given_control_rate_all_starts\":" << GateRatio(c[GM_CTRL_CHAIN5], c[GM_A2]) << ","
              << "\"nobounce_goal_given_control_rate_all_starts\":" << GateRatio(c[GM_CTRL_NOBOUNCE], c[GM_A2]) << ","
              << "\"placed_goal_given_control_rate_all_starts\":" << GateRatio(c[GM_CTRL_NOBOUNCE_PLACED], c[GM_A2]) << ","
              << "\"gate_b_goal_given_control_rate_all_starts\":" << GateRatio(c[goalMetric], c[GM_A2]) << ","
              << "\"gate_b_goal_rate_all_starts\":" << BGoalRate(stats_cfg, all) << ","
              << "\"rolling_avg_nobounce_goal_placement_all_starts\":" << all.NoBouncePlacement() << ","
              << "\"rolling_avg_nobounce_goal_placement_given_control_all_starts\":" << all.ControlledNoBouncePlacement() << ","
              << "\"reset_attempts_all_starts\":" << c[GM_RESET_ATTEMPT] << ","
              << "\"reset_touch_given_reset_rate_all_starts\":" << GateRatio(c[GM_RESET_TOUCH], c[GM_RESET_ATTEMPT]) << ",";
            o << "\"gate_excluded_starts\":[";
            bool firstExcluded = true;
            for (int v = 0; v < START_VARIANT_COUNT; ++v) {
                if (!stats_cfg.gate_excluded_starts[v]) continue;
                if (!firstExcluded) o << ",";
                firstExcluded = false;
                o << "\"" << StartVariantName(v) << "\"";
            }
            o << "],";
        }
        o << "\"gate_consecutive_checks\":" << checks << ",";
        o << "\"gate_required_checks\":" << stats_cfg.gate_required_checks << ",";
        o << "\"gate_required_span_steps\":" << stats_cfg.gate_required_span << ",";
        o << "\"gate_a_passed\":" << (GatePasses(stats_cfg, 0, m) ? "true" : "false") << ",";
        o << "\"gate_b_passed\":" << (GatePasses(stats_cfg, 1, m) ? "true" : "false") << ",";
        o << "\"gate_c_passed\":" << (GatePasses(stats_cfg, 2, m) ? "true" : "false") << ",";
        o << "\"gate_thresholds\":{"
          << "\"gate_a1_rate\":" << stats_cfg.gate_a1_rate << ","
          << "\"gate_a2_rate\":" << stats_cfg.gate_a2_rate << ","
          << "\"chain5_rate\":" << stats_cfg.gate_b_chain5_rate << ","
          << "\"gate_b_goal_rate\":" << stats_cfg.gate_b_nobounce_goal_rate << ","
          << "\"rolling_avg_nobounce_goal_placement\":" << stats_cfg.gate_b_placement << ","
          << "\"controlled_attempt_rate\":" << stats_cfg.gate_b_controlled_attempt_rate << ","
          << "\"controlled_attempts\":" << stats_cfg.gate_b_min_controlled_attempts << ","
          << "\"chain5_given_control_rate\":" << stats_cfg.gate_b_chain5_rate << ","
          << "\"gate_b_goal_given_control_rate\":" << stats_cfg.gate_b_nobounce_goal_rate << ","
          << "\"rolling_avg_nobounce_goal_placement_given_control\":" << stats_cfg.gate_b_placement << ","
          << "\"reset_touch_rate\":" << stats_cfg.gate_c_reset_touch_rate << ","
          << "\"gate_c_nobounce_goal_rate\":" << stats_cfg.gate_c_nobounce_goal_rate << ","
          << "\"advanced_move_rate\":" << stats_cfg.gate_d_advanced_rate << "},";
        o << "\"stage_d_advanced_reached\":{";
        for (int k = GM_MULTI2; k <= GM_MUSTY_GROUND; ++k) {
            if (k != GM_MULTI2) o << ",";
            o << "\"" << GateMetricKey(k) << "\":"
              << ((m.Count(GM_EPISODES) > 0 && m.Rate(k) >= stats_cfg.gate_d_advanced_rate) ? "true" : "false");
        }
        o << "},\"start_variants\":{";
        for (int v = 0; v < START_VARIANT_COUNT; ++v) {
            if (v) o << ",";
            const auto& vc = allMetrics.gates[v];
            int64_t n = vc[GM_EPISODES];
            o << "\"" << StartVariantName(v) << "\":{\"episodes\":" << n;
            for (int k = 1; k < GM_COUNT; ++k) {
                if (!IsBaseGateMetric(k)) continue;
                o << ",\"" << GateMetricKey(k) << "\":" << (n > 0 ? (double)vc[k] / n : 0.0);
            }
            o << "," << ConditionalGateJson(stats_cfg, vc);
            int64_t nb = vc[GM_NOBOUNCE];
            o << ",\"rolling_avg_nobounce_goal_placement\":"
              << (nb > 0 ? vc[GM_NOBOUNCE_PLACEMENT] / (1000.0 * nb) : 0.0)
              << ",\"counted_for_gates\":" << (stats_cfg.gate_excluded_starts[v] ? "false" : "true") << "}";
        }
        o << "},\"wall_starts\":{";
        for (int w = 0; w < WALL_START_COUNT; ++w) {
            if (w) o << ",";
            const auto& wc = allMetrics.gates[START_VARIANT_BUCKETS + w];
            int64_t n = wc[GM_EPISODES];
            o << "\"" << WallStartName(w) << "\":{\"episodes\":" << n;
            for (int k = 1; k < GM_COUNT; ++k) {
                if (!IsBaseGateMetric(k)) continue;
                o << ",\"" << GateMetricKey(k) << "\":" << (n > 0 ? (double)wc[k] / n : 0.0);
            }
            o << "," << ConditionalGateJson(stats_cfg, wc)
              << ",\"rolling_avg_nobounce_goal_placement\":"
              << (wc[GM_NOBOUNCE] > 0 ? wc[GM_NOBOUNCE_PLACEMENT] / (1000.0 * wc[GM_NOBOUNCE]) : 0.0)
              << ",\"counted_for_gates\":true}";
        }
        o << "},";
        {
            int64_t dodge = dodge_air_touches.load(std::memory_order_relaxed);
            int64_t normal = normal_air_touches.load(std::memory_order_relaxed);
            int64_t resetDodge = reset_dodge_air_touches.load(std::memory_order_relaxed);
            int64_t first = first_air_touches.load(std::memory_order_relaxed);
            int64_t firstDodge = first_air_dodge_touches.load(std::memory_order_relaxed);
            o << "\"dodge_air_touches\":" << dodge
              << ",\"reset_dodge_air_touches\":" << resetDodge
              << ",\"dodge_air_touch_share\":" << GateRatio(dodge, dodge + normal + resetDodge)
              << ",\"first_air_dodge_share\":" << GateRatio(firstDodge, first)
              << ",\"wasted_flips\":" << wasted_flips.load(std::memory_order_relaxed) << ",";
        }

        return o.str();
    }

    void WriteStats(const std::filesystem::path& dataDir, int64_t ts, double sps, const std::string& latestCkpt) {
        if (data_dir.empty()) data_dir = dataDir;
        CheckConsistentRates(ts);
        std::filesystem::create_directories(dataDir);
        std::lock_guard<std::mutex> lock(acc_mutex);

        int stage = curriculum_stage.load(std::memory_order_relaxed);
        int64_t eps = std::max<int64_t>(1, total_episodes.load(std::memory_order_relaxed));
        double mSteps = std::max(0.001, (double)ts / 1e6);

        double airTouchesPerEp = (double)total_air_touches.load(std::memory_order_relaxed) / (double)eps;
        double avgChain = (double)total_chain_sum.load(std::memory_order_relaxed) / (double)eps;
        int64_t maxChain = max_air_dribble_chain.load(std::memory_order_relaxed);
        double resetsPerEp = (double)total_flip_resets.load(std::memory_order_relaxed) / (double)eps;
        double resetFollowPerEp = (double)total_flip_reset_followups.load(std::memory_order_relaxed) / (double)eps;
        double avgEpLen = ((double)ep_len_ms_sum.load(std::memory_order_relaxed) / 1000.0) / (double)eps;
        int64_t gChain = goals_off_chains.load(std::memory_order_relaxed);
        int64_t gTotal = total_goals.load(std::memory_order_relaxed);
        int64_t gMech = mechanic_goals.load(std::memory_order_relaxed);

        int64_t sSamp = shot_samples.load(std::memory_order_relaxed);
        int64_t gSamp = goal_samples.load(std::memory_order_relaxed);
        double avgShotPlace = (sSamp > 0) ? (((double)shot_placement_milli.load(std::memory_order_relaxed) / 1000.0) / (double)sSamp) : 0.0;
        double avgShotSpeed = (sSamp > 0) ? (((double)shot_speed_milli.load(std::memory_order_relaxed) / 1000.0) / (double)sSamp) : 0.0;
        double avgGoalPlace = (gSamp > 0) ? (((double)goal_placement_milli.load(std::memory_order_relaxed) / 1000.0) / (double)gSamp) : 0.0;
        double avgGoalSpeed = (gSamp > 0) ? (((double)goal_speed_milli.load(std::memory_order_relaxed) / 1000.0) / (double)gSamp) : 0.0;

        auto now = std::chrono::system_clock::now();
        std::time_t nowT = std::chrono::system_clock::to_time_t(now);
        char timeBuf[64];
        std::strftime(timeBuf, sizeof(timeBuf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&nowT));

        RollingMetrics roll;
        int rollChecks = 0;
        int64_t rollStageSteps = 0;
        std::string gateJson;
        {
            std::lock_guard<std::mutex> rl(roll_mutex);
            roll = RollingLocked(ts, active_rolling_window);
            rollChecks = bc_consecutive_checks;
            rollStageSteps = ts - stage_enter_ts;
            gateJson = GateJson(roll, rollChecks);
            SaveCurriculumLocked();
        }
        std::ostringstream js;
        js << std::fixed << std::setprecision(4);
        js << "{"
           << "\"timestamp\":\"" << timeBuf << "\","
           << "\"timesteps\":" << ts << ","
           << "\"steps_per_sec\":" << std::setprecision(1) << sps << ","
           << "\"curriculum_stage\":\"" << StageName(stage) << "\","
           << "\"curriculum_stage_idx\":" << stage << ","
           << "\"episodes\":" << total_episodes.load(std::memory_order_relaxed) << ","
           << "\"avg_episode_length_s\":" << std::setprecision(3) << avgEpLen << ","
           << "\"air_touches_per_ep\":" << airTouchesPerEp << ","
           << "\"avg_air_dribble_chain\":" << avgChain << ","
           << "\"max_air_dribble_chain\":" << maxChain << ","
           << "\"flip_resets_per_ep\":" << std::setprecision(4) << resetsPerEp << ","
           << "\"flip_reset_followups_per_ep\":" << resetFollowPerEp << ","
           << "\"total_goals\":" << gTotal << ","
           << "\"goals_off_chains\":" << gChain << ","
           << "\"goals_off_chains_per_m\":" << std::setprecision(2) << ((double)gChain / mSteps) << ","
           << "\"mechanic_goals_per_m\":" << ((double)gMech / mSteps) << ","
           << "\"shots_on_target_per_m\":" << ((double)shots_on_target.load(std::memory_order_relaxed) / mSteps) << ","
           << "\"shots_near_miss_per_m\":" << ((double)shots_near_miss.load(std::memory_order_relaxed) / mSteps) << ","
           << "\"avg_shot_placement\":" << std::setprecision(3) << avgShotPlace << ","
           << "\"avg_shot_speed_uu\":" << std::setprecision(1) << avgShotSpeed << ","
           << "\"avg_goal_placement\":" << std::setprecision(3) << avgGoalPlace << ","
           << "\"avg_goal_speed_uu\":" << std::setprecision(1) << avgGoalSpeed << ","
           << "\"multi_resets_2_per_m\":" << std::setprecision(2) << ((double)multi_resets_2.load(std::memory_order_relaxed) / mSteps) << ","
           << "\"multi_resets_3_per_m\":" << ((double)multi_resets_3.load(std::memory_order_relaxed) / mSteps) << ","
           << "\"multi_resets_4_per_m\":" << ((double)multi_resets_4.load(std::memory_order_relaxed) / mSteps) << ","
           << "\"best_reset_chain\":" << best_reset_chain.load(std::memory_order_relaxed) << ","
           << "\"arsenal_mustys_per_m\":" << ((double)arsenal_mustys.load(std::memory_order_relaxed) / mSteps) << ","
           << "\"tko_resets_per_m\":" << ((double)tko_resets.load(std::memory_order_relaxed) / mSteps) << ","
           << "\"best_tko_chain\":" << best_tko_chain.load(std::memory_order_relaxed) << ","
           << "\"pogo_chains_per_m\":" << ((double)pogo_chains.load(std::memory_order_relaxed) / mSteps) << ","
           << "\"best_pogo_chain\":" << best_pogo_chain.load(std::memory_order_relaxed) << ","
           << "\"musty_air_per_m\":" << ((double)musty_air.load(std::memory_order_relaxed) / mSteps) << ","
           << "\"musty_ground_per_m\":" << ((double)musty_ground.load(std::memory_order_relaxed) / mSteps) << ","
           << "\"no_bounce_dribble_goal_rate\":" << std::setprecision(4) << roll.noBounceRate << ","
           << "\"rolling_air_touches_per_ep\":" << std::setprecision(4) << roll.airTouches << ","
           << "\"rolling_avg_air_dribble_chain\":" << roll.chain << ","
           << "\"rolling_episodes\":" << roll.episodes << ","
           << "\"rolling_span_steps\":" << roll.span << ","
           << "\"stage_b_consecutive_checks\":" << rollChecks << ","
           << "\"stage_steps\":" << rollStageSteps << ","
           << gateJson
           << "\"latest_checkpoint\":\"" << latestCkpt << "\","
           << "\"reward_terms\":{"
               << "\"air_touch\":" << std::setprecision(3) << (((double)rew_air_touch_milli.load(std::memory_order_relaxed) / 1000.0) / (double)eps) << ","
               << "\"air_proximity\":" << (((double)rew_air_proximity_milli.load(std::memory_order_relaxed) / 1000.0) / (double)eps) << ","
               << "\"air_dribble_chain\":" << (((double)rew_air_dribble_chain_milli.load(std::memory_order_relaxed) / 1000.0) / (double)eps) << ","
               << "\"ball_to_net_air\":" << (((double)rew_ball_to_net_air_milli.load(std::memory_order_relaxed) / 1000.0) / (double)eps) << ","
               << "\"shot_quality\":" << (((double)rew_shot_quality_milli.load(std::memory_order_relaxed) / 1000.0) / (double)eps) << ","
               << "\"goal\":" << (((double)rew_goal_milli.load(std::memory_order_relaxed) / 1000.0) / (double)eps) << ","
               << "\"flip_reset\":" << (((double)rew_flip_reset_milli.load(std::memory_order_relaxed) / 1000.0) / (double)eps) << ","
               << "\"musty\":" << (((double)rew_musty_milli.load(std::memory_order_relaxed) / 1000.0) / (double)eps) << ","
               << "\"no_bounce_dribble_goal\":" << (((double)rew_no_bounce_milli.load(std::memory_order_relaxed) / 1000.0) / (double)eps) << ","
               << "\"penalties\":" << (((double)rew_penalties_milli.load(std::memory_order_relaxed) / 1000.0) / (double)eps)
           << "}"
           << "}";

        std::string line = js.str();
        {
            std::ofstream f(dataDir / "freestyle_stats.jsonl", std::ios::app);
            if (f.is_open()) f << line << "\n";
        }
        {
            auto tmp = dataDir / "training_stats.json.tmp";
            auto dst = dataDir / "training_stats.json";
            std::ofstream f(tmp, std::ios::trunc);
            if (f.is_open()) {
                f << line << "\n";
                f.close();
                std::error_code ec;
                std::filesystem::rename(tmp, dst, ec);
            }        }
    }
};

// ---- Main Per-Arena Wall Freestyle Reward System ----
class WallFreestyleRewardSystem : public RLGC::Reward {
public:
    WallFreestyleConfig cfg;
    WallFreestyleStats* stats;

    const int* startVariantPtr = nullptr;
    int episodeVariant = START_VARIANT_COUNT;
    const int* startWallPtr = nullptr;
    int episodeWall = -1;
    std::array<bool, GM_COUNT> epGate{};
    int closeChain = 0;
    int bestCloseChain = 0;
    int paidCloseChain = 0;
    int controlledAirTouches = 0;
    int gateResetStep = -1;
    bool lastTouchControlledAir = false;
    bool gateGoalRecorded = false;
    bool gateBounceSeen = false;
    int64_t gateGoalPlacement = 0;

    // Per-episode state
    int stepCount = 0;
    float elapsed = 0.0f;
    bool ballWasAirborne = false;
    bool ballTouchedGroundSinceAir = false;
    bool groundPenaltyPaid = false;

    // Previous state
    bool prevHasFlip = true;
    int noFlipSteps = 0;
    bool prevOnWall = false;
    bool prevIsFlipping = false;
    Vec prevBallVel{0, 0, 0};
    Vec prevBallPos{0, 0, 0};
    bool cleanDribbleGoal = false;
    bool noBounceBonusPaid = false;
    float ep_r_no_bounce = 0.0f;
    bool prevTouchWasWeak = false;
    Vec prevCarFwd{0, 1, 0};
    Vec prevCarUp{0, 0, 1};
    float prevBoost = 100.0f;

    // Touch & chain tracking
    int lastTouchStep = -999;
    int epAirTouches = 0;
    int curChainLen = 0;
    int bestChainEp = 0;
    float epTouchRewardSum = 0.0f;

    // Dodges made with the original flip earn no touch credit. Reset flips are allowed in every stage.
    bool availableResetDodge = false;
    bool currentDodgeFromReset = false;
    bool prevHasFlipped = false;
    float dodgeStartElapsed = -100.0f;
    bool pendingFlipPenalty = false;
    float pendingFlipElapsed = 0.0f;
    bool firstAirTouchSeen = false;
    int finishFlipStep = -1;
    int finishCloseChain = 0;
    int finishCurChain = 0;
    int prevCloseChainForFinish = 0;
    int prevCurChainForFinish = 0;
    float epMomentumReward = 0.0f;
    float ep_r_momentum = 0.0f;

    // Flip reset, multi-reset, TKO, pogo, musty tracking
    bool hasResetFlip = false;
    int resetGainStep = -999;
    int paidResetsEp = 0;
    int resetChainLen = 0;         // Validated multi-reset chain (incremented on reset -> controlled touch)
    bool waitingResetFollowup = false;
    int lastResetFollowupStep = -999;
    int tkoChainLen = 0;
    int pogoChainLen = 0;
    bool lastResetWasUnderBall = false;

    int flipStartStep = -999;
    bool flipWasMustyPose = false; // Inverted / nose-down before flip
    bool flipWasFromGround = false;
    bool flipWasFromReset = false;
    bool mustyPaidThisChain = false;

    // Shot tracking
    bool shotRewardPaidEp = false;
    bool lastTouchWasResetFollowup = false;
    bool lastTouchWasMusty = false;
    int lastMechanicStep = -999;
    ShotPrediction lastBallisticShot{};
    float ep_r_air_touch = 0.0f, ep_r_air_prox = 0.0f, ep_r_chain = 0.0f, ep_r_ball_net = 0.0f;
    float ep_r_shot = 0.0f, ep_r_goal = 0.0f, ep_r_reset = 0.0f, ep_r_musty = 0.0f, ep_r_pen = 0.0f;

    WallFreestyleRewardSystem(const WallFreestyleConfig& c, WallFreestyleStats* st)
        : cfg(c), stats(st) {}

    void FlushEpisodeStats() {
        if (!stats || stepCount == 0) return;
        stats->total_episodes.fetch_add(1, std::memory_order_relaxed);
        stats->total_air_touches.fetch_add(epAirTouches, std::memory_order_relaxed);
        {
            int v = (episodeVariant >= 0 && episodeVariant < START_VARIANT_COUNT) ? episodeVariant : START_VARIANT_COUNT;
            auto& counts = stats->gate_counts[v];
            epGate[GM_A1] = controlledAirTouches >= 1;
            epGate[GM_A2] = bestCloseChain >= cfg.gate_a2_touches;
            epGate[GM_CHAIN5] = bestCloseChain >= cfg.gate_b_chain_touches;
            bool controlled = epGate[GM_A2];
            epGate[GM_CTRL_CHAIN5] = controlled && epGate[GM_CHAIN5];
            epGate[GM_CTRL_NOBOUNCE] = controlled && epGate[GM_NOBOUNCE];
            epGate[GM_CTRL_NOBOUNCE_PLACED] = controlled && epGate[GM_NOBOUNCE_PLACED];
            epGate[GM_CTRL_NOBOUNCE_OR_PLACED] = controlled && epGate[GM_NOBOUNCE_OR_PLACED];
            for (int k = 1; k < GM_COUNT; ++k) {
                if (k == GM_GOAL_PLACEMENT || k == GM_NOBOUNCE_PLACEMENT ||
                    k == GM_CTRL_NOBOUNCE_PLACEMENT || k == GM_GOALS) continue;
                if (epGate[k]) counts[k].fetch_add(1, std::memory_order_relaxed);
            }
            if (gateGoalRecorded) {
                counts[GM_GOALS].fetch_add(1, std::memory_order_relaxed);
                counts[GM_GOAL_PLACEMENT].fetch_add(gateGoalPlacement, std::memory_order_relaxed);
                if (epGate[GM_NOBOUNCE])
                    counts[GM_NOBOUNCE_PLACEMENT].fetch_add(gateGoalPlacement, std::memory_order_relaxed);
                if (epGate[GM_CTRL_NOBOUNCE])
                    counts[GM_CTRL_NOBOUNCE_PLACEMENT].fetch_add(gateGoalPlacement, std::memory_order_relaxed);
            }
            counts[GM_EPISODES].fetch_add(1, std::memory_order_relaxed);
            if (episodeVariant >= 0 && episodeVariant < 4 && episodeWall >= 0 && episodeWall < WALL_START_COUNT) {
                auto& wc = stats->gate_counts[START_VARIANT_BUCKETS + episodeWall];
                for (int k = 1; k < GM_COUNT; ++k) {
                    if (k == GM_GOAL_PLACEMENT || k == GM_NOBOUNCE_PLACEMENT ||
                        k == GM_CTRL_NOBOUNCE_PLACEMENT || k == GM_GOALS) continue;
                    if (epGate[k]) wc[k].fetch_add(1, std::memory_order_relaxed);
                }
                if (gateGoalRecorded) {
                    wc[GM_GOALS].fetch_add(1, std::memory_order_relaxed);
                    wc[GM_GOAL_PLACEMENT].fetch_add(gateGoalPlacement, std::memory_order_relaxed);
                    if (epGate[GM_NOBOUNCE])
                        wc[GM_NOBOUNCE_PLACEMENT].fetch_add(gateGoalPlacement, std::memory_order_relaxed);
                    if (epGate[GM_CTRL_NOBOUNCE])
                        wc[GM_CTRL_NOBOUNCE_PLACEMENT].fetch_add(gateGoalPlacement, std::memory_order_relaxed);
                }
                wc[GM_EPISODES].fetch_add(1, std::memory_order_relaxed);
            }
        }
        stats->total_chain_sum.fetch_add(bestChainEp, std::memory_order_relaxed);
        if (cleanDribbleGoal) stats->no_bounce_dribble_goals.fetch_add(1, std::memory_order_relaxed);
        stats->rew_no_bounce_milli.fetch_add((int64_t)(ep_r_no_bounce * 1000.0f), std::memory_order_relaxed);
        WallFreestyleStats::UpdateMax(stats->max_air_dribble_chain, bestChainEp);
        stats->ep_len_ms_sum.fetch_add((int64_t)(elapsed * 1000.0f), std::memory_order_relaxed);
        stats->rew_air_touch_milli.fetch_add((int64_t)(ep_r_air_touch * 1000.0f), std::memory_order_relaxed);
        stats->rew_air_proximity_milli.fetch_add((int64_t)(ep_r_air_prox * 1000.0f), std::memory_order_relaxed);
        stats->rew_air_dribble_chain_milli.fetch_add((int64_t)(ep_r_chain * 1000.0f), std::memory_order_relaxed);
        stats->rew_ball_to_net_air_milli.fetch_add((int64_t)(ep_r_ball_net * 1000.0f), std::memory_order_relaxed);
        stats->rew_shot_quality_milli.fetch_add((int64_t)(ep_r_shot * 1000.0f), std::memory_order_relaxed);
        stats->rew_goal_milli.fetch_add((int64_t)(ep_r_goal * 1000.0f), std::memory_order_relaxed);
        stats->rew_flip_reset_milli.fetch_add((int64_t)(ep_r_reset * 1000.0f), std::memory_order_relaxed);
        stats->rew_musty_milli.fetch_add((int64_t)(ep_r_musty * 1000.0f), std::memory_order_relaxed);
        stats->rew_penalties_milli.fetch_add((int64_t)(ep_r_pen * 1000.0f), std::memory_order_relaxed);
    }

    void Reset(const RLGC::GameState& initialState) override {
        FlushEpisodeStats();
        episodeVariant = startVariantPtr ? *startVariantPtr : START_VARIANT_COUNT;
        episodeWall = startWallPtr ? *startWallPtr : -1;
        epGate.fill(false);
        closeChain = bestCloseChain = paidCloseChain = controlledAirTouches = 0;
        gateResetStep = -1;
        lastTouchControlledAir = false;
        gateGoalRecorded = false;
        gateBounceSeen = false;
        gateGoalPlacement = 0;

        stepCount = 0;
        elapsed = 0.0f;
        ballWasAirborne = (initialState.ball.pos.z >= 240.0f);
        ballTouchedGroundSinceAir = false;
        groundPenaltyPaid = false;

        lastTouchStep = -999;
        epAirTouches = 0;
        curChainLen = 0;
        bestChainEp = 0;
        epTouchRewardSum = 0.0f;

        availableResetDodge = false;
        currentDodgeFromReset = false;
        prevHasFlipped = initialState.players.empty() ? false : initialState.players[0].hasFlipped;
        dodgeStartElapsed = -100.0f;
        pendingFlipPenalty = false;
        pendingFlipElapsed = 0.0f;
        firstAirTouchSeen = false;
        finishFlipStep = -1;
        finishCloseChain = finishCurChain = 0;
        epMomentumReward = 0.0f;
        ep_r_momentum = 0.0f;

        hasResetFlip = false;
        resetGainStep = -999;
        paidResetsEp = 0;
        resetChainLen = 0;
        waitingResetFollowup = false;
        lastResetFollowupStep = -999;
        tkoChainLen = 0;
        pogoChainLen = 0;
        lastResetWasUnderBall = false;

        flipStartStep = -999;
        flipWasMustyPose = false;
        flipWasFromGround = false;
        flipWasFromReset = false;
        mustyPaidThisChain = false;

        shotRewardPaidEp = false;
        lastTouchWasResetFollowup = false;
        lastTouchWasMusty = false;
        lastMechanicStep = -999;
        lastBallisticShot = ShotPrediction{};
        ep_r_air_touch = ep_r_air_prox = ep_r_chain = ep_r_ball_net = 0.0f;
        ep_r_shot = ep_r_goal = ep_r_reset = ep_r_musty = ep_r_pen = 0.0f;

        prevBallVel = initialState.ball.vel;
        prevBallPos = initialState.ball.pos;
        cleanDribbleGoal = false;
        noBounceBonusPaid = false;
        ep_r_no_bounce = 0.0f;
        prevTouchWasWeak = false;
        if (!initialState.players.empty()) {
            const auto& car = initialState.players[0];
            prevHasFlip = HasFlipNow(car);
            noFlipSteps = 0;
            prevOnWall = IsOnWall(car);
            prevIsFlipping = car.isFlipping;
        prevHasFlipped = car.hasFlipped;
            prevCarFwd = car.rotMat.forward;
            prevCarUp = car.rotMat.up;
            prevBoost = car.boost;
        }
    }

    float GetReward(const RLGC::Player& car, const RLGC::GameState& state, bool isFinal) override {
        stepCount++;
        const float dt = state.deltaTime > 1e-4f ? state.deltaTime : (8.0f / 120.0f);
        elapsed += dt;

        const int stage = stats ? stats->curriculum_stage.load(std::memory_order_relaxed) : cfg.start_stage;
        const Vec& bPos = state.ball.pos;
        const Vec& bVel = state.ball.vel;
        const Vec& cPos = car.pos;
        const Vec toBall = bPos - cPos;
        const float dist = SafeNorm(toBall);
        const Vec dirToBall = (dist > 1e-3f) ? (toBall / dist) : Vec(0, 1, 0);
        const float align = car.rotMat.forward.Dot(dirToBall);

        const bool ballAir = (bPos.z >= 220.0f);
        const bool carAir = (!car.isOnGround && cPos.z >= 180.0f);
        const bool onWall = IsOnWall(car);
        const bool nowHasFlip = HasFlipNow(car);
        if (bPos.z >= 240.0f) ballWasAirborne = true;

        // Between touches, losing the ball breaks the controlled close chain.
        if (!car.ballTouchedStep && !state.goalScored && dist >= cfg.lost_ball_distance)
            closeChain = 0;
        if (gateResetStep >= 0 && (car.isOnGround || onWall))
            gateResetStep = -1;

        float rAirTouch = 0.0f;
        float rAirProx = 0.0f;
        float rChain = 0.0f;
        float rBallNet = 0.0f;
        float rShot = 0.0f;
        float rGoal = 0.0f;
        float rReset = 0.0f;
        float rMusty = 0.0f;
        float rPen = 0.0f;

        // Track consecutive airborne steps without a flip (prevents spawn/state-setter false resets)
        if (!prevHasFlip && !car.isOnGround) noFlipSteps++;
        else noFlipSteps = 0;

        // Track flip initiation (for musty, directional air flick, flip-reset followup, far-flip guard)
        auto chargeWastedFlip = [&]() {
            if (pendingFlipPenalty) {
                rPen -= cfg.wasted_flip_penalty;
                pendingFlipPenalty = false;
                if (stats) stats->wasted_flips.fetch_add(1, std::memory_order_relaxed);
            }
        };
        if (car.isOnGround || onWall) {
            availableResetDodge = false;
            hasResetFlip = false;
            waitingResetFollowup = false;
        }

        bool startedFlip = (car.isFlipping && !prevIsFlipping) ||
                           (!car.isOnGround && car.isFlipping && car.hasFlipped && !prevHasFlipped && flipStartStep < 0);
        if (startedFlip) {
            flipStartStep = stepCount;
            dodgeStartElapsed = elapsed;
            currentDodgeFromReset = hasResetFlip || availableResetDodge;
            if (currentDodgeFromReset) availableResetDodge = false;
            if (!currentDodgeFromReset && stage <= 1 && !car.isOnGround && cPos.z >= 160.0f) {
                chargeWastedFlip();
                pendingFlipPenalty = true;
                pendingFlipElapsed = elapsed;
            }
            // Tightened Musty pose: actual backflip (pitch > 0.5) while nose pitched downward (fwd.z < -0.35)
            // and car under/near ball height, with backward pitch angular velocity.
            const bool backflipInput = (car.prevAction[2] > 0.5f);
            const bool noseDown = (prevCarFwd.z < -0.35f || car.rotMat.forward.z < -0.35f);
            const bool inverted = (prevCarUp.z < -0.20f);
            flipWasMustyPose = (elapsed >= 0.35f) && backflipInput && (noseDown || inverted);
            flipWasFromGround = (cPos.z < 160.0f);
            flipWasFromReset = currentDodgeFromReset;

            // Anti-exploit: penalize random flip farming far from the ball
            if (dist > 550.0f) {
                rPen += cfg.w_far_flip_penalty;
            }
        }

        // Anti-exploit: empty wall jump (leaving wall when ball is far away or on ground)
        if (prevOnWall && !onWall && !car.isOnGround && (car.hasJumped || car.isJumping)) {
            if (dist > 700.0f || bPos.z < 200.0f) {
                rPen += cfg.w_empty_wall_jump;
            }
        }

        // Recognize a reset even if the contact occurred too soon after another touch to pay a touch reward.
        const bool regainedReset = car.ballTouchedStep && !car.isOnGround && !onWall &&
            cPos.z >= 180.0f && !prevHasFlip && nowHasFlip && !startedFlip;
        if (regainedReset) {
            availableResetDodge = true;
            // The original dodge produced a flip reset, so it was not wasted.
            pendingFlipPenalty = false;
        }
        const bool dodgeWindow = car.isFlipping ||
            (dodgeStartElapsed >= 0.0f && elapsed - dodgeStartElapsed <= cfg.dodge_touch_window + 1e-5f);
        const bool badDodge = dodgeWindow && !currentDodgeFromReset && !regainedReset &&
            !car.isOnGround && (cPos.z >= 160.0f || !flipWasFromGround);

        // ---- 1. Continuous Air Proximity & Boost Efficiency (Stage A+; tapered in B/C) ----
        if (ballAir && carAir) {
            float proxScale = (stage == 0) ? 1.0f : ((stage == 1) ? 0.65f : 0.45f);
            // Require car close to ball, nose facing ball, AND ball staying up or moving toward net
            if (dist < 650.0f && align > 0.35f && (bVel.z > -200.0f || bVel.y > 100.0f)) {
                float distFactor = 1.0f - (dist / 650.0f);
                float alignFactor = (align - 0.35f) / 0.65f;
                rAirProx += cfg.w_air_proximity * proxScale * distFactor * alignFactor;
            }
        }

        if (badDodge) rAirProx = 0.0f;

        // Boost waste penalty when burning boost far from ball or facing away
        float boostUsed = std::max(0.0f, prevBoost - car.boost);
        if (boostUsed > 0.5f && (dist > 800.0f || align < 0.0f)) {
            rPen += cfg.w_boost_waste * (boostUsed / 10.0f);
        }

        // ---- 2. Ball Touch Events ----
        const bool validTouch = car.ballTouchedStep && ((stepCount - lastTouchStep) >= 2);
        if (validTouch) {
            const float timeSincePrevTouch = (float)(stepCount - lastTouchStep) * dt;
            const float dvz = bVel.z - prevBallVel.z;
            const float dvy = bVel.y - prevBallVel.y;
            const float bSpeed = SafeNorm(bVel);
            const bool pastGrace = (elapsed >= 0.35f);

            // Tightened Flip Reset:
            // - Past 0.35s state-setter grace window
            // - Fully airborne away from floor/wall (car z >= 320, ball z >= 350)
            // - Flip was genuinely spent for >= 2 consecutive airborne steps
            // - Underside (4 wheels, -car.rotMat.up) facing ball (>= 0.45 dot)
            // - RocketSim restored flip on this contact (!prevHasFlip -> nowHasFlip)
            const float undersideAlign = (-car.rotMat.up).Dot(dirToBall);
            const bool isFlipReset = pastGrace && carAir && ballAir
                && !onWall && !car.isOnGround
                && (cPos.z >= 320.0f) && (bPos.z >= 350.0f)
                && (noFlipSteps >= 2) && !prevHasFlip && nowHasFlip
                && (undersideAlign >= 0.45f);
            const bool isUnderBall = (cPos.z < bPos.z - 35.0f) && (std::hypot(cPos.x - bPos.x, cPos.y - bPos.y) < 270.0f);

            // Detect flip-use followup touch (using a regained flip from a reset to hit the ball)
            const bool usedResetFlip = pastGrace && hasResetFlip && flipWasFromReset
                && ((stepCount - flipStartStep) * dt <= 0.55f)
                && ((stepCount - resetGainStep) * dt <= 2.5f);

            // Tightened Musty Flick:
            // - Past 0.35s grace window
            // - Actual backflip/flip-cancel from nose-down/inverted pose with active pitch rotation
            // - Car airborne for air musty (or ground-initiated), nose/underside scooping ball up & forward
            // - Strong upward AND forward velocity change (dvz >= 320, dvy >= 300, bVel.y >= 650, speed >= 1000)
            const float pitchAngVel = std::fabs(car.angVel.Dot(car.rotMat.right));
            const bool noseOrBellyContact = (car.rotMat.forward.Dot(dirToBall) > 0.25f) || (undersideAlign > 0.25f);
            const bool mustyAirValid = flipWasFromGround || (carAir && cPos.z >= 250.0f && bPos.z >= 280.0f);
            const bool isMustyTouch = pastGrace && flipWasMustyPose && mustyAirValid
                && ((stepCount - flipStartStep) * dt <= 0.45f)
                && (pitchAngVel >= 2.0f) && noseOrBellyContact
                && (dvz >= 320.0f) && (dvy >= 300.0f)
                && (bVel.y >= 650.0f) && (bSpeed >= 1000.0f);

            finishFlipStep = -1;
            // ---- Stage A: Controlled Air Touch ----
            if (ballAir && carAir) {
                const bool firstAirTouch = !firstAirTouchSeen;
                firstAirTouchSeen = true;
                if (stats) {
                    if (dodgeWindow && currentDodgeFromReset)
                        stats->reset_dodge_air_touches.fetch_add(1, std::memory_order_relaxed);
                    else if (badDodge)
                        stats->dodge_air_touches.fetch_add(1, std::memory_order_relaxed);
                    else
                        stats->normal_air_touches.fetch_add(1, std::memory_order_relaxed);
                    if (firstAirTouch) {
                        stats->first_air_touches.fetch_add(1, std::memory_order_relaxed);
                        if (badDodge) stats->first_air_dodge_touches.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                prevCloseChainForFinish = closeChain;
                prevCurChainForFinish = curChainLen;
                epAirTouches++;
                // Controlled touch: doesn't slam ball downward; either lifts it or advances toward net
                bool controlled = !badDodge && (bVel.z > -150.0f || bVel.y > 120.0f) && (bSpeed < 2600.0f);
                if (controlled) {
                    pendingFlipPenalty = false;
                    if (firstAirTouch && dist <= cfg.close_distance &&
                        SafeNorm(bVel - prevBallVel) <= 900.0f && cPos.z <= bPos.z) {
                        rAirTouch += cfg.w_soft_first_touch;
                    }
                }
                if (controlled && epTouchRewardSum < cfg.max_touch_reward_per_ep) {
                    float gain = cfg.w_air_touch * (bVel.z > 0.0f ? 1.0f : 0.7f);
                    gain = std::min(gain, cfg.max_touch_reward_per_ep - epTouchRewardSum);
                    rAirTouch += gain;
                    epTouchRewardSum += gain;
                }

                if (controlled) {
                    controlledAirTouches++;
                    if (closeChain > 0 && timeSincePrevTouch <= cfg.chain_max_touch_interval &&
                        dist <= cfg.close_distance) {
                        closeChain++;
                    } else {
                        closeChain = 1;
                    }
                    bestCloseChain = std::max(bestCloseChain, closeChain);
                } else {
                    closeChain = 0;
                }

                // Update air dribble chain
                if (badDodge) {
                    // Preserve the preceding chain only for an actual finishing goal.
                    finishFlipStep = stepCount;
                    finishCloseChain = prevCloseChainForFinish;
                    finishCurChain = prevCurChainForFinish;
                    curChainLen = 0;
                    closeChain = 0;
                    mustyPaidThisChain = false;
                } else if (curChainLen > 0 && timeSincePrevTouch <= 1.15f && dist <= 380.0f) {
                    curChainLen++;
                } else {
                    curChainLen = 1;
                    mustyPaidThisChain = false;
                }
                if (curChainLen > bestChainEp) {
                    bestChainEp = curChainLen;
                    if (stats && pastGrace) stats->MaybeRecordChainRecord(bestChainEp);
                }

                // ---- Stage B+: Air Dribble Chain & Ball-to-Net Progress ----
                // Stage B+: increasing rewards for longer close chains, especially 5+.
                // Each chain length pays only once per episode, up to long_chain_cap.
                if (stage >= 1 && closeChain >= 2 && closeChain > paidCloseChain && closeChain <= cfg.long_chain_cap) {
                    rChain += LongCloseChainReward(cfg, closeChain);
                    paidCloseChain = closeChain;
                }
                if (stage >= 1 && curChainLen >= 2 && controlled && closeChain >= 2 &&
                    epTouchRewardSum < cfg.max_touch_reward_per_ep) {

                    // Ball heading toward opponent net (+Y)
                    Vec toNet(0.0f - bPos.x, 5120.0f - bPos.y, 400.0f - bPos.z);
                    float tn = SafeNorm(toNet);
                    if (tn > 1e-3f && bSpeed > 150.0f) {
                        float netAlign = (bVel / bSpeed).Dot(toNet / tn);
                        if (netAlign > 0.45f) {
                            rBallNet += cfg.w_ball_to_net_air * netAlign;
                        }
                    }
                }
            } else {
                // Ground touch resets air chain
                curChainLen = 0;
                closeChain = 0;
                mustyPaidThisChain = false;
            }

            lastTouchControlledAir = !badDodge && ballAir && carAir &&
                ((bVel.z > -150.0f || bVel.y > 120.0f) && bSpeed < 2600.0f);

            // Curriculum: a validated flip reset followed by a controlled air touch.
            if (gateResetStep >= 0 && !isFlipReset) {
                if (lastTouchControlledAir && (stepCount - gateResetStep) * dt <= 2.5f)
                    epGate[GM_RESET_TOUCH] = true;
                gateResetStep = -1;
            }
            if (isFlipReset) {
                availableResetDodge = true;
                pendingFlipPenalty = false;
                gateResetStep = stepCount;
                epGate[GM_RESET_ATTEMPT] = true;
            }

            // ---- Flip Reset Detection & Multi-Reset / TKO / Pogo Tracking ----
            if (isFlipReset) {
                if (stats) {
                    stats->total_flip_resets.fetch_add(1, std::memory_order_relaxed);
                    stats->RecordMilestone("first_flip_reset", "{\"ball_z\":" + std::to_string((int)bPos.z) + "}");
                }

                // Check TKO-style rapid reset: previous reset-followup was <= 1.2s ago!
                if (lastResetFollowupStep >= 0 && ((stepCount - lastResetFollowupStep) * dt <= 1.2f)) {
                    tkoChainLen++;
                    if (stats) {
                        stats->tko_resets.fetch_add(1, std::memory_order_relaxed);
                        epGate[GM_TKO] = true;
                        WallFreestyleStats::UpdateMax(stats->best_tko_chain, tkoChainLen);
                        stats->RecordMilestone("first_tko_reset", "{\"tko_chain\":" + std::to_string(tkoChainLen) + "}");
                    }
                    if (stage >= 3 && cfg.w_tko_reset_hook > 0.0f) {
                        rReset += cfg.w_tko_reset_hook * (float)std::min(tkoChainLen, 4);
                    }
                } else {
                    tkoChainLen = 0;
                }

                // Check Pogo chain: repeated reset -> flip-touch -> reset while staying under the ball
                if (isUnderBall && lastResetWasUnderBall && lastResetFollowupStep >= 0
                    && ((stepCount - lastResetFollowupStep) * dt <= 1.6f)) {
                    pogoChainLen++;
                    if (stats) {
                        stats->pogo_chains.fetch_add(1, std::memory_order_relaxed);
                        epGate[GM_POGO] = true;
                        WallFreestyleStats::UpdateMax(stats->best_pogo_chain, pogoChainLen);
                        stats->RecordMilestone("first_pogo_chain", "{\"pogo_chain\":" + std::to_string(pogoChainLen) + "}");
                    }
                    if (stage >= 3 && cfg.w_pogo_hook > 0.0f) {
                        rReset += cfg.w_pogo_hook * (float)std::min(pogoChainLen, 4);
                    }
                } else if (!isUnderBall) {
                    pogoChainLen = 0;
                }

                hasResetFlip = true;
                waitingResetFollowup = true;
                resetGainStep = stepCount;
                lastResetWasUnderBall = isUnderBall;

                if (stage >= 2 && paidResetsEp < cfg.max_paid_resets_per_ep) {
                    rReset += cfg.w_flip_reset_gain;
                }
            }

            // ---- Flip-Reset Follow-Up Touch (Main Gated Payout + Multi-Reset Chain) ----
            if (usedResetFlip && waitingResetFollowup) {
                waitingResetFollowup = false;
                hasResetFlip = false;
                lastResetFollowupStep = stepCount;
                lastTouchWasResetFollowup = true;
                lastMechanicStep = stepCount;
                resetChainLen++;

                if (stats) {
                    stats->total_flip_reset_followups.fetch_add(1, std::memory_order_relaxed);
                    stats->RecordMilestone("first_flip_reset_touch", "{\"reset_chain\":1}");
                    WallFreestyleStats::UpdateMax(stats->best_reset_chain, resetChainLen);
                    if (resetChainLen == 2) {
                        stats->multi_resets_2.fetch_add(1, std::memory_order_relaxed);
                        epGate[GM_MULTI2] = true;
                        stats->RecordMilestone("first_double_reset_chain", "{\"resets\":2}");
                    } else if (resetChainLen == 3) {
                        stats->multi_resets_3.fetch_add(1, std::memory_order_relaxed);
                        epGate[GM_MULTI3] = true;
                        stats->RecordMilestone("first_triple_reset_chain", "{\"resets\":3}");
                    } else if (resetChainLen >= 4) {
                        stats->multi_resets_4.fetch_add(1, std::memory_order_relaxed);
                        epGate[GM_MULTI4] = true;
                        stats->RecordMilestone("first_quad_reset_chain", "{\"resets\":" + std::to_string(resetChainLen) + "}");
                    }
                }

                if (stage >= 2 && paidResetsEp < cfg.max_paid_resets_per_ep) {
                    paidResetsEp++;
                    rReset += cfg.w_flip_reset_followup;
                    // Multi-reset growing reward hook (Stage D or if hook weight > 0)
                    if (resetChainLen >= 2 && (stage >= 3 || cfg.w_multi_reset_hook > 0.0f)) {
                        float mult = (float)std::min(resetChainLen, 4);
                        rReset += cfg.w_multi_reset_hook * mult;
                    }
                } else if (stage < 2 && paidResetsEp < cfg.max_paid_resets_per_ep) {
                    paidResetsEp++;
                    rReset += 3.0f;
                }
            }

            // ---- Musty Flick (Air Dribble, Ground, and Arsenal-style Reset -> Musty) ----
            if (!badDodge && isMustyTouch && !mustyPaidThisChain) {
                mustyPaidThisChain = true;
                lastTouchWasMusty = true;
                lastMechanicStep = stepCount;

                if (stats) {
                    epGate[flipWasFromGround ? GM_MUSTY_GROUND : GM_MUSTY_AIR] = true;
                    if (flipWasFromGround) stats->musty_ground.fetch_add(1, std::memory_order_relaxed);
                    else stats->musty_air.fetch_add(1, std::memory_order_relaxed);
                    stats->RecordMilestone("first_musty", flipWasFromGround ? "{\"origin\":\"ground\"}" : "{\"origin\":\"air\"}");
                }

                if (stage >= 2) {
                    rMusty += cfg.w_musty_flick;
                }

                // Arsenal-style musty: flip reset followed by a musty flick
                if (flipWasFromReset && ((stepCount - resetGainStep) * dt <= 2.2f)) {
                    if (stats) {
                        stats->arsenal_mustys.fetch_add(1, std::memory_order_relaxed);
                        epGate[GM_ARSENAL] = true;
                        stats->RecordMilestone("first_arsenal_musty", "{\"ball_speed\":" + std::to_string((int)bSpeed) + "}");
                    }
                    if (stage >= 3 && cfg.w_arsenal_musty_hook > 0.0f) {
                        rMusty += cfg.w_arsenal_musty_hook;
                    }
                }
            }

            // ---- Directional Air Flick (Stage C+: flip shot off air dribble toward net) ----
            if (stage >= 2 && carAir && curChainLen >= 2 && !isMustyTouch && !badDodge
                && ((stepCount - flipStartStep) * dt <= 0.45f) && bVel.y > 850.0f) {
                ShotPrediction sp = PredictGoalLineCrossing(bPos, bVel);
                if (sp.onTarget) {
                    rMusty += cfg.w_directional_air_flick * (0.5f + 0.5f * sp.placementScore);
                    lastMechanicStep = stepCount;
                }
            }

            // ---- Ballistic Shot Quality Prediction (On-Target & Near-Miss, Gated by Control) ----
            ShotPrediction pred = PredictGoalLineCrossing(bPos, bVel);
            if (pred.headingToNet && !pred.isWeakRoller) {
                lastBallisticShot = pred;
                // Gated: require controlled aerial chain (>= 2) OR flip-reset followup OR musty!
                bool hasControl = (curChainLen >= 2) || usedResetFlip || isMustyTouch;
                if (hasControl && !shotRewardPaidEp && stage >= 1) {
                    if (pred.onTarget) {
                        shotRewardPaidEp = true;
                        float quality = 0.35f + 0.45f * pred.placementScore + 0.20f * pred.speedScore;
                        rShot += cfg.w_shot_on_target * quality;
                        if (stats) {
                            stats->shots_on_target.fetch_add(1, std::memory_order_relaxed);
                            stats->shot_placement_milli.fetch_add((int64_t)(pred.placementScore * 1000.0f), std::memory_order_relaxed);
                            stats->shot_speed_milli.fetch_add((int64_t)(pred.speed * 1000.0f), std::memory_order_relaxed);
                            stats->shot_samples.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else if (pred.nearMiss) {
                        shotRewardPaidEp = true;
                        rShot += cfg.w_shot_near_miss * (0.4f + 0.6f * pred.placementScore);
                        if (stats) {
                            stats->shots_near_miss.fetch_add(1, std::memory_order_relaxed);
                            stats->shot_placement_milli.fetch_add((int64_t)(pred.placementScore * 1000.0f), std::memory_order_relaxed);
                            stats->shot_speed_milli.fetch_add((int64_t)(pred.speed * 1000.0f), std::memory_order_relaxed);
                            stats->shot_samples.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            }

            prevTouchWasWeak = (bSpeed < 650.0f) || (bPos.z < 135.0f && std::fabs(bVel.z) < 90.0f);
            lastTouchStep = stepCount;
        }

        // ---- 3. Ball Hit Ground Penalty ----
        if (ballWasAirborne && bPos.z <= 112.0f && !state.goalScored) {
            ballTouchedGroundSinceAir = true;
        }
        // A bounce can reverse vertical velocity between two decision steps without
        // either sample being near the floor.
        if (ballWasAirborne && !car.ballTouchedStep && !state.goalScored &&
            prevBallVel.z < -150.0f && bVel.z > 100.0f &&
            std::min(prevBallPos.z, bPos.z) < 190.0f) {
            ballTouchedGroundSinceAir = true;
        }
        if (ballTouchedGroundSinceAir && !gateBounceSeen) {
            gateBounceSeen = true;
            closeChain = 0;
        }
        if (ballWasAirborne && bPos.z <= 112.0f && !groundPenaltyPaid && !state.goalScored) {
            groundPenaltyPaid = true;
            rPen += cfg.w_ball_ground;
        }

        // ---- 4. Goal Scored Reward (Chain + Ballistic Placement + Speed + Mechanic Finisher) ----
        if (state.goalScored && bPos.y > 0.0f) {
            if (epAirTouches > 0) {
                ShotPrediction goalPred = lastBallisticShot.headingToNet
                    ? lastBallisticShot
                    : PredictGoalLineCrossing(bPos, bVel);

                float gRew = cfg.w_goal_base;
                if (bestChainEp >= 2) {
                    gRew += cfg.w_goal_chain_bonus * (float)std::min(bestChainEp, 6);
                }

                if (!goalPred.isWeakRoller) {
                    gRew += cfg.w_goal_placement * goalPred.placementScore;
                    gRew += cfg.w_goal_speed * goalPred.speedScore;
                }

                bool recentMech = (lastMechanicStep >= 0) && ((stepCount - lastMechanicStep) * dt <= 3.5f);
                bool isMechGoal = false;
                if (recentMech && lastTouchWasMusty) {
                    gRew += cfg.w_goal_mechanic_musty;
                    isMechGoal = true;
                } else if (recentMech && lastTouchWasResetFollowup) {
                    gRew += cfg.w_goal_mechanic_reset;
                    isMechGoal = true;
                } else if (bestChainEp >= 2 && !goalPred.isWeakRoller) {
                    gRew += cfg.w_goal_mechanic_dribble;
                    isMechGoal = true;
                }

                // Actual goal-line crossing, interpolated between the previous and current positions.
                float crossX = bPos.x, crossZ = bPos.z;
                if (prevBallPos.y < 5120.0f && bPos.y >= 5120.0f && bPos.y > prevBallPos.y) {
                    float f = (5120.0f - prevBallPos.y) / (bPos.y - prevBallPos.y);
                    crossX = prevBallPos.x + f * (bPos.x - prevBallPos.x);
                    crossZ = prevBallPos.z + f * (bPos.z - prevBallPos.z);
                }
                float sinceFinal = (lastTouchStep >= 0) ? (float)(stepCount - lastTouchStep) * dt : -1.0f;
                const bool flipFinish = finishFlipStep >= 0 && finishFlipStep == lastTouchStep &&
                    sinceFinal >= 0.0f && sinceFinal <= 3.5f;
                bool clean = IsNoBounceDribbleGoal(true, ballTouchedGroundSinceAir,
                    flipFinish ? std::max(curChainLen, finishCurChain) : curChainLen, sinceFinal);
                if (clean) cleanDribbleGoal = true;
                float actualPlacement = CrossingPlacement(crossX, crossZ);
                if (!gateGoalRecorded) {
                    gateGoalRecorded = true;
                    gateGoalPlacement = (int64_t)std::llround(actualPlacement * 1000.0f);
                    bool noBounceGoal = !ballTouchedGroundSinceAir &&
                        ((lastTouchControlledAir && closeChain >= 2) || (flipFinish && finishCloseChain >= 2)) &&
                        sinceFinal >= 0.0f && sinceFinal <= 3.5f;
                    bool wellPlaced = actualPlacement >= cfg.gate_b_placement && !prevTouchWasWeak;
                    epGate[GM_NOBOUNCE] = noBounceGoal;
                    epGate[GM_GOOD_PLACEMENT] = wellPlaced;
                    epGate[GM_NOBOUNCE_PLACED] = noBounceGoal && wellPlaced;
                    epGate[GM_NOBOUNCE_OR_PLACED] = noBounceGoal || wellPlaced;
                }
                if (!noBounceBonusPaid) {
                    bool closeClean = clean && (closeChain >= 3 || (flipFinish && finishCloseChain >= 3));
                    float nb = NoBounceDribbleGoalBonus(cfg, stage, closeClean, prevTouchWasWeak, closeChain, actualPlacement);
                    if (nb > 0.0f) {
                        noBounceBonusPaid = true;
                        ep_r_no_bounce += nb;
                        gRew += nb;
                    }
                }

                rGoal += gRew;

                if (stats) {
                    stats->total_goals.fetch_add(1, std::memory_order_relaxed);
                    if (bestChainEp >= 2) {
                        stats->goals_off_chains.fetch_add(1, std::memory_order_relaxed);
                        if (!ballTouchedGroundSinceAir) {
                            stats->no_bounce_chain_goals.fetch_add(1, std::memory_order_relaxed);
                            stats->RecordMilestone("first_air_dribble_goal_no_bounce",
                                "{\"chain_len\":" + std::to_string(bestChainEp) + ",\"speed\":" + std::to_string((int)goalPred.speed) + "}");
                        }
                    }
                    if (recentMech && lastTouchWasResetFollowup) {
                        stats->reset_goals.fetch_add(1, std::memory_order_relaxed);
                        stats->RecordMilestone("first_reset_goal",
                            "{\"placement\":" + std::to_string(goalPred.placementScore) + ",\"speed\":" + std::to_string((int)goalPred.speed) + "}");
                    }
                    if (isMechGoal && !goalPred.isWeakRoller && goalPred.placementScore >= 0.72f) {
                        stats->corner_freestyle_goals.fetch_add(1, std::memory_order_relaxed);
                        stats->RecordMilestone("first_corner_freestyle_goal",
                            "{\"placement\":" + std::to_string(goalPred.placementScore) + ",\"speed\":" + std::to_string((int)goalPred.speed) + "}");
                    }
                    if (isMechGoal) stats->mechanic_goals.fetch_add(1, std::memory_order_relaxed);
                    stats->goal_placement_milli.fetch_add((int64_t)(goalPred.placementScore * 1000.0f), std::memory_order_relaxed);
                    stats->goal_speed_milli.fetch_add((int64_t)(goalPred.speed * 1000.0f), std::memory_order_relaxed);
                    stats->goal_samples.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }

        // Stage B+: reward carrying the close ball toward the opponent net at speed.
        if (stage >= 1 && !state.goalScored && ballAir && carAir && !badDodge &&
            !ballTouchedGroundSinceAir && controlledAirTouches > 0 && closeChain >= 1 &&
            lastTouchStep >= 0 && (stepCount - lastTouchStep) * dt <= 1.5f &&
            dist < cfg.close_distance) {
            Vec toNet = SafeUnit(Vec(-bPos.x, 5120.0f - bPos.y, 0.0f));
            float toward = bVel.Dot(toNet);
            float pace = std::clamp((toward - 500.0f) / 1000.0f, 0.0f, 1.0f);
            float closeness = 1.0f - 0.5f * (dist / cfg.close_distance);
            float momentum = std::min(cfg.w_close_momentum * pace * closeness,
                                      std::max(0.0f, 8.0f - epMomentumReward));
            rBallNet += momentum;
            epMomentumReward += momentum;
            ep_r_momentum += momentum;
        }

        if (state.goalScored && bPos.y > 0.0f) {
            pendingFlipPenalty = false;
        } else if (pendingFlipPenalty) {
            // Give a finishing flip time to reach the ball and the net.
            bool incomingShot = finishFlipStep >= 0 && PredictGoalLineCrossing(bPos, bVel).onTarget &&
                (stepCount - finishFlipStep) * dt <= 3.5f && !ballTouchedGroundSinceAir;
            if (isFinal || ((car.isOnGround || onWall) && !incomingShot) ||
                (elapsed - pendingFlipElapsed >= 0.60f && !incomingShot)) {
                chargeWastedFlip();
            }
        }

        ep_r_air_touch += rAirTouch;
        ep_r_air_prox += rAirProx;
        ep_r_chain += rChain;
        ep_r_ball_net += rBallNet;
        ep_r_shot += rShot;
        ep_r_goal += rGoal;
        ep_r_reset += rReset;
        ep_r_musty += rMusty;
        ep_r_pen += rPen;

        prevHasFlip = nowHasFlip;
        prevOnWall = onWall;
        prevIsFlipping = car.isFlipping;
        prevBallVel = bVel;
        prevBallPos = bPos;
        prevCarFwd = car.rotMat.forward;
        prevCarUp = car.rotMat.up;
        prevBoost = car.boost;

        return rAirTouch + rAirProx + rChain + rBallNet + rShot + rGoal + rReset + rMusty + rPen;
    }
};

} // namespace Freestyle
