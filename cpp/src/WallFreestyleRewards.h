#pragma once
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
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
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

    // Rolling curriculum gates
    int64_t rolling_window_steps = 40000000;
    int64_t rolling_min_observed_steps = 20000000;
    int64_t curriculum_check_interval = 10000000;
    double gate_a_air_touches = 1.8;
    double gate_a_chain = 1.4;
    double gate_b_no_bounce_rate = 0.20;
    double gate_b_chain = 3.0;
    int gate_b_required_checks = 3;
    int64_t gate_b_required_span = 20000000;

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
    int capped = std::min(chain, 6);
    return cfg.w_no_bounce_dribble_goal * (float)capped * (0.5f + 0.5f * std::clamp(placement, 0.0f, 1.0f));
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

    struct RollSnap {
        int64_t ts = 0, episodes = 0, air = 0, chain = 0, noBounce = 0, chainGoals = 0, resetFollowups = 0;
    };
    struct RollingMetrics {
        int64_t episodes = 0, span = 0;
        double airTouches = 0, chain = 0, noBounceRate = 0, goalChainRate = 0, resetFollowRate = 0;
    };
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
            f << curriculum_stage.load(std::memory_order_relaxed) << " " << stage_enter_ts << "\n";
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
        curriculum_stage.store(st, std::memory_order_relaxed);
        stage_enter_ts = std::min(entered, currentTs);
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

    void MaybeAdvanceStage(const WallFreestyleConfig& cfg, int64_t ts) {
        if (!cfg.auto_advance) return;
        std::lock_guard<std::mutex> lock(roll_mutex);
        int cur = curriculum_stage.load(std::memory_order_relaxed);
        if (cur > 2) return;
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

        bool enoughData = m.episodes >= 500 && m.span >= cfg.rolling_min_observed_steps;

        if (cur == 0) {
            if (enoughData && ts >= cfg.min_steps_stage_a &&
                m.airTouches >= cfg.gate_a_air_touches && m.chain >= cfg.gate_a_chain) {
                EnterStageLocked(1, ts);
            }
        } else if (cur == 1) {
            bool pass = enoughData && m.noBounceRate >= cfg.gate_b_no_bounce_rate && m.chain >= cfg.gate_b_chain;
            if (pass) {
                if (bc_consecutive_checks == 0) bc_first_pass_ts = ts;
                bc_consecutive_checks++;
            } else {
                bc_consecutive_checks = 0;
                bc_first_pass_ts = -1;
            }
            if (bc_consecutive_checks >= cfg.gate_b_required_checks &&
                (ts - bc_first_pass_ts) >= cfg.gate_b_required_span &&
                (ts - stage_enter_ts) >= cfg.min_steps_stage_b) {
                EnterStageLocked(2, ts);
            }
        } else if (cur == 2 && enoughData && (ts - stage_enter_ts) >= cfg.min_steps_stage_c) {
            if (m.resetFollowRate >= 0.08 && m.goalChainRate >= 0.06) {
                EnterStageLocked(3, ts);
            }
        }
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
        {
            std::lock_guard<std::mutex> rl(roll_mutex);
            roll = RollingLocked(ts, 40000000);
            rollChecks = bc_consecutive_checks;
            rollStageSteps = ts - stage_enter_ts;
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
        bool startedFlip = (car.isFlipping && !prevIsFlipping);
        if (startedFlip) {
            flipStartStep = stepCount;
            // Tightened Musty pose: actual backflip (pitch > 0.5) while nose pitched downward (fwd.z < -0.35)
            // and car under/near ball height, with backward pitch angular velocity.
            const bool backflipInput = (car.prevAction[2] > 0.5f);
            const bool noseDown = (prevCarFwd.z < -0.35f || car.rotMat.forward.z < -0.35f);
            const bool inverted = (prevCarUp.z < -0.20f);
            flipWasMustyPose = (elapsed >= 0.35f) && backflipInput && (noseDown || inverted);
            flipWasFromGround = (cPos.z < 160.0f);
            flipWasFromReset = hasResetFlip;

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

            // ---- Stage A: Controlled Air Touch ----
            if (ballAir && carAir) {
                epAirTouches++;
                // Controlled touch: doesn't slam ball downward; either lifts it or advances toward net
                bool controlled = (bVel.z > -150.0f || bVel.y > 120.0f) && (bSpeed < 2600.0f);
                if (controlled && epTouchRewardSum < cfg.max_touch_reward_per_ep) {
                    float gain = cfg.w_air_touch * (bVel.z > 0.0f ? 1.0f : 0.7f);
                    gain = std::min(gain, cfg.max_touch_reward_per_ep - epTouchRewardSum);
                    rAirTouch += gain;
                    epTouchRewardSum += gain;
                }

                // Update air dribble chain
                if (curChainLen > 0 && timeSincePrevTouch <= 1.15f && dist <= 380.0f) {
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
                if (stage >= 1 && curChainLen >= 2 && controlled && epTouchRewardSum < cfg.max_touch_reward_per_ep) {
                    int cappedChain = std::min(curChainLen, 8);
                    float cGain = cfg.w_air_dribble_chain * (0.4f + 0.15f * (float)cappedChain);
                    cGain = std::min(cGain, cfg.max_touch_reward_per_ep - epTouchRewardSum);
                    rChain += cGain;
                    epTouchRewardSum += cGain;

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
                mustyPaidThisChain = false;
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
                        stats->RecordMilestone("first_double_reset_chain", "{\"resets\":2}");
                    } else if (resetChainLen == 3) {
                        stats->multi_resets_3.fetch_add(1, std::memory_order_relaxed);
                        stats->RecordMilestone("first_triple_reset_chain", "{\"resets\":3}");
                    } else if (resetChainLen >= 4) {
                        stats->multi_resets_4.fetch_add(1, std::memory_order_relaxed);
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
                }
            }

            // ---- Musty Flick (Air Dribble, Ground, and Arsenal-style Reset -> Musty) ----
            if (isMustyTouch && !mustyPaidThisChain) {
                mustyPaidThisChain = true;
                lastTouchWasMusty = true;
                lastMechanicStep = stepCount;

                if (stats) {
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
                        stats->RecordMilestone("first_arsenal_musty", "{\"ball_speed\":" + std::to_string((int)bSpeed) + "}");
                    }
                    if (stage >= 3 && cfg.w_arsenal_musty_hook > 0.0f) {
                        rMusty += cfg.w_arsenal_musty_hook;
                    }
                }
            }

            // ---- Directional Air Flick (Stage C+: flip shot off air dribble toward net) ----
            if (stage >= 2 && carAir && curChainLen >= 2 && !isMustyTouch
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
                bool clean = IsNoBounceDribbleGoal(true, ballTouchedGroundSinceAir, curChainLen, sinceFinal);
                if (clean) cleanDribbleGoal = true;
                if (!noBounceBonusPaid) {
                    float nb = NoBounceDribbleGoalBonus(cfg, stage, clean, prevTouchWasWeak, curChainLen, CrossingPlacement(crossX, crossZ));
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
