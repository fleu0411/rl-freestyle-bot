#pragma once

#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Rewards/Reward.h>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

#include "Config.h"
#include "Helpers.h"
#include "StatsTracker.h"

namespace Freestyle {

// Faithful C++ port of NectoRewardFunction (github.com/Rolv-Arild/Necto/blob/master/training/reward.py)
// as the dominant reward for Nexto fine-tuning, plus small ball-contact-only freestyle bonuses.
// Zero rewards are paid for flips, dashes, or wall jumps without ball contact.
class NextoFineTuneReward : public RLGC::Reward {
public:
    const KitConfig& cfg;
    StatsTracker* stats;
    ArenaEpisodeMeta* arenaMeta;

    // Exact NectoRewardFunction weights
    float team_spirit = 0.6f;
    float goal_w = 10.0f;
    float win_prob_w = 10.0f;
    float goal_dist_w = 10.0f;
    float goal_speed_bonus_w = 2.5f;
    float goal_dist_bonus_w = 2.5f;
    float demo_w = 8.0f;
    float dist_w = 0.25f;
    float align_w = 0.25f;
    float boost_gain_w = 1.5f;
    float boost_lose_w = 0.8f;
    float ang_vel_w = 0.0f;       // 0.0 so spinning/flipping without ball contact pays nothing
    float touch_grass_w = 0.005f;
    float touch_height_w = 3.0f;
    float touch_accel_w = 0.5f;
    float flip_reset_w = 10.0f;
    float opponent_punish_w = 1.0f;
    float concede_w = 0.0f;        // Extra direct penalty for conceding (on top of the zero-sum goal term)

    // Small ball-contact-only freestyle bonuses (well below Nexto's core weights)
    float fs_air_dribble_touch_w = 0.25f;
    float fs_reset_followup_touch_w = 1.50f;
    float fs_flick_or_musty_touch_w = 1.00f;
    float fs_wall_takeoff_touch_w = 0.40f;

    struct PrevPlayerInfo {
        float boost = 33.0f;
        bool has_flip = true;
        bool is_demoed = false;
        int last_air_touch_step = -999;
        int air_dribble_chain = 0;
        int last_wall_ball_touch_step = -999;
        int last_dribble_step = -999;
        bool got_reset_pending_followup = false;
        int reset_step = -999;
    };

    float state_quality = 0.0f;
    std::vector<float> player_qualities;
    Vec prev_ball_vel{0, 0, 0};
    std::unordered_map<uint32_t, PrevPlayerInfo> prev_players;
    int step_count = 0;
    float step_dt = 8.0f / 120.0f;
    bool episode_counted = false;

    NextoFineTuneReward(
        const KitConfig& config,
        StatsTracker* statsTracker = nullptr,
        ArenaEpisodeMeta* meta = nullptr
    ) : cfg(config), stats(statsTracker), arenaMeta(meta), step_dt((float)config.action_repeat / 120.0f) {
        auto W = [&](const char* k, float cur) { auto it = cfg.nexto_reward.find(k); return it != cfg.nexto_reward.end() ? it->second : cur; };
        goal_w = W("goal_w", goal_w);
        concede_w = W("concede_w", concede_w);
        win_prob_w = W("win_prob_w", win_prob_w);
        goal_dist_w = W("goal_dist_w", goal_dist_w);
        goal_speed_bonus_w = W("goal_speed_bonus_w", goal_speed_bonus_w);
        goal_dist_bonus_w = W("goal_dist_bonus_w", goal_dist_bonus_w);
        demo_w = W("demo_w", demo_w);
        dist_w = W("dist_w", dist_w);
        align_w = W("align_w", align_w);
        boost_gain_w = W("boost_gain_w", boost_gain_w);
        boost_lose_w = W("boost_lose_w", boost_lose_w);
        touch_grass_w = W("touch_grass_w", touch_grass_w);
        touch_height_w = W("touch_height_w", touch_height_w);
        touch_accel_w = W("touch_accel_w", touch_accel_w);
        flip_reset_w = W("flip_reset_w", flip_reset_w);
        fs_air_dribble_touch_w = W("fs_air_dribble_touch_w", fs_air_dribble_touch_w);
        fs_reset_followup_touch_w = W("fs_reset_followup_touch_w", fs_reset_followup_touch_w);
        fs_flick_or_musty_touch_w = W("fs_flick_or_musty_touch_w", fs_flick_or_musty_touch_w);
        fs_wall_takeoff_touch_w = W("fs_wall_takeoff_touch_w", fs_wall_takeoff_touch_w);
        std::cout << "[NextoReward] goal_w=" << goal_w << " concede_w=" << concede_w
                  << " goal_speed_bonus_w=" << goal_speed_bonus_w << " goal_dist_bonus_w=" << goal_dist_bonus_w
                  << " touch_height_w=" << touch_height_w << " touch_accel_w=" << touch_accel_w
                  << " flip_reset_w=" << flip_reset_w << " dist_w=" << dist_w << " align_w=" << align_w
                  << " boost_gain_w=" << boost_gain_w << " boost_lose_w=" << boost_lose_w
                  << " demo_w=" << demo_w << " win_prob_w=" << win_prob_w << " goal_dist_w=" << goal_dist_w
                  << " fs_air=" << fs_air_dribble_touch_w << " fs_reset=" << fs_reset_followup_touch_w
                  << " fs_flick=" << fs_flick_or_musty_touch_w << " fs_wall=" << fs_wall_takeoff_touch_w << std::endl;
    }

    static inline float HeightActivation(float z) {
        return std::cbrt((z - 150.0f) / RLGC::CommonValues::CEILING_Z);
    }

    static inline float CosSim(const Vec& a, const Vec& b) {
        float na = SafeNorm(a);
        float nb = SafeNorm(b);
        if (na < 1e-6f || nb < 1e-6f) return 0.0f;
        return a.Dot(b) / (na * nb);
    }

    static inline float DistToClosestWall(float x, float y) {
        float ax = std::fabs(x);
        float ay = std::fabs(y);
        float dist_side = std::fabs(4096.0f - ax);
        float dist_back = std::fabs(5120.0f - ay);

        constexpr float x1 = 4096.0f - 1152.0f, y1 = 5120.0f;
        constexpr float x2 = 4096.0f, y2 = 5120.0f - 1152.0f;
        float A = ax - x1;
        float B = ay - y1;
        constexpr float C = x2 - x1;
        constexpr float D = y2 - y1;
        constexpr float len_sq = C * C + D * D;
        float param = std::clamp((A * C + B * D) / len_sq, 0.0f, 1.0f);
        float xx = x1 + param * C;
        float yy = y1 + param * D;
        float dx = ax - xx;
        float dy = ay - yy;
        float dist_corner = std::sqrt(dx * dx + dy * dy);
        return std::min({dist_side, dist_back, dist_corner});
    }

    // Logistic approximation of rocket_learn's scoreboard win_prob(team_size, time_left, score_diff)
    static inline float ApproxWinProb(int scoreDiff, float secondsLeft) {
        if (scoreDiff == 0) return 0.5f;
        float tNorm = std::sqrt(std::max(secondsLeft, 15.0f) / 300.0f);
        float z = 0.70f * (float)scoreDiff / tNorm;
        return 1.0f / (1.0f + std::exp(-z));
    }

    void ComputeStateQualities(const RLGC::GameState& state, int scoreDiff, float secondsLeft, float& outSQ, std::vector<float>& outPQ) const {
        const Vec blueGoal = (RLGC::CommonValues::BLUE_GOAL_BACK + RLGC::CommonValues::BLUE_GOAL_CENTER) * 0.5f;
        const Vec orangeGoal = (RLGC::CommonValues::ORANGE_GOAL_BACK + RLGC::CommonValues::ORANGE_GOAL_CENTER) * 0.5f;
        const Vec& bp = state.ball.pos;

        float sq = 0.5f * goal_dist_w * (
            std::exp(-SafeNorm(orangeGoal - bp) / RLGC::CommonValues::CAR_MAX_SPEED)
            - std::exp(-SafeNorm(blueGoal - bp) / RLGC::CommonValues::CAR_MAX_SPEED)
        );
        sq += win_prob_w * ApproxWinProb(scoreDiff, secondsLeft);
        outSQ = sq * 0.5f;

        outPQ.assign(state.players.size(), 0.0f);
        for (size_t i = 0; i < state.players.size(); ++i) {
            const auto& p = state.players[i];
            float align = 0.5f * (
                CosSim(bp - p.pos, RLGC::CommonValues::ORANGE_GOAL_BACK - p.pos)
                - CosSim(bp - p.pos, RLGC::CommonValues::BLUE_GOAL_BACK - p.pos)
            );
            if (p.team == Team::ORANGE) align *= -1.0f;
            float liu_dist = std::exp(-SafeNorm(bp - p.pos) / 1410.0f);
            outPQ[i] = dist_w * liu_dist + align_w * align;
        }
    }

    void Reset(const RLGC::GameState& initialState) override {
        step_count = 0;
        episode_counted = false;
        prev_ball_vel = initialState.ball.vel;
        prev_players.clear();
        for (const auto& p : initialState.players) {
            PrevPlayerInfo info;
            info.boost = p.boost;
            info.has_flip = p.HasFlipOrJump();
            info.is_demoed = p.isDemoed;
            prev_players[p.carId] = info;
        }
        ComputeStateQualities(initialState, 0, cfg.game_timeout_seconds, state_quality, player_qualities);
    }

    std::vector<float> GetAllRewards(const RLGC::GameState& state, bool isFinal) override {
        step_count++;
        const size_t n = state.players.size();
        if (player_qualities.size() != n) {
            Reset(state);
        }

        float secondsLeft = std::max(0.0f, cfg.game_timeout_seconds - step_count * step_dt);
        int blueScored = (state.goalScored && state.ball.pos.y > 0.0f) ? 1 : 0;
        int orangeScored = (state.goalScored && state.ball.pos.y < 0.0f) ? 1 : 0;
        int scoreDiff = blueScored - orangeScored;

        float newSQ = 0.0f;
        std::vector<float> newPQ;
        ComputeStateQualities(state, scoreDiff, secondsLeft, newSQ, newPQ);

        std::vector<float> rew(n, 0.0f);
        const Vec& bp = state.ball.pos;
        const Vec& bv = state.ball.vel;
        const float h0 = HeightActivation(0.0f);
        const float h1 = HeightActivation(RLGC::CommonValues::CEILING_Z);

        for (size_t i = 0; i < n; ++i) {
            const auto& p = state.players[i];
            auto& prev = prev_players[p.carId];
            const bool isBlue = (p.team == Team::BLUE);
            const Vec attGoal = isBlue ? RLGC::CommonValues::ORANGE_GOAL_CENTER : RLGC::CommonValues::BLUE_GOAL_CENTER;
            const bool curHasFlip = p.HasFlipOrJump();

            // Track ground dribble state (no reward until ball contact / flick)
            {
                float dx = bp.x - p.pos.x;
                float dy = bp.y - p.pos.y;
                float hd = std::sqrt(dx * dx + dy * dy);
                float dz = bp.z - p.pos.z;
                if (p.isOnGround && hd < 165.0f && dz > 65.0f && dz < 235.0f && SafeNorm(bv - p.vel) < 500.0f) {
                    prev.last_dribble_step = step_count;
                }
            }

            // 1. Ball contact rewards (Necto core + small contact-only freestyle bonuses)
            if (p.ballTouchedStep) {
                float avgH = 0.5f * (p.pos.z + bp.z);
                float hx = HeightActivation(avgH);
                float hf = (hx - h0) / (h1 - h0);
                hf = hf * hf;
                float wallDistF = 1.0f - std::exp(-DistToClosestWall(p.pos.x, p.pos.y) / RLGC::CommonValues::CAR_MAX_SPEED);
                rew[i] += touch_height_w * hf * (1.0f + wallDistF);

                float dv = SafeNorm(bv - prev_ball_vel);
                rew[i] += touch_accel_w * (1.0f - hf) * (dv / RLGC::CommonValues::CAR_MAX_SPEED);

                // Necto's exact flip-reset check (ball contact + gained flip underneath ball)
                bool isNextoReset = curHasFlip && !prev.has_flip
                    && p.pos.z > 3.0f * RLGC::CommonValues::BALL_RADIUS
                    && SafeNorm(bp - p.pos) < 2.0f * RLGC::CommonValues::BALL_RADIUS
                    && CosSim(bp - p.pos, p.rotMat.up * -1.0f) > 0.9f;
                if (isNextoReset) {
                    rew[i] += flip_reset_w;
                    prev.got_reset_pending_followup = true;
                    prev.reset_step = step_count;
                    if (stats) stats->flip_resets.fetch_add(1, std::memory_order_relaxed);
                }

                // Small contact-only freestyle bonuses:
                if (IsOnWall(p) && p.pos.z > 220.0f) {
                    prev.last_wall_ball_touch_step = step_count;
                }

                // (a) Aerial touches & air dribble chain (strictly on ballTouchedStep)
                if (!p.isOnGround && bp.z > 220.0f) {
                    if (stats) stats->air_touches.fetch_add(1, std::memory_order_relaxed);

                    if ((step_count - prev.last_air_touch_step) <= 12 && SafeNorm(bp - p.pos) < 350.0f) {
                        prev.air_dribble_chain++;
                        Vec toAtt = SafeUnit(attGoal - bp);
                        if (bv.Dot(toAtt) > 150.0f) {
                            rew[i] += fs_air_dribble_touch_w;
                        }
                    } else {
                        prev.air_dribble_chain = 1;
                    }
                    prev.last_air_touch_step = step_count;

                    // (b) Wall-takeoff -> aerial follow-up touch (paid ONLY on aerial ball touch!)
                    if ((step_count - prev.last_wall_ball_touch_step) >= 2 && (step_count - prev.last_wall_ball_touch_step) <= 24) {
                        rew[i] += fs_wall_takeoff_touch_w;
                        prev.last_wall_ball_touch_step = -999;
                        if (stats) stats->wall_takeoffs.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    prev.air_dribble_chain = 0;
                }

                // (c) Flip-reset -> follow-up touch using the flip
                if (prev.got_reset_pending_followup && (step_count - prev.reset_step) >= 2 && (step_count - prev.reset_step) <= 30) {
                    if (p.isFlipping || p.hasFlipped) {
                        rew[i] += fs_reset_followup_touch_w;
                        prev.got_reset_pending_followup = false;
                    }
                }

                // (d) Flick / Musty shot on ball contact
                bool recentDribble = (step_count - prev.last_dribble_step) <= 8;
                bool aerialFlip = (!p.isOnGround && bp.z > 220.0f);
                if ((recentDribble || aerialFlip) && (p.isFlipping || p.hasFlipped)) {
                    Vec toAtt = SafeUnit(attGoal - bp);
                    float dGoalVel = (bv - prev_ball_vel).Dot(toAtt);
                    if (dGoalVel > 400.0f) {
                        rew[i] += fs_flick_or_musty_touch_w * std::min(1.5f, dGoalVel / 1000.0f);
                        prev.last_dribble_step = -999;
                        if (aerialFlip && stats) stats->musty.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }

            if (p.isOnGround) {
                prev.got_reset_pending_followup = false;
            }

            // 2. Boost gain / lose (exact Necto sqrt shaping)
            float bCur = std::sqrt(std::clamp(p.boost / 100.0f, 0.0f, 1.0f));
            float bPrev = std::sqrt(std::clamp(prev.boost / 100.0f, 0.0f, 1.0f));
            float bDiff = bCur - bPrev;
            if (bDiff >= 0.0f) {
                rew[i] += boost_gain_w * bDiff;
            } else if (p.pos.z < RLGC::CommonValues::GOAL_HEIGHT) {
                rew[i] += boost_lose_w * bDiff * (1.0f - p.pos.z / RLGC::CommonValues::GOAL_HEIGHT);
            }

            // 3. Touch grass penalty (exact Necto)
            if (p.isOnGround && p.pos.z < RLGC::CommonValues::BALL_RADIUS) {
                rew[i] -= touch_grass_w;
            }

            // 4. Demo reward / penalty (exact Necto)
            if (p.isDemoed && !prev.is_demoed) {
                rew[i] -= demo_w * 0.5f;
            }
            if (p.eventState.demo) {
                rew[i] += demo_w * 0.5f;
            }

            // 5. Potential-based deltas (state quality + player quality)
            rew[i] += (newPQ[i] - player_qualities[i]);
            rew[i] += isBlue ? (newSQ - state_quality) : -(newSQ - state_quality);

            // 6. Goal bonuses (exact Necto)
            if (blueScored || orangeScored) {
                bool myTeamScored = (isBlue && blueScored) || (!isBlue && orangeScored);
                if (myTeamScored) {
                    float gSpeed = SafeNorm(prev_ball_vel);
                    rew[i] += goal_w + goal_speed_bonus_w * (gSpeed / RLGC::CommonValues::BALL_MAX_SPEED);
                } else {
                    rew[i] -= concede_w;
                    float dBall = SafeNorm(p.pos - bp);
                    rew[i] -= goal_dist_bonus_w * (1.0f - std::exp(-dBall / RLGC::CommonValues::CAR_MAX_SPEED));
                }
            }

            prev.boost = p.boost;
            prev.has_flip = curHasFlip;
            prev.is_demoed = p.isDemoed;
        }

        // 7. Team spirit + zero-sum opponent punishment (exact Necto)
        float blueSum = 0.0f, orangeSum = 0.0f;
        int blueCnt = 0, orangeCnt = 0;
        for (size_t i = 0; i < n; ++i) {
            if (state.players[i].team == Team::BLUE) { blueSum += rew[i]; blueCnt++; }
            else { orangeSum += rew[i]; orangeCnt++; }
        }
        float bm = (blueCnt > 0) ? (blueSum / (float)blueCnt) : 0.0f;
        float om = (orangeCnt > 0) ? (orangeSum / (float)orangeCnt) : 0.0f;

        std::vector<float> finalRew(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            if (state.players[i].team == Team::BLUE)
                finalRew[i] = (1.0f - team_spirit) * rew[i] + team_spirit * bm - opponent_punish_w * om;
            else
                finalRew[i] = (1.0f - team_spirit) * rew[i] + team_spirit * om - opponent_punish_w * bm;
        }

        state_quality = newSQ;
        player_qualities = std::move(newPQ);
        prev_ball_vel = bv;

        if (stats) {
            if (state.goalScored) stats->goals.fetch_add(1, std::memory_order_relaxed);
            if (isFinal && !episode_counted) {
                episode_counted = true;
                ScenarioKind sc = arenaMeta ? arenaMeta->scenario : ScenarioKind::Kickoff;
                int stg = arenaMeta ? arenaMeta->stage : 4;
                stats->RecordGameEnd(sc, stg, state.goalScored);
            }
        }

        return finalRew;
    }

    std::string GetName() override { return "NextoFineTuneReward"; }
};

} // namespace Freestyle
