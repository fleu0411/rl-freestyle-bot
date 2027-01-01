#pragma once

#include <algorithm>
#include <unordered_map>
#include <vector>
#include <RLGymCPP/Rewards/Reward.h>
#include "Config.h"
#include "FreestyleRewards.h"
#include "GeneralRewards.h"
#include "Helpers.h"
#include "MovementRewards.h"
#include "StatsTracker.h"

namespace Freestyle {

class FreestyleRewardSystem : public RLGC::Reward {
public:
    const KitConfig& cfg;
    StatsTracker* stats;
    ArenaEpisodeMeta* arenaMeta; // Shared with CurriculumStateSetter for this arena

    GeneralRewards general;
    MovementRewards movement;
    FreestyleRewards freestyle;
    bool episode_counted = false;

    // Cached weights for fast hot-loop access
    float w_goal_scored, w_vel_ball_to_goal, w_vel_player_to_ball, w_touch_quality;
    float w_ground_dribble, w_flick, w_save_or_clear;
    float w_boost_pickup, w_boost_discipline;
    float w_demo_opponent, w_bump_opponent, w_kickoff_speedflip, w_shadow_positioning;
    float w_safe_clear, w_idle_penalty;
    float w_wave_dash, w_zap_dash, w_wall_dash, w_chain_dash, w_half_flip, w_fast_recovery, w_supersonic;
    float w_wall_takeoff, w_wall_takeoff_air_touch, w_empty_wall_jump, w_air_touch, w_air_dribble;
    float w_flip_reset, w_multi_reset_bonus, w_flip_after_reset, w_musty_flick, w_maktuf_reset, w_arsenal_reset;
    float w_combo_dribble_reset, w_combo_takeoff_dribble, w_combo_takeoff_chain, w_freestyle_goal_bonus;

    FreestyleRewardSystem(
        const KitConfig& config,
        StatsTracker* statsTracker = nullptr,
        ArenaEpisodeMeta* meta = nullptr
    ) : cfg(config),
        stats(statsTracker),
        arenaMeta(meta),
        general((float)config.action_repeat / 120.0f),
        movement((float)config.action_repeat / 120.0f),
        freestyle((float)config.action_repeat / 120.0f, config.wall_takeoff_detection)
    {
        w_goal_scored = cfg.GetWeight("goal_scored", 15.0f);
        w_vel_ball_to_goal = cfg.GetWeight("velocity_ball_to_goal", 0.80f);
        w_vel_player_to_ball = cfg.GetWeight("velocity_player_to_ball", 0.25f);
        w_touch_quality = cfg.GetWeight("touch_quality", 1.20f);
        w_ground_dribble = cfg.GetWeight("ground_dribble", 0.40f);
        w_flick = cfg.GetWeight("flick", 2.50f);
        w_save_or_clear = cfg.GetWeight("save_or_clear", 1.50f);
        w_boost_pickup = cfg.GetWeight("boost_pickup", 0.15f);
        w_boost_discipline = cfg.GetWeight("boost_discipline", 0.02f);
        w_demo_opponent = cfg.GetWeight("demo_opponent", 2.5f);
        w_bump_opponent = cfg.GetWeight("bump_opponent", 0.25f);
        w_kickoff_speedflip = cfg.GetWeight("kickoff_speedflip", 0.25f);
        w_shadow_positioning = cfg.GetWeight("shadow_positioning", 0.15f);
        w_safe_clear = cfg.GetWeight("safe_clear_under_pressure", 0.80f);
        w_idle_penalty = cfg.GetWeight("idle_penalty", -0.05f);

        w_wave_dash = cfg.GetWeight("wave_dash", 0.25f);
        w_zap_dash = cfg.GetWeight("zap_dash", 0.00f);
        w_wall_dash = cfg.GetWeight("wall_dash", 0.50f);
        w_chain_dash = cfg.GetWeight("chain_dash", 0.25f);
        w_half_flip = cfg.GetWeight("half_flip", 0.40f);
        w_fast_recovery = cfg.GetWeight("fast_recovery", 0.05f);
        w_supersonic = cfg.GetWeight("supersonic_speed", 0.00f);

        w_wall_takeoff = cfg.GetWeight("wall_takeoff", 0.50f);
        w_wall_takeoff_air_touch = cfg.GetWeight("wall_takeoff_air_touch", 0.80f);
        w_empty_wall_jump = cfg.GetWeight("empty_wall_jump", -0.25f);
        w_air_touch = cfg.GetWeight("air_touch", 0.40f);
        w_air_dribble = cfg.GetWeight("air_dribble", 0.25f);
        w_flip_reset = cfg.GetWeight("flip_reset", 3.50f);
        w_multi_reset_bonus = cfg.GetWeight("multi_reset_bonus", 3.00f);
        w_flip_after_reset = cfg.GetWeight("flip_after_reset", 1.50f);
        w_musty_flick = cfg.GetWeight("musty_flick", 2.50f);
        w_maktuf_reset = cfg.GetWeight("maktuf_reset", 2.50f);
        w_arsenal_reset = cfg.GetWeight("arsenal_reset", 2.00f);
        w_combo_dribble_reset = cfg.GetWeight("combo_dribble_reset", 2.00f);
        w_combo_takeoff_dribble = cfg.GetWeight("combo_takeoff_dribble", 0.50f);
        w_combo_takeoff_chain = cfg.GetWeight("combo_takeoff_chain", 2.50f);
        w_freestyle_goal_bonus = cfg.GetWeight("freestyle_goal_bonus", 5.00f);
    }

    float GetAnnealFactor(int64_t ts) const {
        if (!cfg.reward_schedule.anneal_enabled) return 1.0f;
        int64_t start = cfg.reward_schedule.anneal_start_ts;
        int64_t end = cfg.reward_schedule.anneal_end_ts;
        float min_f = cfg.reward_schedule.shaping_min_factor;
        if (ts <= start) return 1.0f;
        if (ts >= end || end <= start) return min_f;
        float frac = (float)(ts - start) / (float)(end - start);
        return 1.0f - frac * (1.0f - min_f);
    }

    void Reset(const RLGC::GameState& initialState) override {
        episode_counted = false;
        general.Reset(initialState);
        movement.Reset(initialState);
        freestyle.Reset(initialState);
    }

    std::vector<float> GetAllRewards(const RLGC::GameState& state, bool isFinal) override {
        auto mults = ComputeSpaceMultipliers(state, cfg.space_awareness);

        std::unordered_map<uint32_t, GeneralTerms> gen_terms;
        std::unordered_map<uint32_t, GeneralEvents> gen_events;
        std::unordered_map<uint32_t, MovementTerms> mov_terms;
        std::unordered_map<uint32_t, MovementEvents> mov_events;
        std::unordered_map<uint32_t, FreestyleTerms> fs_terms;
        std::unordered_map<uint32_t, FreestyleEvents> fs_events;

        general.Compute(state, mults.pressure, gen_terms, &gen_events);
        movement.Compute(state, mov_terms, mov_events);
        freestyle.Compute(state, mults.freestyle, fs_terms, fs_events);

        int64_t ts = stats ? stats->cumulative_timesteps.load(std::memory_order_relaxed) : 0;
        float anneal = GetAnnealFactor(ts);
        float zs_weight = cfg.reward_schedule.zero_sum_opponent_weight;

        size_t n = state.players.size();
        std::vector<float> raw_total(n, 0.0f);
        std::vector<float> comp_total(n, 0.0f);

        for (size_t i = 0; i < n; ++i) {
            uint32_t cid = state.players[i].carId;
            const auto& g = gen_terms[cid];
            const auto& m = mov_terms[cid];
            const auto& f = fs_terms[cid];

            // Competitive (ZERO_SUM_KEYS): goals, ball-to-goal, touch, flick, save/clear, demo
            float c_goal = g.goal_scored * w_goal_scored;
            float c_vbg = g.velocity_ball_to_goal * (w_vel_ball_to_goal * anneal);
            float c_touch = g.touch_quality * (w_touch_quality * anneal);
            float c_flick = g.flick * w_flick;
            float c_save = g.save_or_clear * w_save_or_clear;
            float c_demo = g.demo_opponent * w_demo_opponent;
            float c_clear = g.safe_clear_under_pressure * w_safe_clear;

            float comp = c_goal + c_vbg + c_touch + c_flick + c_save + c_demo + c_clear;

            float non_comp =
                g.velocity_player_to_ball * (w_vel_player_to_ball * anneal)
                + g.ground_dribble * w_ground_dribble
                + g.boost_pickup * (w_boost_pickup * anneal)
                + g.boost_discipline * w_boost_discipline
                + g.bump_opponent * w_bump_opponent
                + g.kickoff_speedflip * w_kickoff_speedflip
                + g.shadow_positioning * w_shadow_positioning
                + g.idle_penalty * w_idle_penalty
                + m.wave_dash * w_wave_dash
                + m.zap_dash * w_zap_dash
                + m.wall_dash * w_wall_dash
                + m.chain_dash * w_chain_dash
                + m.half_flip * w_half_flip
                + m.fast_recovery * w_fast_recovery
                + m.supersonic_speed * (w_supersonic * anneal)
                + f.wall_takeoff * w_wall_takeoff
                + f.wall_takeoff_air_touch * w_wall_takeoff_air_touch
                + f.empty_wall_jump * w_empty_wall_jump
                + f.air_touch * w_air_touch
                + f.air_dribble * (w_air_dribble * anneal)
                + f.flip_reset * w_flip_reset
                + f.multi_reset_bonus * w_multi_reset_bonus
                + f.flip_after_reset * w_flip_after_reset
                + f.musty_flick * w_musty_flick
                + f.maktuf_reset * w_maktuf_reset
                + f.arsenal_reset * w_arsenal_reset
                + f.combo_dribble_reset * w_combo_dribble_reset
                + f.combo_takeoff_dribble * (w_combo_takeoff_dribble * anneal)
                + f.combo_takeoff_chain * w_combo_takeoff_chain
                + f.freestyle_goal_bonus * w_freestyle_goal_bonus;

            raw_total[i] = comp + non_comp;
            comp_total[i] = comp;

            if (stats) {
                const auto& ge = gen_events[cid];
                const auto& me = mov_events[cid];
                const auto& fe = fs_events[cid];
                if (ge.ball_touch) stats->ball_touches.fetch_add(ge.ball_touch, std::memory_order_relaxed);
                if (ge.ground_dribble) stats->ground_dribbles.fetch_add(ge.ground_dribble, std::memory_order_relaxed);
                if (ge.flick) stats->flicks.fetch_add(ge.flick, std::memory_order_relaxed);
                if (ge.save_or_clear) stats->saves_clears.fetch_add(ge.save_or_clear, std::memory_order_relaxed);

                if (me.wave_dash) stats->wave_dash.fetch_add(me.wave_dash, std::memory_order_relaxed);
                if (me.zap_dash) stats->zap_dash.fetch_add(me.zap_dash, std::memory_order_relaxed);
                if (me.wall_dash) stats->wall_dash.fetch_add(me.wall_dash, std::memory_order_relaxed);
                if (me.chain_dash) stats->chain_dash.fetch_add(me.chain_dash, std::memory_order_relaxed);
                if (me.half_flip) stats->half_flip.fetch_add(me.half_flip, std::memory_order_relaxed);

                if (fe.wall_takeoff) stats->wall_takeoffs.fetch_add(fe.wall_takeoff, std::memory_order_relaxed);
                if (fe.wall_takeoff_air_touch) stats->wall_takeoff_air_touch.fetch_add(fe.wall_takeoff_air_touch, std::memory_order_relaxed);
                if (fe.empty_wall_jump) stats->empty_wall_jump.fetch_add(fe.empty_wall_jump, std::memory_order_relaxed);
                if (fe.air_touch) stats->air_touches.fetch_add(fe.air_touch, std::memory_order_relaxed);
                if (fe.flip_reset) stats->flip_resets.fetch_add(fe.flip_reset, std::memory_order_relaxed);
                if (fe.multi_reset) stats->multi_reset.fetch_add(fe.multi_reset, std::memory_order_relaxed);
                if (fe.musty) stats->musty.fetch_add(fe.musty, std::memory_order_relaxed);
                if (fe.maktuf) stats->maktuf.fetch_add(fe.maktuf, std::memory_order_relaxed);
                if (fe.arsenal) stats->arsenal.fetch_add(fe.arsenal, std::memory_order_relaxed);
                if (fe.combo_dribble_reset) stats->combo_dribble_reset.fetch_add(fe.combo_dribble_reset, std::memory_order_relaxed);
                if (fe.combo_takeoff_dribble) stats->combo_takeoff_dribble.fetch_add(fe.combo_takeoff_dribble, std::memory_order_relaxed);
                if (fe.combo_takeoff_chain) stats->combo_takeoff_chain.fetch_add(fe.combo_takeoff_chain, std::memory_order_relaxed);
                if (fe.freestyle_goal) stats->freestyle_goal.fetch_add(fe.freestyle_goal, std::memory_order_relaxed);
            }
        }

        if (stats) {
            if (state.goalScored)
                stats->goals.fetch_add(1, std::memory_order_relaxed);
            if (isFinal && !episode_counted) {
                episode_counted = true;
                ScenarioKind sc = arenaMeta ? arenaMeta->scenario : ScenarioKind::Kickoff;
                int stg = arenaMeta ? arenaMeta->stage : 1;
                stats->RecordGameEnd(sc, stg, state.goalScored);
            }
        }

        std::vector<float> final_rewards(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            float opp_sum = 0.0f;
            int opp_cnt = 0;
            for (size_t j = 0; j < n; ++j) {
                if (i != j && state.players[j].team != state.players[i].team) {
                    opp_sum += comp_total[j];
                    opp_cnt++;
                }
            }
            float opp_term = opp_cnt > 0 ? (opp_sum / (float)opp_cnt) : 0.0f;
            final_rewards[i] = raw_total[i] - zs_weight * opp_term;
        }
        return final_rewards;
    }

    std::string GetName() override { return "FreestyleRewardSystem"; }
};

} // namespace Freestyle
