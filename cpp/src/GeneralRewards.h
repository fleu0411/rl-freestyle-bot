#pragma once

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <RLGymCPP/Gamestates/GameState.h>
#include "Helpers.h"

namespace Freestyle {

struct GeneralTerms {
    float goal_scored = 0.0f;
    float velocity_ball_to_goal = 0.0f;
    float velocity_player_to_ball = 0.0f;
    float touch_quality = 0.0f;
    float ground_dribble = 0.0f;
    float flick = 0.0f;
    float save_or_clear = 0.0f;
    float boost_pickup = 0.0f;
    float boost_discipline = 0.0f;
    float demo_opponent = 0.0f;
    float bump_opponent = 0.0f;
    float kickoff_speedflip = 0.0f;
    float shadow_positioning = 0.0f;
    float safe_clear_under_pressure = 0.0f;
    float idle_penalty = 0.0f;
};

struct GeneralEvents {
    int ball_touch = 0;
    int ground_dribble = 0;
    int flick = 0;
    int save_or_clear = 0;
};

class GeneralRewards {
public:
    float step_dt;
    int step_count = 0;
    bool kickoff_touched = false;
    Vec prev_ball_vel{0, 0, 0};
    std::unordered_map<uint32_t, float> prev_boost;
    std::unordered_map<uint32_t, bool> prev_demoed;
    std::unordered_map<uint32_t, int> last_touch_step;
    std::unordered_map<uint32_t, int> last_dribble_step;
    std::unordered_map<uint32_t, int> dribble_streak;
    std::unordered_map<uint32_t, int> last_flick_step;
    std::unordered_map<uint32_t, int> last_save_step;

    explicit GeneralRewards(float dt = 8.0f / 120.0f) : step_dt(dt) {}

    void Reset(const RLGC::GameState& state) {
        step_count = 0;
        kickoff_touched = false;
        prev_ball_vel = state.ball.vel;
        prev_boost.clear();
        prev_demoed.clear();
        last_touch_step.clear();
        last_dribble_step.clear();
        dribble_streak.clear();
        last_flick_step.clear();
        last_save_step.clear();
        for (const auto& car : state.players) {
            prev_boost[car.carId] = car.boost;
            prev_demoed[car.carId] = car.isDemoed;
            last_touch_step[car.carId] = -999;
            last_dribble_step[car.carId] = -999;
            dribble_streak[car.carId] = 0;
            last_flick_step[car.carId] = -999;
            last_save_step[car.carId] = -999;
        }
    }

    void Compute(
        const RLGC::GameState& state,
        const std::unordered_map<uint32_t, float>& pressure_mults,
        std::unordered_map<uint32_t, GeneralTerms>& outTerms,
        std::unordered_map<uint32_t, GeneralEvents>* outEvents = nullptr
    ) {
        step_count++;
        outTerms.clear();
        if (outEvents) outEvents->clear();

        const Vec& ball_pos = state.ball.pos;
        const Vec& ball_vel = state.ball.vel;
        float delta_ball_vel = SafeNorm(ball_vel - prev_ball_vel);

        bool in_kickoff = (!kickoff_touched)
            && ((float)step_count * step_dt <= 3.5f)
            && (SafeNorm2D(ball_pos) < 250.0f);

        int flick_window_steps = std::max(3, (int)std::lround(0.35f / step_dt));

        for (const auto& car : state.players) {
            uint32_t cid = car.carId;
            GeneralTerms r;
            GeneralEvents ev;
            Vec att_goal = AttackGoalPos(car);
            Vec def_goal = OwnGoalPos(car);
            float p_mult = 1.0f;
            auto pit = pressure_mults.find(cid);
            if (pit != pressure_mults.end()) p_mult = pit->second;

            float my_dist_ball = SafeNorm(car.pos - ball_pos);
            float opp_dist_ball = NearestOpponentDistance(cid, car.team, ball_pos, state);
            Vec to_att = SafeUnit(att_goal - ball_pos);
            Vec to_own = SafeUnit(def_goal - ball_pos);
            float vel_to_goal = ball_vel.Dot(to_att) / RLGC::CommonValues::BALL_MAX_SPEED;
            float ball_heading_own = prev_ball_vel.Dot(to_own);

            // 1. Goal scored / conceded
            if (state.goalScored) {
                r.goal_scored = TeamScored(state, car.team) ? 1.0f : -1.0f;
            }

            // 2. Velocity ball to goal
            r.velocity_ball_to_goal = std::clamp(vel_to_goal, -1.0f, 1.0f);

            // 3. Velocity player to ball (core 1v1 ball engagement; gently tapered when shadowing on defense)
            if (!car.isDemoed) {
                Vec to_ball = SafeUnit(ball_pos - car.pos);
                float v_to_ball = car.vel.Dot(to_ball) / RLGC::CommonValues::CAR_MAX_SPEED;
                bool opp_has_ball_heading_own = (opp_dist_ball + 250.0f < my_dist_ball) && (ball_heading_own > 200.0f);
                if (opp_has_ball_heading_own) {
                    // Don't penalize rotating back goal-side on defense
                    r.velocity_player_to_ball = std::max(0.0f, v_to_ball) * 0.35f;
                } else {
                    // Reward moving toward ball; small negative if actively driving away when it's yours/contested
                    r.velocity_player_to_ball = std::clamp(v_to_ball, -0.35f, 1.0f);
                }
            }

            // 4. Touch quality (strong impulse + goal direction + height, 3-step cooldown)
            if (car.ballTouchedStep) {
                kickoff_touched = true;
                ev.ball_touch = 1;
                int last_t = -999;
                auto lit = last_touch_step.find(cid);
                if (lit != last_touch_step.end()) last_t = lit->second;
                if ((step_count - last_t) >= 3) {
                    float impulse_score = std::min(1.0f, delta_ball_vel / 1600.0f);
                    float goal_dir_bonus = std::max(0.0f, vel_to_goal);
                    float height_score = std::min(1.0f, std::max(0.0f, (ball_pos.z - 93.0f) / 1400.0f));
                    r.touch_quality = 0.45f + 0.65f * impulse_score + 0.45f * goal_dir_bonus + 0.35f * height_score;
                    last_touch_step[cid] = step_count;
                }

                // 4b. Save / Defensive Clear: touching a threatening ball in defensive third to redirect away from own net
                float ball_dist_own = SafeNorm(ball_pos - def_goal);
                float post_heading_own = ball_vel.Dot(to_own);
                int last_sv = last_save_step.count(cid) ? last_save_step[cid] : -999;
                if (ball_dist_own < 3000.0f
                    && ball_heading_own > 250.0f
                    && post_heading_own < ball_heading_own - 350.0f
                    && (step_count - last_sv) >= 8) {
                    float redirect = std::min(1.5f, (ball_heading_own - post_heading_own) / 1200.0f);
                    float urgency = (ball_dist_own < 1600.0f) ? 1.35f : 1.0f;
                    r.save_or_clear = redirect * urgency;
                    ev.save_or_clear = 1;
                    last_save_step[cid] = step_count;
                }
            }

            // 5. Ground Dribble (ball carried on/near car roof while moving toward opponent goal)
            bool on_floor = IsOnArenaSurface(car) && !IsOnWall(car) && car.pos.z < 65.0f && car.rotMat.up.z > 0.80f;
            float dist_2d = SafeNorm2D(ball_pos - car.pos);
            float rel_speed = SafeNorm(ball_vel - car.vel);
            bool ball_on_car = (!car.isDemoed)
                && on_floor
                && dist_2d < 165.0f
                && ball_pos.z >= 105.0f && ball_pos.z <= 235.0f
                && rel_speed < 480.0f;
            if (ball_on_car) {
                dribble_streak[cid] = dribble_streak[cid] + 1;
                last_dribble_step[cid] = step_count;
                float fwd_progress = ball_vel.Dot(to_att);
                if (fwd_progress > 150.0f) {
                    float prog_scale = std::clamp(fwd_progress / 1400.0f, 0.0f, 1.0f);
                    float control_scale = std::clamp(1.0f - (dist_2d / 180.0f), 0.25f, 1.0f);
                    // Scale slightly with distance progress toward opponent's goal
                    float field_prog = std::clamp(1.0f - SafeNorm2D(att_goal - ball_pos) / 9000.0f, 0.15f, 1.0f);
                    r.ground_dribble = (0.35f + 0.65f * prog_scale) * control_scale * (0.6f + 0.4f * field_prog);
                    ev.ground_dribble = 1;
                }
            } else {
                dribble_streak[cid] = 0;
            }

            // 6. Flick (dodge while/right after dribbling ball on roof, launching ball with big velocity jump)
            int last_drib = last_dribble_step.count(cid) ? last_dribble_step[cid] : -999;
            int last_flk = last_flick_step.count(cid) ? last_flick_step[cid] : -999;
            bool recent_dribble = (step_count - last_drib) <= flick_window_steps;
            bool is_dodging = car.isFlipping || car.hasFlipped;
            if (!car.isDemoed
                && recent_dribble
                && is_dodging
                && car.ballTouchedStep
                && delta_ball_vel > 450.0f
                && ball_vel.z > 140.0f
                && (step_count - last_flk) >= 10) {
                float power = std::min(1.5f, delta_ball_vel / 1100.0f);
                float shot_bonus = (vel_to_goal > 0.20f) ? (1.0f + std::min(1.0f, vel_to_goal * 1.4f)) : 0.7f;
                r.flick = power * shot_bonus;
                ev.flick = 1;
                last_flick_step[cid] = step_count;
                last_dribble_step[cid] = -999;
            }

            // 7. Boost pickup & discipline
            float prev_b = car.boost;
            auto bit = prev_boost.find(cid);
            if (bit != prev_boost.end()) prev_b = bit->second;
            float curr_b = car.boost;
            if ((curr_b - prev_b) > 1.0f) {
                float bp = std::sqrt(std::max(curr_b, 0.0f) / 100.0f) - std::sqrt(std::max(prev_b, 0.0f) / 100.0f);
                r.boost_pickup = std::max(0.0f, bp);
            }
            float car_speed = SafeNorm(car.vel);
            float discipline = std::sqrt(std::max(curr_b, 0.0f) / 100.0f) * 0.5f;
            bool is_boosting = car.lastControls.boost > 0.5f && curr_b > 0.0f;
            if (is_boosting && car.isSupersonic && car.isOnGround)
                discipline -= 0.5f;
            r.boost_discipline = discipline;

            // 8. Demos & bumps
            bool was_demoed = prev_demoed.count(cid) ? prev_demoed[cid] : false;
            if ((car.isDemoed && !was_demoed) || car.eventState.demoed)
                r.demo_opponent -= 1.0f;
            if (car.eventState.demo)
                r.demo_opponent += 1.0f;
            else if (car.eventState.bump)
                r.bump_opponent += 1.0f;

            // 9. Kickoff speedflip / fast approach
            if (in_kickoff && !car.isDemoed) {
                Vec to_ball = SafeUnit(ball_pos - car.pos);
                float vel_toward_ball = car.vel.Dot(to_ball);
                if (vel_toward_ball > 900.0f) {
                    r.kickoff_speedflip = vel_toward_ball / RLGC::CommonValues::CAR_MAX_SPEED;
                    if (car.isFlipping || car.isSupersonic)
                        r.kickoff_speedflip *= 1.25f;
                }
                if (car.ballTouchedStep)
                    r.kickoff_speedflip += 1.0f;
            }

            // 10. Shadow defense / goal-side positioning (when opponent closer OR ball heading toward own goal)
            if ((opp_dist_ball < my_dist_ball || ball_heading_own > 250.0f) && !car.isDemoed) {
                Vec ball_to_own = SafeUnit(def_goal - ball_pos);
                Vec ball_to_car = SafeUnit(car.pos - ball_pos);
                float goal_side = ball_to_own.Dot(ball_to_car);
                if (goal_side > 0.4f && my_dist_ball > 500.0f && my_dist_ball < 2800.0f) {
                    float threat_boost = (ball_heading_own > 250.0f) ? 1.35f : 1.0f;
                    r.shadow_positioning = goal_side * p_mult * threat_boost;
                }
            }

            // 11. Safe clear under pressure
            if (car.ballTouchedStep && p_mult > 1.05f) {
                float clear_vel = ball_vel.Dot(to_att) / RLGC::CommonValues::BALL_MAX_SPEED;
                if (clear_vel > 0.15f)
                    r.safe_clear_under_pressure = clear_vel * p_mult;
            }

            // 12. Idle penalty
            if (!car.isDemoed && car_speed < 120.0f) {
                r.idle_penalty = 1.0f; // multiplied by negative weight
            }

            outTerms[cid] = r;
            if (outEvents) (*outEvents)[cid] = ev;
        }

        prev_ball_vel = ball_vel;
        for (const auto& car : state.players) {
            prev_boost[car.carId] = car.boost;
            prev_demoed[car.carId] = car.isDemoed;
        }
    }
};

} // namespace Freestyle
