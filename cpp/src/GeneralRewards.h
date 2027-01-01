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
    float touch_quality = 0.0f;
    float boost_pickup = 0.0f;
    float boost_discipline = 0.0f;
    float demo_opponent = 0.0f;
    float bump_opponent = 0.0f;
    float kickoff_speedflip = 0.0f;
    float shadow_positioning = 0.0f;
    float safe_clear_under_pressure = 0.0f;
    float dribble_to_goal = 0.0f;
    float flick_shot = 0.0f;
    float idle_penalty = 0.0f;
};

class GeneralRewards {
public:
    float step_dt;
    int step_count = 0;
    bool kickoff_touched = false;
    Vec prev_ball_vel{0, 0, 0};
    std::unordered_map<uint32_t, float> prev_boost;
    std::unordered_map<uint32_t, bool> prev_demoed;
    std::unordered_map<uint32_t, int> last_dribble_step;
    std::unordered_map<uint32_t, int> last_touch_step;

    explicit GeneralRewards(float dt = 8.0f / 120.0f) : step_dt(dt) {}

    void Reset(const RLGC::GameState& state) {
        step_count = 0;
        kickoff_touched = false;
        prev_ball_vel = state.ball.vel;
        prev_boost.clear();
        prev_demoed.clear();
        last_dribble_step.clear();
        last_touch_step.clear();
        for (const auto& car : state.players) {
            prev_boost[car.carId] = car.boost;
            prev_demoed[car.carId] = car.isDemoed;
            last_touch_step[car.carId] = -999;
        }
    }

    void Compute(
        const RLGC::GameState& state,
        const std::unordered_map<uint32_t, float>& pressure_mults,
        std::unordered_map<uint32_t, GeneralTerms>& outTerms
    ) {
        outTerms.clear();

        const Vec& ball_pos = state.ball.pos;
        const Vec& ball_vel = state.ball.vel;
        float delta_ball_vel = SafeNorm(ball_vel - prev_ball_vel);

        bool in_kickoff = (!kickoff_touched)
            && ((float)step_count * step_dt <= 3.5f)
            && (SafeNorm2D(ball_pos) < 250.0f);

        for (const auto& car : state.players) {
            uint32_t cid = car.carId;
            GeneralTerms r;
            Vec att_goal = AttackGoalPos(car);
            Vec def_goal = OwnGoalPos(car);
            float p_mult = 1.0f;
            auto pit = pressure_mults.find(cid);
            if (pit != pressure_mults.end()) p_mult = pit->second;

            // 1. Goal scored / conceded
            if (state.goalScored) {
                r.goal_scored = TeamScored(state, car.team) ? 1.0f : -1.0f;
            }

            // 2. Velocity ball to goal
            Vec to_att = SafeUnit(att_goal - ball_pos);
            float vel_to_goal = ball_vel.Dot(to_att) / RLGC::CommonValues::BALL_MAX_SPEED;
            r.velocity_ball_to_goal = std::clamp(vel_to_goal, -1.0f, 1.0f);

            // 3. Touch quality (anti-farming cooldown 4 steps)
            if (car.ballTouchedStep) {
                kickoff_touched = true;
                int last_t = -999;
                auto lit = last_touch_step.find(cid);
                if (lit != last_touch_step.end()) last_t = lit->second;
                if ((step_count - last_t) >= 4) {
                    float impulse_score = std::min(1.0f, delta_ball_vel / 1800.0f);
                    float height_score = std::min(1.0f, std::max(0.0f, (ball_pos.z - 93.0f) / 1400.0f));
                    r.touch_quality = 0.35f + 0.65f * impulse_score + 0.50f * height_score;
                    last_touch_step[cid] = step_count;
                }
            }

            // 4. Boost pickup & discipline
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

            // 5. Demos & bumps
            bool was_demoed = prev_demoed.count(cid) ? prev_demoed[cid] : false;
            if ((car.isDemoed && !was_demoed) || car.eventState.demoed)
                r.demo_opponent -= 1.0f;
            if (car.eventState.demo)
                r.demo_opponent += 1.0f;
            else if (car.eventState.bump)
                r.bump_opponent += 1.0f;

            // 6. Kickoff speedflip / fast approach
            if (in_kickoff && !car.isDemoed) {
                Vec to_ball = SafeUnit(ball_pos - car.pos);
                float vel_toward_ball = car.vel.Dot(to_ball);
                if (vel_toward_ball > 900.0f) {
                    r.kickoff_speedflip = vel_toward_ball / RLGC::CommonValues::CAR_MAX_SPEED;
                    if (car.isFlipping || car.isSupersonic)
                        r.kickoff_speedflip *= 1.35f;
                }
                if (car.ballTouchedStep)
                    r.kickoff_speedflip += 1.0f;
            }

            // 7. Shadow defense / positioning
            float my_dist_ball = SafeNorm(car.pos - ball_pos);
            float opp_dist_ball = NearestOpponentDistance(cid, car.team, ball_pos, state);
            if (opp_dist_ball < my_dist_ball && !car.isDemoed) {
                Vec ball_to_own = SafeUnit(def_goal - ball_pos);
                Vec ball_to_car = SafeUnit(car.pos - ball_pos);
                float goal_side = ball_to_own.Dot(ball_to_car);
                if (goal_side > 0.4f && my_dist_ball > 600.0f && my_dist_ball < 2600.0f) {
                    r.shadow_positioning = goal_side * p_mult;
                }
            }

            // 8. Safe clear under pressure
            if (car.ballTouchedStep && p_mult > 1.05f) {
                Vec clear_dir = SafeUnit(att_goal - ball_pos);
                float clear_vel = ball_vel.Dot(clear_dir) / RLGC::CommonValues::BALL_MAX_SPEED;
                if (clear_vel > 0.15f)
                    r.safe_clear_under_pressure = clear_vel * p_mult;
            }

            // 8b. Dribble toward opponent net & flick shot
            if (!car.isDemoed) {
                float dx_b = ball_pos.x - car.pos.x;
                float dy_b = ball_pos.y - car.pos.y;
                float horiz_d = std::sqrt(dx_b * dx_b + dy_b * dy_b);
                float dz_b = ball_pos.z - car.pos.z;
                float rel_vel = SafeNorm(ball_vel - car.vel);
                bool dribbling_now = car.isOnGround
                    && horiz_d < 165.0f
                    && dz_b > 65.0f && dz_b < 235.0f
                    && rel_vel < 500.0f;
                if (dribbling_now) {
                    last_dribble_step[cid] = step_count;
                    Vec to_att = SafeUnit(att_goal - ball_pos);
                    float b_toward = ball_vel.Dot(to_att);
                    if (b_toward > 250.0f) {
                        r.dribble_to_goal = std::min(1.0f, b_toward / RLGC::CommonValues::CAR_MAX_SPEED);
                    }
                }
                auto dit = last_dribble_step.find(cid);
                bool recent_dribble = (dit != last_dribble_step.end()) && ((step_count - dit->second) <= 6);
                if (recent_dribble && car.ballTouchedStep && (car.isFlipping || car.hasFlipped)) {
                    Vec to_att = SafeUnit(att_goal - ball_pos);
                    float delta_goal_v = (ball_vel - prev_ball_vel).Dot(to_att);
                    if (delta_goal_v > 350.0f) {
                        r.flick_shot = std::min(2.0f, delta_goal_v / 1200.0f);
                        last_dribble_step[cid] = -999; // one-shot per flick
                    }
                }
            }

            // 9. Idle penalty
            if (!car.isDemoed && car_speed < 120.0f) {
                r.idle_penalty = 1.0f; // multiplied by negative weight
            }

            outTerms[cid] = r;
        }

        prev_ball_vel = ball_vel;
        for (const auto& car : state.players) {
            prev_boost[car.carId] = car.boost;
            prev_demoed[car.carId] = car.isDemoed;
        }
    }
};

} // namespace Freestyle
