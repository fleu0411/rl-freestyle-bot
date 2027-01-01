#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <RLGymCPP/Gamestates/GameState.h>
#include "Config.h"
#include "Helpers.h"
#include "WallTakeoffDetector.h"

namespace Freestyle {

struct FreestyleTerms {
    float wall_takeoff = 0.0f;
    float wall_takeoff_air_touch = 0.0f;
    float empty_wall_jump = 0.0f;
    float air_touch = 0.0f;
    float air_dribble = 0.0f;
    float flip_reset = 0.0f;
    float multi_reset_bonus = 0.0f;
    float flip_after_reset = 0.0f;
    float musty_flick = 0.0f;
    float maktuf_reset = 0.0f;
    float arsenal_reset = 0.0f;
    float combo_dribble_reset = 0.0f;
    float combo_takeoff_dribble = 0.0f;
    float combo_takeoff_chain = 0.0f;
    float freestyle_goal_bonus = 0.0f;
};

struct FreestyleEvents {
    int wall_takeoff = 0;
    int wall_takeoff_air_touch = 0;
    int empty_wall_jump = 0;
    int air_touch = 0;
    int flip_reset = 0;
    int multi_reset = 0;
    int musty = 0;
    int maktuf = 0;
    int arsenal = 0;
    int combo_dribble_reset = 0;
    int combo_takeoff_dribble = 0;
    int combo_takeoff_chain = 0;
    int freestyle_goal = 0;
};

class FreestyleRewards {
public:
    struct CarFreestyleState {
        bool prev_on_ground = true;
        bool prev_on_wall = false;
        bool prev_has_flip = true;
        bool prev_is_flipping = false;
        int prev_air_steps = 0;
        int last_air_touch_step = -999;
        int air_dribble_steps = 0;
        int possession_resets = 0;
        int last_reset_step = -999;
        bool pending_reset_flip_use = false;
        int last_freestyle_step = -999;
        int last_freestyle_resets = 0;
        int last_musty_step = -999;
        int last_own_touch_step = -999;
        bool prev_touch = false;
        int dribble_paid_steps = 0;

        // Combo tracking per airborne possession
        int combo_touch_step = -999;
        int combo_dribble_steps = 0;
        int combo_sustained_step = -999;
        int combo_takeoff_step = -999;
        bool combo_chain_touched = false;
        int combo_chain_dribble_steps = 0;
        bool combo_chain_ready = false;
        std::unordered_set<std::string> paid_combos;
        std::unordered_map<std::string, int> last_combo_steps;
    };

    float step_dt;
    WallTakeoffDetector wall;
    int step_count = 0;
    Vec prev_ball_vel{0, 0, 0};
    std::unordered_map<uint32_t, CarFreestyleState> cars;

    explicit FreestyleRewards(float dt = 8.0f / 120.0f, const WallTakeoffConfig& wall_cfg = {})
        : step_dt(dt), wall(dt, wall_cfg) {}

    static void ClearComboPossession(CarFreestyleState& st) {
        st.combo_touch_step = -999;
        st.combo_dribble_steps = 0;
        st.combo_sustained_step = -999;
        st.combo_takeoff_step = -999;
        st.combo_chain_touched = false;
        st.combo_chain_dribble_steps = 0;
        st.combo_chain_ready = false;
        st.paid_combos.clear();
    }

    void Reset(const RLGC::GameState& state) {
        wall.Reset(state);
        step_count = 0;
        prev_ball_vel = state.ball.vel;
        cars.clear();
        for (const auto& car : state.players) {
            CarFreestyleState st;
            st.prev_on_ground = IsOnArenaSurface(car);
            st.prev_on_wall = IsOnWall(car);
            st.prev_has_flip = HasFlipNow(car);
            st.prev_is_flipping = car.isFlipping;
            cars[car.carId] = st;
        }
    }

    void Compute(
        const RLGC::GameState& state,
        const std::unordered_map<uint32_t, float>& freestyle_mults,
        std::unordered_map<uint32_t, FreestyleTerms>& outTerms,
        std::unordered_map<uint32_t, FreestyleEvents>& outEvents
    ) {
        step_count++;
        std::unordered_map<uint32_t, WallRewardTerms> wall_terms;
        std::unordered_map<uint32_t, WallRewardEvents> wall_events;
        wall.Compute(state, freestyle_mults, wall_terms, wall_events);

        const Vec& ball_pos = state.ball.pos;
        const Vec& ball_vel = state.ball.vel;
        float delta_ball_vel = SafeNorm(ball_vel - prev_ball_vel);

        outTerms.clear();
        outEvents.clear();

        for (const auto& car : state.players) {
            uint32_t cid = car.carId;
            auto& st = cars[cid];
            const Vec& pos = car.pos;
            const Vec& vel = car.vel;
            const Vec& fwd = car.rotMat.forward;
            const Vec& up = car.rotMat.up;
            Vec att_goal = AttackGoalPos(car);

            float fs_mult = 1.0f;
            auto mit = freestyle_mults.find(cid);
            if (mit != freestyle_mults.end()) fs_mult = mit->second;

            Vec car_to_ball = ball_pos - pos;
            float dist_to_ball = SafeNorm(car_to_ball);
            Vec to_goal = SafeUnit(att_goal - ball_pos);
            float ball_vel_to_goal = ball_vel.Dot(to_goal) / RLGC::CommonValues::BALL_MAX_SPEED;

            bool on_wall = IsOnWall(car);
            bool on_surface = IsOnArenaSurface(car);
            bool airborne = !on_surface;
            bool has_flip_now = HasFlipNow(car);

            FreestyleTerms r;
            FreestyleEvents ev;
            bool is_dribbling = false;
            bool is_flip_reset = false;

            if (on_surface) {
                st.air_dribble_steps = 0;
                st.dribble_paid_steps = 0;
                st.last_own_touch_step = -999;
                st.possession_resets = 0;
                st.pending_reset_flip_use = false;
                st.prev_air_steps = 0;
            } else {
                st.prev_air_steps += 1;
            }

            if (!car.isDemoed) {
                // 1. Wall Takeoff
                auto& wt = wall_terms[cid];
                auto& we = wall_events[cid];
                r.wall_takeoff = wt.wall_takeoff;
                r.wall_takeoff_air_touch = wt.wall_takeoff_air_touch;
                r.empty_wall_jump = wt.empty_wall_jump;
                ev.wall_takeoff = we.wall_takeoff;
                ev.wall_takeoff_air_touch = we.wall_takeoff_air_touch;
                ev.empty_wall_jump = we.empty_wall_jump;
                if (ev.wall_takeoff || ev.wall_takeoff_air_touch)
                    st.last_freestyle_step = step_count;

                bool opponent_touch = false;
                for (const auto& o : state.players) {
                    if (o.carId != cid && o.team != car.team && o.ballTouchedStep) {
                        opponent_touch = true;
                        break;
                    }
                }
                bool touched = car.ballTouchedStep && dist_to_ball < 280.0f;
                if (touched && airborne)
                    st.last_own_touch_step = step_count;
                else if (opponent_touch)
                    st.last_own_touch_step = -999;

                // 2. Air Touch
                if (airborne
                    && touched
                    && !opponent_touch
                    && st.prev_air_steps >= 3
                    && !st.prev_touch
                    && pos.z > 220.0f
                    && ball_pos.z > 260.0f
                    && SafeNorm(ball_vel - vel) < 1800.0f
                    && (step_count - st.last_air_touch_step) >= 5) {
                    float height_bonus = std::min(1.0f, ball_pos.z / 1200.0f);
                    float goal_bonus = std::max(0.0f, ball_vel_to_goal);
                    r.air_touch = (0.5f + 0.5f * height_bonus + 0.4f * goal_bonus) * fs_mult;
                    st.last_air_touch_step = step_count;
                    st.last_freestyle_step = step_count;
                    ev.air_touch = 1;
                }

                // 3. Sustained Air Dribble
                if (airborne
                    && ((float)(step_count - st.last_own_touch_step) * step_dt <= 1.2f)
                    && pos.z > 250.0f
                    && ball_pos.z > 280.0f
                    && dist_to_ball < 360.0f
                    && pos.z <= ball_pos.z + 75.0f
                    && SafeNorm(ball_vel - vel) < 900.0f
                    && (ball_vel_to_goal > 0.05f || ball_vel.z > 50.0f)) {
                    st.air_dribble_steps = std::min(45, st.air_dribble_steps + 1);
                    float carry_scale = std::min(1.0f, (float)st.air_dribble_steps / 12.0f);
                    float proximity = 1.0f - (dist_to_ball / 360.0f);
                    if (st.dribble_paid_steps < 45) {
                        r.air_dribble = (0.4f + 0.6f * carry_scale) * (0.5f + 0.5f * proximity) * fs_mult;
                        st.dribble_paid_steps += 1;
                    }
                    if (st.air_dribble_steps >= 6)
                        st.last_freestyle_step = step_count;
                    is_dribbling = true;
                } else {
                    st.air_dribble_steps = std::max(0, st.air_dribble_steps - 2);
                }

                // 4. Flip Reset + Multi-Reset + Maktuf + Arsenal
                bool regained_flip = (!st.prev_has_flip) && has_flip_now;
                is_flip_reset = airborne
                    && !st.prev_on_ground
                    && pos.z > 220.0f
                    && ball_pos.z > 250.0f
                    && touched
                    && !opponent_touch
                    && dist_to_ball < 240.0f
                    && regained_flip
                    && !car.hasJumped
                    && !car.isFlipping
                    && (step_count - st.last_reset_step) >= 8;

                if (is_flip_reset) {
                    st.possession_resets = std::min(5, st.possession_resets + 1);
                    st.last_reset_step = step_count;
                    st.pending_reset_flip_use = true;
                    st.last_freestyle_step = step_count;
                    st.last_freestyle_resets = std::max(st.last_freestyle_resets, st.possession_resets);

                    r.flip_reset = 1.0f * fs_mult;
                    ev.flip_reset = 1;

                    if (st.possession_resets >= 2) {
                        r.multi_reset_bonus = (float)(st.possession_resets - 1) * fs_mult;
                        ev.multi_reset = 1;
                    }

                    float lift = ball_vel.z - prev_ball_vel.z;
                    float under_ball = ball_pos.z - pos.z;
                    if (up.z < -0.60f && under_ball > 60.0f && ball_vel.z > 220.0f && lift > 120.0f) {
                        r.maktuf_reset = 1.0f * fs_mult;
                        ev.maktuf = 1;
                    } else if (fwd.z < -0.60f && under_ball > 60.0f && ball_vel.z > 200.0f && lift > 120.0f) {
                        r.arsenal_reset = 1.0f * fs_mult;
                        ev.arsenal = 1;
                    }
                }

                // 5. Flip-After-Reset Usage
                if (st.pending_reset_flip_use) {
                    float dt_reset = (float)(step_count - st.last_reset_step) * step_dt;
                    if (dt_reset > 2.2f) {
                        st.pending_reset_flip_use = false;
                    } else if (airborne && car.isFlipping && touched && !opponent_touch && delta_ball_vel > 220.0f) {
                        float power = std::min(1.5f, delta_ball_vel / 800.0f);
                        float goal_align = std::max(0.2f, 0.5f + 0.5f * ball_vel_to_goal);
                        r.flip_after_reset = power * goal_align * fs_mult;
                        st.pending_reset_flip_use = false;
                        st.last_freestyle_step = step_count;
                    }
                }

                // 6. Musty Flick
                bool backflip = (car.flipRelTorque.y < -0.5f)
                             && (std::fabs(car.flipRelTorque.y) > std::fabs(car.flipRelTorque.x));
                float goal_gain = (ball_vel - prev_ball_vel).Dot(to_goal);
                Vec to_att_u = SafeUnit(att_goal - pos);
                bool behind_ball = (car_to_ball.x * to_att_u.x + car_to_ball.y * to_att_u.y) > 30.0f;
                bool tilted = (up.z < 0.25f) || (fwd.z < -0.25f);
                if (airborne
                    && car.isFlipping
                    && backflip
                    && tilted
                    && touched
                    && !opponent_touch
                    && (step_count - st.last_musty_step) >= 15
                    && (ball_pos.z - pos.z) >= 35.0f
                    && ball_pos.z > 140.0f
                    && behind_ball
                    && delta_ball_vel > 380.0f
                    && goal_gain > 300.0f
                    && ball_vel.z > -50.0f
                    && ball_vel_to_goal > 0.15f) {
                    r.musty_flick = std::min(1.5f, delta_ball_vel / 900.0f) * fs_mult;
                    st.last_musty_step = step_count;
                    st.last_freestyle_step = step_count;
                    ev.musty = 1;
                }

                // Combos: each pays once per airborne possession (3s cooldown)
                int now = step_count;
                if (on_surface || opponent_touch) {
                    ClearComboPossession(st);
                } else {
                    bool own_touch = touched && airborne;

                    auto pay_combo = [&](const std::string& name, float& termRef, int& evRef) -> bool {
                        if (st.paid_combos.count(name)) return false;
                        int last = -999;
                        auto it = st.last_combo_steps.find(name);
                        if (it != st.last_combo_steps.end()) last = it->second;
                        if ((float)(now - last) * step_dt + 1e-6f < 3.0f) return false;
                        st.paid_combos.insert(name);
                        st.last_combo_steps[name] = now;
                        termRef = fs_mult;
                        evRef = 1;
                        return true;
                    };

                    bool had_own_touch = (st.combo_touch_step >= 0)
                        && ((float)(now - st.combo_touch_step) * step_dt <= 1.2f);

                    if (is_dribbling && had_own_touch) {
                        if (!is_flip_reset)
                            st.combo_dribble_steps = std::min(45, st.combo_dribble_steps + 1);
                    } else if (!is_dribbling) {
                        st.combo_dribble_steps = std::max(0, st.combo_dribble_steps - 2);
                    }

                    if (is_dribbling && had_own_touch && st.combo_dribble_steps >= 6 && st.air_dribble_steps >= 6) {
                        st.combo_sustained_step = now;
                    }

                    if (ev.wall_takeoff && airborne) {
                        st.combo_takeoff_step = now;
                        st.combo_chain_touched = false;
                        st.combo_chain_dribble_steps = 0;
                        st.combo_chain_ready = false;
                    }

                    if (st.combo_takeoff_step >= 0) {
                        if ((float)(now - st.combo_takeoff_step) * step_dt > 5.0f) {
                            st.combo_takeoff_step = -999;
                            st.combo_chain_touched = false;
                            st.combo_chain_dribble_steps = 0;
                            st.combo_chain_ready = false;
                        } else if (now > st.combo_takeoff_step) {
                            if (is_dribbling && st.combo_chain_touched && !is_flip_reset)
                                st.combo_chain_dribble_steps += 1;
                            else if (!is_dribbling)
                                st.combo_chain_dribble_steps = 0;
                            if (st.combo_chain_dribble_steps >= 6 && !st.combo_chain_ready) {
                                st.combo_chain_ready = true;
                                pay_combo("combo_takeoff_dribble", r.combo_takeoff_dribble, ev.combo_takeoff_dribble);
                            }
                            if (own_touch && !is_flip_reset)
                                st.combo_chain_touched = true;
                        }
                    }

                    if (is_flip_reset && own_touch && had_own_touch) {
                        if (st.combo_sustained_step >= 0
                            && ((float)(now - st.combo_sustained_step) * step_dt <= 1.0f + 1e-6f)) {
                            pay_combo("combo_dribble_reset", r.combo_dribble_reset, ev.combo_dribble_reset);
                        }
                        if (st.combo_takeoff_step >= 0
                            && st.combo_chain_ready
                            && st.combo_chain_touched
                            && now > st.combo_takeoff_step) {
                            pay_combo("combo_takeoff_chain", r.combo_takeoff_chain, ev.combo_takeoff_chain);
                        }
                        st.combo_sustained_step = -999;
                        st.combo_dribble_steps = 0;
                        st.combo_chain_ready = false;
                        st.combo_chain_dribble_steps = 0;
                        st.combo_takeoff_step = -999;
                    }

                    if (own_touch)
                        st.combo_touch_step = now;
                }

                // 7. Freestyle Goal Bonus (scoring within 4.5s of a freestyle play)
                if (state.goalScored && TeamScored(state, car.team)) {
                    float dt_fs = (float)(step_count - st.last_freestyle_step) * step_dt;
                    if (dt_fs <= 4.5f) {
                        float bonus_scale = 1.0f + 0.5f * (float)std::min(3, st.last_freestyle_resets);
                        r.freestyle_goal_bonus = bonus_scale;
                        ev.freestyle_goal = 1;
                    }
                }
            }

            if (car.isDemoed || state.goalScored)
                ClearComboPossession(st);

            st.prev_on_ground = on_surface;
            st.prev_touch = car.ballTouchedStep;
            st.prev_on_wall = on_wall;
            st.prev_has_flip = has_flip_now;
            st.prev_is_flipping = car.isFlipping;

            outTerms[cid] = r;
            outEvents[cid] = ev;
        }

        prev_ball_vel = ball_vel;
    }
};

} // namespace Freestyle
