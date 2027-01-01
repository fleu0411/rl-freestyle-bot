#pragma once

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <RLGymCPP/Gamestates/GameState.h>
#include "Helpers.h"

namespace Freestyle {

struct MovementTerms {
    float wave_dash = 0.0f;
    float zap_dash = 0.0f;
    float wall_dash = 0.0f;
    float chain_dash = 0.0f;
    float half_flip = 0.0f;
    float fast_recovery = 0.0f;
    float supersonic_speed = 0.0f;
};

struct MovementEvents {
    int wave_dash = 0;
    int zap_dash = 0;
    int wall_dash = 0;
    int chain_dash = 0;
    int half_flip = 0;
};

class MovementRewards {
public:
    struct CarMoveState {
        bool prev_on_ground = true;
        bool prev_on_wall = false;
        float prev_speed = 0.0f;
        float prev_horiz_speed = 0.0f;
        float prev_vz = 0.0f;
        bool prev_is_flipping = false;
        bool prev_has_flipped = false;
        float prev_z = 17.0f;
        float prev_forward_vel = 0.0f;
        int prev_wheels_contact = 4;
        int air_steps = 0;
        int last_dash_step = -999;
        int dash_chain_count = 0;
        int episode_dash_rewards = 0;
        int landing_step = -999;
        bool nose_down_landing = false;
        int backflip_start_step = -999;
        int last_flip_step = -999;
        bool flip_was_airborne = false;
        float flip_z = 17.0f;
        float flip_vz = 0.0f;
        float flip_speed = 0.0f;
        float flip_horiz = 0.0f;
        bool flip_kind_wall = false;
        Vec flip_up{0, 0, 1};
        Vec prev_forward{1, 0, 0};
        bool has_prev_forward = false;
        Vec prev_up{0, 0, 1};
        float prev_forward_pitch = 0.0f;
        int last_half_flip_step = -999;
        float half_flip_ox = 0.0f;
        float half_flip_oy = 0.0f;
    };

    static constexpr int MAX_DASH_REWARDS_PER_EPISODE = 6;

    float step_dt;
    int step_count = 0;
    std::unordered_map<uint32_t, CarMoveState> cars;

    explicit MovementRewards(float dt = 8.0f / 120.0f) : step_dt(dt) {}

    void Reset(const RLGC::GameState& state) {
        step_count = 0;
        cars.clear();
        for (const auto& car : state.players) {
            float speed = SafeNorm(car.vel);
            float h_speed = SafeNorm2D(car.vel);
            float fwd_vel = car.vel.Dot(car.rotMat.forward);
            bool on_wall = IsOnWall(car);
            bool surface = IsOnArenaSurface(car) || on_wall;

            CarMoveState st;
            st.prev_on_ground = surface;
            st.prev_on_wall = on_wall;
            st.prev_speed = speed;
            st.prev_horiz_speed = h_speed;
            st.prev_vz = car.vel.z;
            st.prev_is_flipping = car.isFlipping;
            st.prev_has_flipped = car.hasFlipped;
            st.prev_z = car.pos.z;
            st.prev_forward_vel = fwd_vel;
            st.prev_forward = car.rotMat.forward;
            st.has_prev_forward = true;
            st.prev_forward_pitch = car.rotMat.forward.z;
            st.prev_up = car.rotMat.up;
            st.air_steps = surface ? 0 : 2;
            st.last_flip_step = car.isFlipping ? 0 : -999;
            st.flip_was_airborne = !surface;
            st.flip_z = car.pos.z;
            st.flip_vz = car.vel.z;
            st.flip_speed = speed;
            st.flip_horiz = h_speed;
            st.flip_kind_wall = on_wall;
            st.flip_up = car.rotMat.up;
            st.prev_wheels_contact = WheelsContactCount(car);
            cars[car.carId] = st;
        }
    }

    void Compute(
        const RLGC::GameState& state,
        std::unordered_map<uint32_t, MovementTerms>& outTerms,
        std::unordered_map<uint32_t, MovementEvents>& outEvents
    ) {
        step_count++;
        outTerms.clear();
        outEvents.clear();

        // A true wave dash cancels the dodge immediately into the floor (within <= 2 steps = 0.133s).
        int wave_dash_max_steps = std::max(1, (int)std::lround(0.14f / step_dt));
        int wall_dash_max_steps = std::max(1, (int)std::lround(0.25f / step_dt));
        int dash_ready_steps = std::max(3, (int)std::lround(0.25f / step_dt));

        for (const auto& car : state.players) {
            uint32_t cid = car.carId;
            auto& st = cars[cid];
            const Vec& vel = car.vel;
            const Vec& pos = car.pos;
            const Vec& fwd = car.rotMat.forward;
            const Vec& up = car.rotMat.up;

            float speed = SafeNorm(vel);
            float horiz_speed = SafeNorm2D(vel);
            float delta_speed = speed - st.prev_speed;
            float delta_horiz = horiz_speed - st.prev_horiz_speed;
            float fwd_vel = vel.Dot(fwd);
            bool on_wall = IsOnWall(car);
            int wheels_contact = WheelsContactCount(car);

            MovementTerms r;
            MovementEvents ev;

            bool surface = IsOnArenaSurface(car) || on_wall;
            bool floor = surface && !on_wall && pos.z < 120.0f && up.z > 0.70f;
            bool just_landed = (!st.prev_on_ground) && surface;
            bool flip_triggered = (car.isFlipping && !st.prev_is_flipping)
                               || (car.hasFlipped && !st.prev_has_flipped);
            bool dashed_this_step = false;

            if (car.isDemoed) {
                st.last_flip_step = -999;
                st.flip_was_airborne = false;
            } else {
                if (flip_triggered) {
                    st.flip_kind_wall = (st.prev_on_wall || on_wall);
                    st.flip_up = st.prev_on_wall ? st.prev_up : up;
                    st.last_flip_step = step_count;
                    // True wave dash starts while already airborne (not a fresh ground jump-flip)
                    st.flip_was_airborne = (!st.prev_on_ground) && (!surface) && (st.air_steps >= 1);
                    st.flip_z = pos.z;
                    st.flip_vz = vel.z;
                    st.flip_speed = st.prev_speed;
                    st.flip_horiz = st.prev_horiz_speed;
                }

                int steps_since_flip = step_count - st.last_flip_step;
                bool dash_ready = (step_count - st.last_dash_step) >= dash_ready_steps;
                bool clean = (!car.ballTouchedStep) && (!car.eventState.bump) && (!car.eventState.bumped);
                Vec horiz_dir = SafeUnit(Vec(vel.x, vel.y, 0.0f));
                bool forward_aligned = fwd.Dot(horiz_dir) > 0.65f;
                bool wall_aligned = fwd.Dot(SafeUnit(vel)) > 0.65f;

                if (dash_ready && clean && st.last_flip_step > 0) {
                    // 1. Genuine Wave Dash:
                    //    - Car was genuinely airborne before dodging (not a normal ground flip/speedflip)
                    //    - Dodged while descending/level close to the floor (flip_vz <= 60, flip_z <= 115)
                    //    - Landed cleanly on floor within 1-2 steps of dodging (flip canceled into ground)
                    //    - Produced a real horizontal speed burst
                    if (just_landed
                        && floor
                        && st.flip_was_airborne
                        && steps_since_flip >= 1
                        && steps_since_flip <= wave_dash_max_steps
                        && st.flip_vz <= 60.0f
                        && st.flip_z <= 115.0f
                        && up.z > 0.78f
                        && forward_aligned
                        && delta_horiz > 260.0f
                        && (horiz_speed - st.flip_horiz) > 220.0f) {
                        dashed_this_step = true;
                        ev.wave_dash = 1;
                        if (st.episode_dash_rewards < MAX_DASH_REWARDS_PER_EPISODE) {
                            r.wave_dash = std::min(1.5f, delta_horiz / 500.0f);
                            st.episode_dash_rewards++;
                        }
                    }
                    // 2. Genuine Wall Dash:
                    //    - Car is actively on a vertical wall (pos.z > 200) and stayed on wall
                    //    - Rapid dodge on wall producing clear speed burst
                    else if (on_wall
                             && st.flip_kind_wall
                             && pos.z > 200.0f
                             && steps_since_flip >= 1
                             && steps_since_flip <= wall_dash_max_steps
                             && wall_aligned
                             && up.Dot(st.flip_up) > 0.75f
                             && delta_speed > 240.0f
                             && (speed - st.flip_speed) > 200.0f
                             && speed > 900.0f) {
                        dashed_this_step = true;
                        ev.wall_dash = 1;
                        if (st.episode_dash_rewards < MAX_DASH_REWARDS_PER_EPISODE) {
                            r.wall_dash = std::min(1.5f, delta_speed / 450.0f);
                            st.episode_dash_rewards++;
                        }
                    }
                }

                // 3. Chain Dash (only from genuine wave_dash or wall_dash)
                if (dashed_this_step) {
                    st.last_flip_step = -999;
                    st.flip_was_airborne = false;
                    float dt_since_dash = (float)(step_count - st.last_dash_step) * step_dt;
                    if (dt_since_dash > 0.15f && dt_since_dash <= 1.25f) {
                        st.dash_chain_count = std::min(4, st.dash_chain_count + 1);
                        ev.chain_dash = 1;
                        if (st.episode_dash_rewards <= MAX_DASH_REWARDS_PER_EPISODE) {
                            r.chain_dash = (float)st.dash_chain_count * 0.50f;
                        }
                    } else {
                        st.dash_chain_count = 1;
                    }
                    st.last_dash_step = step_count;
                }

                // 4. Half Flip
                bool is_backflip = car.flipRelTorque.y < -0.5f;
                if (st.prev_forward_vel < -350.0f && flip_triggered && is_backflip && st.has_prev_forward) {
                    st.backflip_start_step = step_count;
                    st.half_flip_ox = st.prev_forward.x;
                    st.half_flip_oy = st.prev_forward.y;
                }
                if (st.backflip_start_step > 0) {
                    float dt_hf = (float)(step_count - st.backflip_start_step) * step_dt;
                    if (dt_hf > 1.25f) {
                        st.backflip_start_step = -999;
                    } else if (floor && up.z > 0.75f && fwd_vel > 550.0f) {
                        float dot2 = fwd.x * st.half_flip_ox + fwd.y * st.half_flip_oy;
                        if (dot2 < -0.5f && (step_count - st.last_half_flip_step) > 15) {
                            r.half_flip = 1.0f;
                            ev.half_flip = 1;
                            st.last_half_flip_step = step_count;
                        }
                        st.backflip_start_step = -999;
                    }
                }

                // 5. Fast Recovery (only after genuine aerials >= 8 air steps ~0.53s, never normal ground flips)
                if (just_landed && st.air_steps >= 8) {
                    Vec vel_dir = SafeUnit(vel);
                    float align = fwd.Dot(vel_dir);
                    if (align > 0.65f && speed > 650.0f) {
                        r.fast_recovery = align * std::min(1.0f, speed / RLGC::CommonValues::CAR_MAX_SPEED);
                    } else if (align < 0.1f && speed > 500.0f) {
                        r.fast_recovery = -0.25f;
                    }
                }

                // 6. Supersonic speed (only when clearly aligned toward the ball)
                if (speed > 1300.0f) {
                    Vec to_ball = SafeUnit(state.ball.pos - pos);
                    float play_align = std::max(0.0f, SafeUnit(vel).Dot(to_ball));
                    if (play_align > 0.55f) {
                        float speed_frac = std::clamp(
                            (speed - 1300.0f) / (RLGC::CommonValues::CAR_MAX_SPEED - 1300.0f),
                            0.0f, 1.0f
                        );
                        r.supersonic_speed = speed_frac * play_align;
                    }
                }
            }

            if (surface) st.air_steps = 0;
            else st.air_steps += 1;

            st.prev_on_ground = surface;
            st.prev_forward = fwd;
            st.has_prev_forward = true;
            st.prev_forward_pitch = fwd.z;
            st.prev_up = up;
            st.prev_on_wall = on_wall;
            st.prev_speed = speed;
            st.prev_horiz_speed = horiz_speed;
            st.prev_vz = vel.z;
            st.prev_is_flipping = car.isFlipping;
            st.prev_has_flipped = car.hasFlipped;
            st.prev_z = pos.z;
            st.prev_forward_vel = fwd_vel;
            st.prev_wheels_contact = wheels_contact;

            outTerms[cid] = r;
            outEvents[cid] = ev;
        }
    }
};

} // namespace Freestyle
