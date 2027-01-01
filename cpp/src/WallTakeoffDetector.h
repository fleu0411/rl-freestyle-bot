#pragma once

#include <cmath>
#include <unordered_map>
#include <RLGymCPP/Gamestates/GameState.h>
#include "Config.h"
#include "Helpers.h"

namespace Freestyle {

struct WallRewardTerms {
    float wall_takeoff = 0.0f;
    float wall_takeoff_air_touch = 0.0f;
    float empty_wall_jump = 0.0f;
};

struct WallRewardEvents {
    int wall_takeoff = 0;
    int wall_takeoff_air_touch = 0;
    int empty_wall_jump = 0;
};

class WallTakeoffDetector {
public:
    struct Candidate {
        bool active = false;
        int touch = 0;
        bool has_jump = false;
        int jump = 0;
        bool left_wall = false;
        int follow = 0;
        bool air_touch = false;
        bool jump_touch = false;
    };

    struct Bonus {
        bool active = false;
        int paid = 0;
    };

    struct EmptyJump {
        bool active = false;
        int start = 0;
    };

    struct CarWallState {
        bool prev_wall = false;
        Vec normal{0, 0, 0};
        float wall_limit = 0.0f;
        float last_wall_z = 0.0f;
        Candidate candidate;
        Bonus bonus;
        EmptyJump empty;
        int last_paid = -999;
        int last_penalty = -999;
    };

    float dt;
    WallTakeoffConfig cfg;
    int step_count = 0;
    Vec prev_ball{0, 0, 0};
    std::unordered_map<uint32_t, CarWallState> cars;

    explicit WallTakeoffDetector(float step_dt = 8.0f / 120.0f, const WallTakeoffConfig& c = {})
        : dt(step_dt), cfg(c) {}

    static Vec WallNormal(const RLGC::Player& car) {
        Vec n{0, 0, 0};
        if (std::fabs(car.rotMat.up.x) >= std::fabs(car.rotMat.up.y)) {
            n.x = (car.pos.x > 0.0f) ? -1.0f : 1.0f;
        } else {
            n.y = (car.pos.y > 0.0f) ? -1.0f : 1.0f;
        }
        return n;
    }

    static bool Jumped(const RLGC::Player& car) {
        return car.hasJumped || car.isJumping;
    }

    static void RememberWall(CarWallState& s, const RLGC::Player& car) {
        s.prev_wall = true;
        s.normal = WallNormal(car);
        s.wall_limit = (s.normal.x != 0.0f)
            ? RLGC::CommonValues::SIDE_WALL_X
            : RLGC::CommonValues::BACK_WALL_Y;
        s.last_wall_z = car.pos.z;
    }

    void Reset(const RLGC::GameState& state) {
        step_count = 0;
        prev_ball = state.ball.pos;
        cars.clear();
        for (const auto& car : state.players) {
            CarWallState s;
            if (IsOnWall(car))
                RememberWall(s, car);
            cars[car.carId] = s;
        }
    }

    float Elapsed(int steps) const { return (float)steps * dt; }

    void Compute(
        const RLGC::GameState& state,
        const std::unordered_map<uint32_t, float>& mults,
        std::unordered_map<uint32_t, WallRewardTerms>& outTerms,
        std::unordered_map<uint32_t, WallRewardEvents>& outEvents
    ) {
        step_count++;
        int now = step_count;
        const Vec& ball = state.ball.pos;
        const Vec& bvel = state.ball.vel;
        constexpr float eps = 1e-6f;

        outTerms.clear();
        outEvents.clear();

        for (const auto& car : state.players) {
            uint32_t cid = car.carId;
            auto& s = cars[cid];
            WallRewardTerms r;
            WallRewardEvents e;

            if (car.isDemoed) {
                int lp = s.last_paid;
                int lpen = s.last_penalty;
                s = CarWallState{};
                s.last_paid = lp;
                s.last_penalty = lpen;
                outTerms[cid] = r;
                outEvents[cid] = e;
                continue;
            }

            bool on_wall = IsOnWall(car);
            bool surface = IsOnArenaSurface(car) || on_wall;
            bool airborne = !surface;
            float dist = SafeNorm(ball - car.pos);
            bool touched = car.ballTouchedStep;

            bool opponent_touch = false;
            for (const auto& o : state.players) {
                if (o.carId != cid && o.team != car.team && o.ballTouchedStep) {
                    opponent_touch = true;
                    break;
                }
            }

            bool departed = s.prev_wall && airborne;
            if (on_wall)
                RememberWall(s, car);

            const Vec& n = s.normal;
            float wall_dist = s.wall_limit + ball.Dot(n);
            float prev_wall_dist = s.wall_limit + prev_ball.Dot(n);
            float away = bvel.Dot(n);
            float car_away = car.vel.Dot(n);
            bool jumped_off = departed && Jumped(car) && car_away > 80.0f;

            float fs_mult = 1.0f;
            auto mit = mults.find(cid);
            if (mit != mults.end()) fs_mult = mit->second;

            // ---- Empty wall jump: only an actual jump off a high wall ----
            if (s.empty.active) {
                if (touched || surface) {
                    s.empty.active = false;
                } else if (Elapsed(now - s.empty.start) + eps >= cfg.empty_jump_grace_seconds) {
                    if (dist > cfg.empty_jump_distance_uu
                        && car.pos.z > cfg.empty_jump_min_height_uu
                        && Jumped(car)
                        && Elapsed(now - s.last_penalty) + eps >= cfg.cooldown_seconds) {
                        r.empty_wall_jump = 1.0f; // multiplied by negative config weight
                        e.empty_wall_jump = 1;
                        s.last_penalty = now;
                    }
                    s.empty.active = false;
                }
            } else if (jumped_off
                       && !touched
                       && dist > cfg.empty_jump_distance_uu
                       && s.last_wall_z >= cfg.empty_jump_min_height_uu
                       && car.vel.z > -250.0f) {
                s.empty.active = true;
                s.empty.start = now;
            }

            // ---- Follow-up air touch after a paid takeoff ----
            if (s.bonus.active) {
                int maxBonusSteps = std::max(1, (int)std::lround(1.0f / dt));
                if (opponent_touch || surface || (now - s.bonus.paid) > maxBonusSteps) {
                    s.bonus.active = false;
                } else if (touched && airborne && dist < 260.0f && ball.z > 220.0f) {
                    r.wall_takeoff_air_touch = fs_mult;
                    e.wall_takeoff_air_touch = 1;
                    s.bonus.active = false;
                }
            }

            // ---- Strict wall takeoff sequence ----
            bool cooled = Elapsed(now - s.last_paid) + eps >= cfg.cooldown_seconds;
            bool near_ball_wall = prev_wall_dist <= 320.0f || wall_dist <= 250.0f;
            bool touch_at_wall = touched
                && (on_wall || jumped_off)
                && car.pos.z >= 140.0f
                && ball.z >= 220.0f
                && near_ball_wall
                && dist < 300.0f
                && !opponent_touch;

            if (!s.candidate.active && cooled && touch_at_wall) {
                s.candidate = Candidate{};
                s.candidate.active = true;
                s.candidate.touch = now;
                s.candidate.jump_touch = jumped_off;
            }

            if (s.candidate.active) {
                auto& q = s.candidate;
                bool cancel = opponent_touch || Elapsed(now - q.touch) > cfg.window_seconds + eps;
                if (on_wall && q.has_jump) cancel = true;
                if (surface && !on_wall) cancel = true;
                if (ball.z < 180.0f) cancel = true;

                if (!cancel) {
                    if (!q.has_jump) {
                        if (jumped_off && Elapsed(now - q.touch) <= cfg.jump_after_touch_seconds + eps) {
                            q.has_jump = true;
                            q.jump = now;
                        } else if (airborne) {
                            cancel = true;
                        } else if (Elapsed(now - q.touch) > cfg.jump_after_touch_seconds + eps) {
                            cancel = true;
                        }
                    }

                    if (!cancel) {
                        bool separated = (wall_dist >= 125.0f) || ((wall_dist - prev_wall_dist) >= 12.0f);
                        bool moving_out = (away >= 200.0f) || (bvel.z >= 250.0f && away >= 80.0f);
                        if (separated && moving_out && wall_dist >= 110.0f) {
                            q.left_wall = true;
                        }

                        if (q.has_jump) {
                            float car_wall_dist = s.wall_limit + car.pos.Dot(n);
                            if (dist > cfg.follow_distance_uu) {
                                cancel = true;
                            } else if (airborne) {
                                if (now > q.jump)
                                    q.follow += 1;
                                if (touched && now > q.touch && dist < 260.0f)
                                    q.air_touch = true;
                                if (q.left_wall
                                    && car_wall_dist >= 70.0f
                                    && Elapsed(q.follow) + eps >= cfg.follow_seconds) {
                                    r.wall_takeoff = fs_mult;
                                    e.wall_takeoff = 1;
                                    s.last_paid = now;
                                    if (q.air_touch) {
                                        r.wall_takeoff_air_touch = fs_mult;
                                        e.wall_takeoff_air_touch = 1;
                                    } else {
                                        s.bonus.active = true;
                                        s.bonus.paid = now;
                                    }
                                    q.active = false;
                                }
                            }
                        }
                    }
                }

                if (cancel)
                    s.candidate.active = false;
            }

            s.prev_wall = on_wall;
            outTerms[cid] = r;
            outEvents[cid] = e;
        }

        prev_ball = ball;
    }
};

} // namespace Freestyle
