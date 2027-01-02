#pragma once

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include "Config.h"

namespace Freestyle {

inline float SafeNorm(const Vec& v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

inline float SafeNorm2D(const Vec& v) {
    return std::sqrt(v.x * v.x + v.y * v.y);
}

inline Vec SafeUnit(const Vec& v) {
    float n = SafeNorm(v);
    if (n < 1e-6f) return Vec(0.0f, 0.0f, 0.0f);
    return Vec(v.x / n, v.y / n, v.z / n);
}

inline Vec AttackGoalPos(const RLGC::Player& car) {
    if (car.team == Team::BLUE)
        return Vec(0.0f, RLGC::CommonValues::BACK_NET_Y, 0.0f);
    return Vec(0.0f, -RLGC::CommonValues::BACK_NET_Y, 0.0f);
}

inline Vec OwnGoalPos(const RLGC::Player& car) {
    if (car.team == Team::BLUE)
        return Vec(0.0f, -RLGC::CommonValues::BACK_NET_Y, 0.0f);
    return Vec(0.0f, RLGC::CommonValues::BACK_NET_Y, 0.0f);
}

inline int WheelsContactCount(const RLGC::Player& car) {
    int c = 0;
    for (int i = 0; i < 4; ++i)
        if (car.wheelsWithContact[i]) ++c;
    return c;
}

inline bool IsOnWall(const RLGC::Player& car) {
    if (!car.isOnGround) return false;
    const Vec& pos = car.pos;
    const Vec& up = car.rotMat.up;
    bool nearSide = std::fabs(pos.x) > (RLGC::CommonValues::SIDE_WALL_X - 220.0f);
    bool nearBack = std::fabs(pos.y) > (RLGC::CommonValues::BACK_WALL_Y - 220.0f);
    // The diagonal corner walls lie on |x| + |y| = 8064.
    bool nearCorner = (std::fabs(pos.x) + std::fabs(pos.y)) > 8064.0f - 310.0f &&
                      std::fabs(pos.x) > 2750.0f && std::fabs(pos.y) > 3750.0f;
    return (nearSide || nearBack || nearCorner) && pos.z > 120.0f && std::fabs(up.z) < 0.65f;
}

inline bool IsOnArenaSurface(const RLGC::Player& car) {
    if (car.isOnGround) return true;
    const Vec& pos = car.pos;
    if (pos.z < 45.0f && std::fabs(car.vel.z) < 120.0f) return true;
    return false;
}

inline bool HasFlipNow(const RLGC::Player& car) {
    // RocketSim: HasFlipOrJump() is true when on ground OR able to double-jump/flip in air.
    // Equivalent to Python's bool(car.has_flip or car.can_flip).
    return car.HasFlipOrJump();
}

inline float NearestOpponentDistance(uint32_t carId, Team myTeam, const Vec& myPos, const RLGC::GameState& state) {
    float best = 1e9f;
    for (const auto& other : state.players) {
        if (other.carId == carId || other.team == myTeam || other.isDemoed)
            continue;
        float d = SafeNorm(other.pos - myPos);
        if (d < best) best = d;
    }
    return best;
}

struct SpaceMultipliers {
    std::unordered_map<uint32_t, float> freestyle;
    std::unordered_map<uint32_t, float> pressure;
};

inline SpaceMultipliers ComputeSpaceMultipliers(const RLGC::GameState& state, const SpaceAwarenessConfig& cfg) {
    SpaceMultipliers res;
    if (!cfg.enabled) {
        for (const auto& p : state.players) {
            res.freestyle[p.carId] = 1.0f;
            res.pressure[p.carId] = 1.0f;
        }
        return res;
    }

    float denom = std::max(1.0f, cfg.free_space_dist_uu - cfg.pressure_dist_uu);
    for (const auto& p : state.players) {
        float dist = NearestOpponentDistance(p.carId, p.team, p.pos, state);
        float space = 1.0f;
        if (dist < 1e8f) {
            space = std::clamp((dist - cfg.pressure_dist_uu) / denom, 0.0f, 1.0f);
        }
        float fs = cfg.min_freestyle_mult + space * (cfg.max_freestyle_mult - cfg.min_freestyle_mult);
        float pr = 1.0f + (1.0f - space) * (cfg.pressure_safe_mult - 1.0f);
        res.freestyle[p.carId] = fs;
        res.pressure[p.carId] = pr;
    }
    return res;
}

inline bool TeamScored(const RLGC::GameState& state, Team team) {
    if (!state.goalScored) return false;
    // In Soccar, ball.pos.y > 0 means scored on Orange net (Blue scored).
    Team scoringTeam = (state.ball.pos.y > 0.0f) ? Team::BLUE : Team::ORANGE;
    return scoringTeam == team;
}

} // namespace Freestyle
