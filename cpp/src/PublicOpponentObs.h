#pragma once

#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/BasicTypes/Action.h>
#include <array>
#include <cmath>
#include <vector>
#include <algorithm>

namespace Freestyle {

// Independent adapters for the released Necto and Seer V6 inference interfaces.
// Each arena keeps its own history; the history resets with a new episode.
namespace PublicObs {
using V = std::array<float, 3>;
inline V Vec3(const RocketSim::Vec& v, bool inv = false) {
    return inv ? V{-v.x, -v.y, v.z} : V{v.x, v.y, v.z};
}
constexpr double kPi = 3.14159265358979323846;

inline bool CanFlip(const RLGC::Player& p) {
    return !p.hasFlipped && !p.hasDoubleJumped && p.airTimeSinceJump < 1.25f;
}

// Recover the original Euler angles directly from the car's rotation matrix.
inline std::array<float, 3> Euler(const RLGC::Player& p, bool inv) {
    const auto& r = p.rotMat;
    double pitch = std::atan2((double)r.forward.z, std::hypot((double)r.forward.x, (double)r.forward.y));
    double yaw, roll;
    double horizontal = std::hypot((double)r.forward.x, (double)r.forward.y);
    if (horizontal > 1e-6) {
        yaw = std::atan2((double)r.forward.y, (double)r.forward.x);
        roll = std::atan2(-(double)r.right.z, (double)r.up.z);
    } else {
        // At vertical pitch, yaw and roll describe the same combined rotation.
        yaw = std::atan2(-(double)r.right.x, (double)r.right.y);
        roll = 0;
    }
    if (inv) yaw += kPi;
    std::array<float, 3> out = {(float)pitch, (float)yaw, (float)roll};
    for (auto& v : out) if (v > kPi) v -= (float)(2 * kPi);
    return out;
}
}

struct PublicOpponentHistory {
    bool initialized = false;
    std::array<double, 2> demo{};
    std::array<float, 34> pads{};
    std::array<float, 8> previous{};
};

class NectoObsBuilder {
public:
    static constexpr int Q = 32, E = 37, D = 24;
    static constexpr int SIZE = Q + E * D + E;

    std::vector<float> Build(const RLGC::Player& player, const RLGC::GameState& state, PublicOpponentHistory& h) {
        if (!h.initialized || state.prev == nullptr) { h = PublicOpponentHistory{}; h.initialized = true; }
        std::vector<float> out(SIZE, 0.0f);
        float* q = out.data();
        float* kv = out.data() + Q;
        const bool inv = player.team == Team::ORANGE;

        auto put = [&](float* row, int base, const RocketSim::Vec& v, float scale) {
            auto a = PublicObs::Vec3(v, inv);
            for (int j = 0; j < 3; ++j) row[base + j] = a[j] / scale;
        };
        kv[3] = 1;
        put(kv, 5, state.ball.pos, 2300);
        put(kv, 8, state.ball.vel, 2300);
        put(kv, 17, state.ball.angVel, 5.5f);

        std::vector<int> order;
        int self = 0;
        for (int i = 0; i < (int)state.players.size(); ++i)
            if (state.players[i].carId == player.carId) self = i;
        order.push_back(self);
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i < (int)state.players.size() && i < 2; ++i) {
                if (i == self) continue;
                bool mate = state.players[i].team == player.team;
                if ((pass == 0) == mate) order.push_back(i);
            }

        // Necto's released inference code runs a repeating timer for both cars.
        for (int n = 0; n < (int)order.size() && n < 2; ++n) {
            int i = order[n];
            const auto& p = state.players[i];
            float* row = kv + (1 + n) * D;
            row[0] = n == 0 ? 1.0f : 0.0f;
            row[p.team == player.team ? 1 : 2] = 1;
            put(row, 5, p.pos, 2300);
            put(row, 8, p.vel, 2300);
            put(row, 11, p.rotMat.forward, 1);
            put(row, 14, p.rotMat.up, 1);
            put(row, 17, p.angVel, 5.5f);
            row[20] = p.boost / 100.0f;
            if (h.demo[i] <= 0) h.demo[i] = 3;
            else h.demo[i] = std::max(h.demo[i] - 8.0 / 120.0, 0.0);
            row[21] = (float)(h.demo[i] / 10.0);
            row[22] = p.isOnGround ? 1.0f : 0.0f;
            row[23] = PublicObs::CanFlip(p) ? 1.0f : 0.0f;
        }
        for (int k = 0; k < 34; ++k) {
            float* row = kv + (3 + k) * D;
            const auto& loc = RLGC::CommonValues::BOOST_LOCATIONS[k];
            bool big = loc.z > 72;
            row[4] = 1;
            put(row, 5, loc, 2300);
            row[20] = big ? 1.0f : 0.12f;
            // Reproduce the released Necto timer behavior, including its use of
            // the active-pad flag.
            if (state.boostPads[k]) {
                if (h.pads[k] == 0) h.pads[k] = big ? 1.0f : 0.4f;
            } else h.pads[k] = 0;
            row[21] = h.pads[k];
            h.pads[k] = std::max(0.0f, h.pads[k] - (float)(8.0 / 1200.0));
        }
        std::copy(kv + D, kv + 2 * D, q);
        for (int a = 0; a < 8; ++a) q[24 + a] = h.previous[a];
        for (int e = 0; e < E; ++e)
            for (int j = 0; j < 6; ++j) kv[e * D + 5 + j] -= q[5 + j]; // relative position and velocity
        return out;
    }
};

class SeerObsBuilder {
public:
    static constexpr int SIZE = 267;

    std::vector<float> Build(const RLGC::Player& player, const RLGC::GameState& state, PublicOpponentHistory& h) {
        if (!h.initialized || state.prev == nullptr) { h = PublicOpponentHistory{}; h.initialized = true; }
        using PublicObs::V;
        using PublicObs::Vec3;
        const bool inv = player.team == Team::ORANGE;
        std::vector<float> out;
        out.reserve(SIZE);
        V ball = Vec3(state.ball.pos, inv), main = Vec3(player.pos, inv);
        auto len = [](const V& v) { return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]); };

        for (int k = 0; k < 34; ++k)
            h.pads[k] = state.boostPads[k] ? 0.0f : h.pads[k] + (float)(8.0 / 120.0);
        for (int i = 0; i < 2; ++i)
            h.demo[i] = state.players[i].isDemoed ? h.demo[i] + 8.0 / 120.0 : 0.0;

        auto encode = [&](int i) {
            const auto& p = state.players[i];
            V pos = Vec3(p.pos, inv), vel = Vec3(p.vel, inv), ang = Vec3(p.angVel, inv);
            auto e = PublicObs::Euler(p, inv);
            out.insert(out.end(), {pos[0] * (1.f/4096.f), pos[1] * (1.f/5120.f), pos[2] * (1.f/2048.f),
                (float)(e[0] * (1.0/PublicObs::kPi)), (float)(e[1] * (1.0/PublicObs::kPi)), (float)(e[2] * (1.0/PublicObs::kPi))});
            for (int j = 0; j < 3; ++j) out.push_back(vel[j] * (1.f/2300.f));
            for (int j = 0; j < 3; ++j) out.push_back(ang[j] * (1.f/5.5f));
            float speed = len(vel);
            out.insert(out.end(), {(float)(h.demo[i] / 3.0), p.boost / 100.f, p.isOnGround ? 1.f : 0.f,
                PublicObs::CanFlip(p) ? 1.f : 0.f, h.demo[i] > 0 ? 1.f : 0.f,
                speed * (1.f/2300.f), speed > 2200 ? 1.f : 0.f});
            V db = {ball[0]-pos[0], ball[1]-pos[1], ball[2]-pos[2]};
            out.insert(out.end(), {db[0]*(1.f/8192.f), db[1]*(1.f/10240.f), db[2]*(1.f/2048.f),
                (float)(len(db)*(1.0/13272.55)), !p.hasJumped ? 1.f : 0.f});
            V dm = {main[0]-pos[0], main[1]-pos[1], main[2]-pos[2]};
            out.insert(out.end(), {dm[0]*(1.f/8192.f), dm[1]*(1.f/10240.f), dm[2]*(1.f/2048.f),
                (float)(len(dm)*(1.0/13272.55))});
        };
        for (int i = 0; i < 2; ++i) if (state.players[i].carId == player.carId) encode(i);
        for (int pass = 0; pass < 2; ++pass) {
            int count = 0;
            for (int i = 0; i < 2; ++i) {
                const auto& p = state.players[i];
                if (p.carId == player.carId) continue;
                if ((p.team == player.team) == (pass == 0)) { encode(i); ++count; }
            }
            out.insert(out.end(), ((pass == 0 ? 2 : 3) - count) * 28, 0.0f);
        }
        V bv = Vec3(state.ball.vel, inv), ba = Vec3(state.ball.angVel, inv);
        for (int j = 0; j < 3; ++j) out.push_back(ball[j] * (j == 0 ? 1.f/4096.f : j == 1 ? 1.f/5120.f : 1.f/2048.f));
        for (int j = 0; j < 3; ++j) out.push_back(bv[j] * (1.f/6000.f));
        for (int j = 0; j < 3; ++j) out.push_back(ba[j] * (1.f/6.f));
        out.push_back(len(bv) * (1.f/6000.f));

        std::array<float, 15> enc{};
        const int control[4] = {0, 1, 2, 4};
        for (int j = 0; j < 4; ++j) {
            int idx = (int)h.previous[control[j]] + 1 + 3*j;
            if (idx >= 0 && idx < 12) enc[idx] = 1;
        }
        enc[12] = h.previous[5]; enc[13] = h.previous[6]; enc[14] = h.previous[7];
        out.insert(out.end(), enc.begin(), enc.end());
        for (int k = 0; k < 34; ++k) out.push_back(h.pads[inv ? 33-k : k] == 0.0f ? 1.f : 0.f);
        for (int k = 0; k < 34; ++k) {
            int src = inv ? 33-k : k;
            bool big = RLGC::CommonValues::BOOST_LOCATIONS[k].z > 72;
            out.push_back(h.pads[src] * (big ? 1.f/10.f : 1.f/4.f));
        }
        // Same context Seer uses for an unlimited-time, tied 1v1 match.
        out.insert(out.end(), {1.f, 0.f, 0.f, 0.f, 250.f/300.f, 0.f});
        return out;
    }
};
} // namespace Freestyle
