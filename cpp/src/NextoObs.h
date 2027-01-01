#pragma once

#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Gamestates/StateUtil.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace Freestyle {

// Exact 1:1 C++ port of NextoObsBuilder from Rolv-Arild/Necto (rlbot-support/Nexto/nexto_obs.py).
// Packs (q [32], kv [n_entities x 24], mask [n_entities]) into a single flat FList so it plugs
// directly into GigaLearnCPP's flat obs pipeline.
// For 1v1 (limPlayers = 2): n_entities = 2 + 1 + 34 = 37, total obs size = 32 + 37*24 + 37 = 957.
class NextoObsBuilder : public RLGC::ObsBuilder {
public:
    static constexpr int Q_DIM = 32;
    static constexpr int KV_DIM = 24;
    static constexpr int NUM_BOOSTS = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT; // 34

    // Entity feature indices matching nexto_obs.py
    static constexpr int IS_SELF = 0;
    static constexpr int IS_MATE = 1;
    static constexpr int IS_OPP = 2;
    static constexpr int IS_BALL = 3;
    static constexpr int IS_BOOST = 4;
    static constexpr int POS = 5;       // 5..7
    static constexpr int LIN_VEL = 8;   // 8..10
    static constexpr int FW = 11;       // 11..13
    static constexpr int UP = 14;       // 14..16
    static constexpr int ANG_VEL = 17;  // 17..19
    static constexpr int BOOST = 20;
    static constexpr int DEMO = 21;
    static constexpr int ON_GROUND = 22;
    static constexpr int HAS_FLIP = 23;
    static constexpr int ACTIONS = 24;  // 24..31 (in q only)

    int limPlayers;
    int nEntities;
    int totalObsSize;

    explicit NextoObsBuilder(int limPlayers_ = 2)
        : limPlayers(limPlayers_),
          nEntities(limPlayers_ + 1 + NUM_BOOSTS),
          totalObsSize(Q_DIM + (limPlayers_ + 1 + NUM_BOOSTS) * KV_DIM + (limPlayers_ + 1 + NUM_BOOSTS)) {}

    RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override {
        RLGC::FList out(totalObsSize, 0.0f);
        float* q = out.data();
        float* kv = out.data() + Q_DIM;
        float* mask = kv + nEntities * KV_DIM;

        const bool inv = (player.team == Team::ORANGE);
        const float xySign = inv ? -1.0f : 1.0f;
        constexpr float INV_POS = 1.0f / 2300.0f;
        constexpr float INV_VEL = 1.0f / 2300.0f;
        constexpr float INV_ANG = 1.0f / 5.5f;

        auto kvRow = [&](int idx) -> float* { return kv + idx * KV_DIM; };

        const int nPlayers = std::min((int)state.players.size(), limPlayers);
        int selfSlot = 0;

        // 1. Players (0 .. nPlayers-1)
        for (int i = 0; i < nPlayers; ++i) {
            const auto& p = state.players[i];
            float* row = kvRow(i);
            const bool isSelf = (p.carId == player.carId);
            if (isSelf) selfSlot = i;

            row[IS_SELF] = isSelf ? 1.0f : 0.0f;
            const bool sameTeam = (p.team == player.team);
            row[IS_MATE] = sameTeam ? 1.0f : 0.0f;
            row[IS_OPP] = sameTeam ? 0.0f : 1.0f;

            row[POS + 0] = p.pos.x * xySign * INV_POS;
            row[POS + 1] = p.pos.y * xySign * INV_POS;
            row[POS + 2] = p.pos.z * INV_POS;

            row[LIN_VEL + 0] = p.vel.x * xySign * INV_VEL;
            row[LIN_VEL + 1] = p.vel.y * xySign * INV_VEL;
            row[LIN_VEL + 2] = p.vel.z * INV_VEL;

            row[FW + 0] = p.rotMat.forward.x * xySign;
            row[FW + 1] = p.rotMat.forward.y * xySign;
            row[FW + 2] = p.rotMat.forward.z;

            row[UP + 0] = p.rotMat.up.x * xySign;
            row[UP + 1] = p.rotMat.up.y * xySign;
            row[UP + 2] = p.rotMat.up.z;

            row[ANG_VEL + 0] = p.angVel.x * xySign * INV_ANG;
            row[ANG_VEL + 1] = p.angVel.y * xySign * INV_ANG;
            row[ANG_VEL + 2] = p.angVel.z * INV_ANG;

            row[BOOST] = p.boost / 100.0f;
            row[DEMO] = p.isDemoed ? 1.0f : 0.0f;
            row[ON_GROUND] = p.isOnGround ? 1.0f : 0.0f;
            row[HAS_FLIP] = p.HasFlipOrJump() ? 1.0f : 0.0f;
        }

        // Mask any unused player slots (none in 1v1 when limPlayers == 2)
        for (int i = nPlayers; i < limPlayers; ++i) {
            mask[i] = -1e9f;
        }

        // 2. Ball (slot = limPlayers)
        {
            float* row = kvRow(limPlayers);
            row[IS_BALL] = 1.0f;
            row[POS + 0] = state.ball.pos.x * xySign * INV_POS;
            row[POS + 1] = state.ball.pos.y * xySign * INV_POS;
            row[POS + 2] = state.ball.pos.z * INV_POS;

            row[LIN_VEL + 0] = state.ball.vel.x * xySign * INV_VEL;
            row[LIN_VEL + 1] = state.ball.vel.y * xySign * INV_VEL;
            row[LIN_VEL + 2] = state.ball.vel.z * INV_VEL;

            row[ANG_VEL + 0] = state.ball.angVel.x * xySign * INV_ANG;
            row[ANG_VEL + 1] = state.ball.angVel.y * xySign * INV_ANG;
            row[ANG_VEL + 2] = state.ball.angVel.z * INV_ANG;
        }

        // 3. Boost pads (slots = limPlayers + 1 .. limPlayers + 34)
        // Matches nexto_obs.py: un-reordered pad index k, coordinates inverted for orange,
        // DEMO holds boost pad active flag (1.0 if available, 0.0 if on cooldown).
        for (int k = 0; k < NUM_BOOSTS; ++k) {
            float* row = kvRow(limPlayers + 1 + k);
            const auto& loc = RLGC::CommonValues::BOOST_LOCATIONS[k];
            row[IS_BOOST] = 1.0f;
            row[POS + 0] = loc.x * xySign * INV_POS;
            row[POS + 1] = loc.y * xySign * INV_POS;
            row[POS + 2] = loc.z * INV_POS;
            row[BOOST] = (loc.z > 72.0f) ? 1.0f : 0.12f;
            row[DEMO] = state.boostPads[k] ? 1.0f : 0.0f;
        }

        // 4. Populate query q from self's absolute (inverted, normalized) row BEFORE convert_to_relative
        const float* selfRow = kvRow(selfSlot);
        std::memcpy(q, selfRow, KV_DIM * sizeof(float));
        for (int a = 0; a < 8; ++a) {
            q[ACTIONS + a] = player.prevAction[a];
        }

        // 5. convert_to_relative(q, kv)
        const float qx = q[POS + 0];
        const float qy = q[POS + 1];
        const float qz = q[POS + 2];
        const float theta = std::atan2(q[FW + 0], q[FW + 1]);
        const float ct = std::cos(theta);
        const float st = std::sin(theta);

        for (int e = 0; e < nEntities; ++e) {
            float* row = kvRow(e);
            row[POS + 0] -= qx;
            row[POS + 1] -= qy;
            row[POS + 2] -= qz;

            // Rotate POS, LIN_VEL, FW, UP, ANG_VEL (indices 5..19 in steps of 3)
            for (int base = POS; base < ANG_VEL + 3; base += 3) {
                float x = row[base + 0];
                float y = row[base + 1];
                row[base + 0] = ct * x - st * y;
                row[base + 1] = st * x + ct * y;
            }
        }

        return out;
    }
};

} // namespace Freestyle
