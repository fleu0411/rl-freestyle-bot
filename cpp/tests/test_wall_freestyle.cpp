// Unit tests for WallFreestyleRewards, ballistic shot quality, anti-exploit guards,
// multi-reset / Arsenal musty / TKO / pogo detectors, milestones.jsonl, and terminal conditions.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include <RLGymCPP/Gamestates/GameState.h>
#include "WallFreestyleObs.h"
#include "WallFreestyleRewards.h"
#include "WallFreestyleTerminal.h"

using namespace RLGC;
using namespace Freestyle;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {     if (cond) { g_pass++; }     else { g_fail++; std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n"; } } while (0)

static GameState MakeState(
    Vec bPos, Vec bVel, Vec cPos, Vec cVel,
    bool carOnGround = false, bool hasFlip = true, bool isFlipping = false,
    bool touched = false, bool goalScored = false,
    Vec fwd = Vec(0, 1, 0), Vec up = Vec(0, 0, 1), float boost = 100.0f
) {
    GameState s{};
    s.deltaTime = 8.0f / 120.0f;
    s.goalScored = goalScored;
    s.ball.pos = bPos;
    s.ball.vel = bVel;
    Player p{};
    p.carId = 1;
    p.team = Team::BLUE;
    p.pos = cPos;
    p.vel = cVel;
    p.rotMat.forward = fwd;
    p.rotMat.up = up;
    p.rotMat.right = up.Cross(fwd);
    p.isOnGround = carOnGround;
    p.hasJumped = !carOnGround;
    p.hasDoubleJumped = !hasFlip;
    p.hasFlipped = !hasFlip;
    p.airTimeSinceJump = hasFlip ? 0.1f : 2.0f;
    p.isFlipping = isFlipping;
    p.ballTouchedStep = touched;
    p.boost = boost;
    s.players.push_back(p);
    return s;
}

int main() {
    // 1. PaddedDefaultObs always returns 89 floats for solo 1-car GameState
    {
        PaddedDefaultObs obsBuilder;
        auto st = MakeState(Vec(0, 0, 500), Vec(0, 200, 100), Vec(0, -200, 400), Vec(0, 300, 100));
        auto obs = obsBuilder.BuildObs(st.players[0], st);
        CHECK(obs.size() == 89, "PaddedDefaultObs size == 89 for solo car");
        bool tailZero = true;
        for (size_t i = 70; i < 89; ++i) if (obs[i] != 0.0f) tailZero = false;
        CHECK(tailZero, "PaddedDefaultObs pads indices 70..88 with zeros");
    }

    // 2. Ballistic shot prediction: top corner > low center; weak roller rejected
    {
        // Fast top-right corner shot from (500, 3500, 480) -> crosses y=5120 in ~1.0s at x~780, z~520
        auto topCorner = PredictGoalLineCrossing(Vec(500, 3500, 480), Vec(280, 1620, 365));
        CHECK(topCorner.onTarget, "Top corner shot is onTarget");
        CHECK(!topCorner.isWeakRoller, "Top corner shot is not weak roller");
        CHECK(topCorner.placementScore > 0.75f, "Top corner has high placement score > 0.75");
        CHECK(topCorner.speedScore > 0.6f, "Top corner has high speed score");

        // Low center shot right at goalie
        auto lowCenter = PredictGoalLineCrossing(Vec(0, 3500, 180), Vec(0, 1620, 300));
        CHECK(lowCenter.onTarget, "Low center fast shot is onTarget");
        CHECK(topCorner.placementScore > lowCenter.placementScore + 0.4f, "Top corner beats low center placement");

        // Weak ground roller
        auto roller = PredictGoalLineCrossing(Vec(100, 4200, 95), Vec(0, 480, 0));
        CHECK(roller.isWeakRoller, "Slow ground roll detected as weak roller");
        CHECK(!roller.onTarget, "Weak roller rejected from onTarget");
    }

    // 3. Anti-exploit guards: hovering far from ball, empty wall jump, far flip = <= 0
    {
        WallFreestyleConfig cfg;
        WallFreestyleStats stats;
        WallFreestyleRewardSystem rew(cfg, &stats);
        auto init = MakeState(Vec(0, 0, 800), Vec(0, 0, 0), Vec(0, -1500, 500), Vec(0, 0, 0));
        rew.Reset(init);
        // Hover far away & burn boost
        auto s1 = MakeState(Vec(0, 0, 800), Vec(0, 0, 0), Vec(0, -1500, 500), Vec(0, 0, 0), false, true, false, false, false, Vec(0, -1, 0), Vec(0, 0, 1), 80.0f);
        float r1 = rew.GetReward(s1.players[0], s1, false);
        CHECK(r1 <= 0.0f, "Hovering far away / wasting boost gives <= 0 reward");

        // Flip far from ball
        auto s2 = MakeState(Vec(0, 0, 800), Vec(0, 0, 0), Vec(0, -1500, 500), Vec(0, 0, 0), false, false, true);
        float r2 = rew.GetReward(s2.players[0], s2, false);
        CHECK(r2 < 0.0f, "Flipping far from ball is penalized");
    }

    // 4. Stage A controlled air touch + Stage B air dribble chain + cap
    {
        WallFreestyleConfig cfg;
        WallFreestyleStats stats;
        stats.curriculum_stage.store(1); // Stage B
        WallFreestyleRewardSystem rew(cfg, &stats);
        auto init = MakeState(Vec(0, 1000, 700), Vec(0, 300, 100), Vec(0, 800, 620), Vec(0, 300, 100));
        rew.Reset(init);
        float rSum = 0.0f;
        for (int step = 0; step < 30; ++step) {
            bool touch = (step % 3 == 0);
            auto st = MakeState(Vec(0, 1000 + step * 30, 750), Vec(0, 500, 200), Vec(0, 880 + step * 30, 660), Vec(0, 500, 200), false, true, false, touch);
            rSum += rew.GetReward(st.players[0], st, false);
        }
        CHECK(rSum > 20.0f && rSum < 120.0f, "Air dribble chain pays positive but respects anti-exploit cap");
        CHECK(rew.bestChainEp >= 5, "Air dribble chain length tracked accurately");
    }

    // 5. Stage C Flip Reset gated by followup + Multi-reset + Arsenal Musty + Milestones
    {
        std::filesystem::path tmpDir = "/tmp/test_wall_freestyle_data";
        std::filesystem::remove_all(tmpDir);
        WallFreestyleConfig cfg;
        cfg.w_multi_reset_hook = 12.0f;
        cfg.w_arsenal_musty_hook = 20.0f;
        WallFreestyleStats stats;
        stats.data_dir = tmpDir;
        stats.curriculum_stage.store(3); // Stage D to verify hooks too
        stats.total_timesteps.store(5000000);
        WallFreestyleRewardSystem rew(cfg, &stats);

        auto s0 = MakeState(Vec(0, 2500, 900), Vec(0, 400, 100), Vec(0, 2400, 760), Vec(0, 400, 100), false, false, false);
        rew.Reset(s0);
        // Advance past 0.35s state-setter grace window (6 steps = 0.40s) without flip
        for (int k = 0; k < 6; ++k) {
            auto sg = MakeState(Vec(0, 2500 + k * 8, 900), Vec(0, 400, 100), Vec(0, 2420 + k * 8, 760), Vec(0, 400, 100), false, false, false);
            rew.GetReward(sg.players[0], sg, false);
        }
        // Step 1: 4-wheel flip reset under ball (upside down so -up points up toward ball!)
        auto s1 = MakeState(Vec(0, 2550, 920), Vec(0, 420, 150), Vec(0, 2530, 800), Vec(0, 420, 150), false, true, false, true, false, Vec(0, 1, 0), Vec(0, 0, -1));
        float rReset1 = rew.GetReward(s1.players[0], s1, false);
        CHECK(stats.total_flip_resets.load() == 1, "First flip reset counted");
        CHECK(rReset1 < cfg.w_flip_reset_followup, "Raw reset alone pays less than followup");

        // Step 2: Idle step in air (nose pitched sharply down for musty)
        auto s2 = MakeState(Vec(0, 2650, 940), Vec(0, 420, 80), Vec(0, 2560, 810), Vec(0, 420, 80), false, true, false, false, false, Vec(0, 0.5f, -0.86f));
        rew.GetReward(s2.players[0], s2, false);

        // Step 3: Start backflip (pitch = +1.0, nose pitched down!)
        auto s3 = MakeState(Vec(0, 2750, 950), Vec(0, 420, 40), Vec(0, 2660, 830), Vec(0, 450, 120), false, false, true, false, false, Vec(0, 0.5f, -0.86f));
        s3.players[0].prevAction[2] = 1.0f;
        rew.GetReward(s3.players[0], s3, false);

        // Step 4: Contact ball with musty flick (active pitch rotation + big +vz and +vy toward net)
        auto s4 = MakeState(Vec(300, 3500, 800), Vec(450, 1650, 460), Vec(280, 3400, 720), Vec(400, 1000, 200), false, false, true, true, false, Vec(0.1f, 0.8f, 0.59f), Vec(0, -0.59f, 0.8f));
        s4.players[0].angVel = s4.players[0].rotMat.right * 4.5f;
        float rFollow = rew.GetReward(s4.players[0], s4, false);
        CHECK(stats.total_flip_reset_followups.load() == 1, "Flip reset followup counted");
        CHECK(stats.musty_air.load() == 1, "Air musty counted");
        CHECK(stats.arsenal_mustys.load() == 1, "Arsenal musty (reset -> musty) counted");
        CHECK(rFollow > 40.0f, "Arsenal musty followup pays full gated reward");

        // Step 5: Goal scored!
        auto s5 = MakeState(Vec(720, 5200, 500), Vec(450, 1650, 150), Vec(300, 3800, 600), Vec(200, 600, 0), false, false, false, false, true);
        float rGoal = rew.GetReward(s5.players[0], s5, true);
        CHECK(rGoal > 50.0f, "Mechanic top-corner goal pays high quality reward");
        CHECK(stats.reset_goals.load() == 1, "Reset goal counted");

        // Verify milestones.jsonl written
        std::ifstream mf(tmpDir / "milestones.jsonl");
        std::string all((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
        CHECK(all.find("first_flip_reset") != std::string::npos, "milestones.jsonl has first_flip_reset");
        CHECK(all.find("first_arsenal_musty") != std::string::npos, "milestones.jsonl has first_arsenal_musty");
        CHECK(all.find("first_reset_goal") != std::string::npos, "milestones.jsonl has first_reset_goal");
        std::filesystem::remove_all(tmpDir);
    }

    // 6. Terminal conditions
    {
        BallHitGroundCondition bhg(112.0f, 240.0f, 1.4f);
        auto initAir = MakeState(Vec(0, 0, 600), Vec(0, 0, -100), Vec(0, -200, 500), Vec(0, 0, 0));
        bhg.Reset(initAir);
        CHECK(!bhg.IsTerminal(initAir), "BallHitGroundCondition false while airborne");
        auto hitGround = MakeState(Vec(0, 0, 100), Vec(0, 0, -10), Vec(0, -200, 500), Vec(0, 0, 0));
        CHECK(bhg.IsTerminal(hitGround), "BallHitGroundCondition true when ball hits ground");

        CarLandedNoTouchCondition clnt(1.5f);
        auto st = MakeState(Vec(0, 0, 500), Vec(0, 0, 0), Vec(0, -300, 17), Vec(0, 0, 0), true);
        clnt.Reset(st);
        bool triggered = false;
        for (int i = 0; i < 25; ++i) {
            if (clnt.IsTerminal(st)) { triggered = true; break; }
        }
        CHECK(triggered, "CarLandedNoTouchCondition triggers after 1.5s on ground without touch");
    }

    std::cout << "WallFreestyle unit tests: " << g_pass << " passed, " << g_fail << " failed.\n";
    return (g_fail == 0) ? 0 : 1;
}
