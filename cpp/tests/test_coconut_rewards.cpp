#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/ObsBuilders/DefaultObs.h>

#include "Config.h"
#include "StatsTracker.h"
#include "ZeroSumSoccerRewards.h"

using namespace RLGC;
using namespace Freestyle;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {     if (cond) { g_pass++; }     else { g_fail++; std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n"; } } while(0)

static Player MakeCar(uint32_t id, Team team, Vec pos, Vec vel, Vec fwd = {0, 1, 0}, Vec up = {0, 0, 1}) {
    Player p = {};
    p.carId = id;
    p.team = team;
    p.pos = pos;
    p.vel = vel;
    p.rotMat.forward = fwd;
    p.rotMat.up = up;
    p.rotMat.right = Vec{
        up.y * fwd.z - up.z * fwd.y,
        up.z * fwd.x - up.x * fwd.z,
        up.x * fwd.y - up.y * fwd.x
    };
    p.boost = 50.0f;
    p.isOnGround = (pos.z <= 25.0f && up.z > 0.7f);
    p.hasJumped = false;
    p.hasDoubleJumped = false;
    p.hasFlipped = false;
    p.isFlipping = false;
    p.isDemoed = false;
    p.ballTouchedStep = false;
    return p;
}

static GameState MakeState(Vec bpos, Vec bvel, std::vector<Player> players, bool goalScored = false) {
    GameState s;
    s.ball.pos = bpos;
    s.ball.vel = bvel;
    s.players = std::move(players);
    s.goalScored = goalScored;
    return s;
}

static void TestZeroSumAndGoalPotential() {
    KitConfig cfg;
    cfg.LoadFromYaml("config.yaml");
    ZeroSumSoccerRewardSystem sys(cfg);

    Player b = MakeCar(1, Team::BLUE, {0, -1000, 17}, {0, 0, 0});
    Player o = MakeCar(2, Team::ORANGE, {0, 1000, 17}, {0, 0, 0}, {0, -1, 0}, {0, 0, 1});
    sys.Reset(MakeState({0, 0, 93}, {0, 0, 0}, {b, o}));

    // Move ball toward Orange goal (+Y) -> Blue positive, Orange equal & opposite (zero-sum)
    auto r1 = sys.ComputeDetailed(MakeState({0, 1500, 93}, {0, 1000, 0}, {b, o}), false);
    CHECK(r1.total[0] > 0.0f, "Blue gets positive reward when ball moves toward Orange net");
    CHECK(std::fabs(r1.total[0] + r1.total[1]) < 1e-4f, "Zero-sum: Blue + Orange reward == 0");

    // Potential shaping is non-farmable: moving forward then back to start sums to ~0 for goal_potential
    auto r2 = sys.ComputeDetailed(MakeState({0, 0, 93}, {0, 0, 0}, {b, o}), false);
    float netPot = r1.weighted_terms[0][(int)CoconutTerm::GoalPotential]
                 + r2.weighted_terms[0][(int)CoconutTerm::GoalPotential];
    CHECK(std::fabs(netPot) < 1e-3f, "Goal potential round-trip sums to ~0 (non-farmable)");
}

static void TestPlainFlipGetsZeroReward() {
    KitConfig cfg;
    cfg.LoadFromYaml("config.yaml");
    ZeroSumSoccerRewardSystem sys(cfg);

    Player b0 = MakeCar(1, Team::BLUE, {0, -3000, 17}, {0, 900, 0});
    Player o0 = MakeCar(2, Team::ORANGE, {0, 4000, 17}, {0, 0, 0}, {0, -1, 0});
    sys.Reset(MakeState({2000, 0, 93}, {0, 0, 0}, {b0, o0}));

    // Plain ground jump + speedflip far from ball
    Player b1 = MakeCar(1, Team::BLUE, {0, -2900, 50}, {0, 950, 280});
    b1.isOnGround = false; b1.hasJumped = true;
    auto o1 = o0;
    auto out1 = sys.ComputeDetailed(MakeState({2000, 0, 93}, {0, 0, 0}, {b1, o1}), false);

    Player b2 = MakeCar(1, Team::BLUE, {0, -2800, 85}, {0, 1500, 160});
    b2.isOnGround = false; b2.isFlipping = true; b2.hasFlipped = true;
    auto out2 = sys.ComputeDetailed(MakeState({2000, 0, 93}, {0, 0, 0}, {b2, o1}), false);

    Player b3 = MakeCar(1, Team::BLUE, {0, -2400, 17}, {0, 1550, 0});
    b3.isOnGround = true; b3.hasFlipped = true;
    auto out3 = sys.ComputeDetailed(MakeState({2000, 0, 93}, {0, 0, 0}, {b3, o1}), false);

    float dashSum = out1.weighted_terms[0][(int)CoconutTerm::ChainDashProgress]
                  + out2.weighted_terms[0][(int)CoconutTerm::ChainDashProgress]
                  + out3.weighted_terms[0][(int)CoconutTerm::ChainDashProgress];
    float recSum  = out1.weighted_terms[0][(int)CoconutTerm::Recover1v1]
                  + out2.weighted_terms[0][(int)CoconutTerm::Recover1v1]
                  + out3.weighted_terms[0][(int)CoconutTerm::Recover1v1];
    CHECK(dashSum == 0.0f && recSum == 0.0f, "Plain ground flip/speedflip gets 0 dash and 0 recovery reward");
}

static void TestWallJumpWithoutBallIsNegativeOrZero() {
    KitConfig cfg;
    cfg.LoadFromYaml("config.yaml");
    ZeroSumSoccerRewardSystem sys(cfg);

    Player bw = MakeCar(1, Team::BLUE, {4085, 0, 600}, {0, 300, 200}, {0, 1, 0}, {-1, 0, 0});
    bw.isOnGround = true;
    Player ow = MakeCar(2, Team::ORANGE, {-3000, 2000, 17}, {0, 0, 0}, {0, -1, 0});
    sys.Reset(MakeState({-2000, 0, 93}, {0, 0, 0}, {bw, ow}));

    float wallPopSum = 0.0f;
    float ewjSum = 0.0f;
    for (int step = 0; step < 12; ++step) {
        Player pj = MakeCar(1, Team::BLUE, {3980.0f - step * 40.0f, 50.0f * step, 620.0f}, {-300, 300, 50}, {-1, 0, 0}, {0, 0, 1});
        pj.isOnGround = false; pj.hasJumped = true;
        auto out = sys.ComputeDetailed(MakeState({-2000, 0, 93}, {0, 0, 0}, {pj, ow}), false);
        wallPopSum += out.weighted_terms[0][(int)CoconutTerm::WallPopSetup];
        ewjSum += out.weighted_terms[0][(int)CoconutTerm::EmptyWallJump];
    }
    CHECK(wallPopSum == 0.0f, "Wall jump without ball gets 0 wall_pop_setup reward");
    CHECK(ewjSum < 0.0f, "Empty wall jump far from ball gets negative penalty");
}

static void TestFlipResetGatedOnlyPaysWhenUsedOnBall() {
    KitConfig cfg;
    cfg.LoadFromYaml("config.yaml");
    ZeroSumSoccerRewardSystem sys(cfg);

    Player b0 = MakeCar(1, Team::BLUE, {0, 0, 800}, {0, 500, 100}, {0, 1, 0}, {0, 0, -1});
    b0.isOnGround = false; b0.hasJumped = true; b0.hasDoubleJumped = true;
    Player o0 = MakeCar(2, Team::ORANGE, {0, 3500, 17}, {0, 0, 0}, {0, -1, 0});
    sys.Reset(MakeState({0, 50, 900}, {0, 500, 100}, {b0, o0}));

    // Obtain flip reset (hasJumped resets to false) — MUST pay 0 on obtain alone!
    Player bObtain = b0;
    bObtain.hasJumped = false; bObtain.hasDoubleJumped = false; bObtain.hasFlipped = false;
    bObtain.ballTouchedStep = true;
    auto outObtain = sys.ComputeDetailed(MakeState({0, 50, 900}, {0, 500, 100}, {bObtain, o0}), false);
    CHECK(outObtain.weighted_terms[0][(int)CoconutTerm::FlipResetGated] == 0.0f,
          "Flip reset NOT used on ball pays 0 on obtain");

    // Land without using it -> still 0!
    Player bLand = MakeCar(1, Team::BLUE, {0, 200, 17}, {0, 500, 0}, {0, 1, 0}, {0, 0, 1});
    bLand.isOnGround = true;
    auto outLand = sys.ComputeDetailed(MakeState({0, 500, 93}, {0, 500, 0}, {bLand, o0}), false);
    CHECK(outLand.weighted_terms[0][(int)CoconutTerm::FlipResetGated] == 0.0f,
          "Unused flip reset cleared on landing pays 0");

    // Now obtain AND use flip on ball toward opponent goal -> MUST pay > 0!
    sys.Reset(MakeState({0, 50, 900}, {0, 500, 100}, {b0, o0}));
    sys.ComputeDetailed(MakeState({0, 50, 900}, {0, 500, 100}, {bObtain, o0}), false);
    Player bUse = bObtain;
    bUse.isFlipping = true; bUse.hasFlipped = true; bUse.ballTouchedStep = true;
    auto outUse = sys.ComputeDetailed(MakeState({0, 100, 920}, {0, 1800, 300}, {bUse, o0}), false);
    CHECK(outUse.weighted_terms[0][(int)CoconutTerm::FlipResetGated] > 0.0f,
          "Flip reset used on ball toward opponent goal pays positive reward");
}

static void TestFlickPressureFlickWallPopAndShadow() {
    KitConfig cfg;
    cfg.LoadFromYaml("config.yaml");
    ZeroSumSoccerRewardSystem sys(cfg);

    // Carry on roof + pressure flick with nearby opponent
    Player b = MakeCar(1, Team::BLUE, {0, 500, 17}, {0, 900, 0});
    Player o = MakeCar(2, Team::ORANGE, {0, 1400, 17}, {0, -600, 0}, {0, -1, 0});
    sys.Reset(MakeState({0, 510, 155}, {0, 900, 0}, {b, o}));
    auto rCarry = sys.ComputeDetailed(MakeState({0, 520, 155}, {0, 920, 0}, {b, o}), false);
    CHECK(rCarry.weighted_terms[0][(int)CoconutTerm::PossessionCarry] > 0.0f, "Ground carry pays possession_carry");

    Player bf = MakeCar(1, Team::BLUE, {0, 580, 40}, {0, 950, 120});
    bf.isOnGround = false; bf.isFlipping = true; bf.hasFlipped = true; bf.ballTouchedStep = true;
    auto rFlick = sys.ComputeDetailed(MakeState({0, 620, 210}, {0, 1900, 500}, {bf, o}), false);
    CHECK(rFlick.weighted_terms[0][(int)CoconutTerm::Flick] > 0.0f, "Flick launches ball toward net -> positive");
    CHECK(rFlick.weighted_terms[0][(int)CoconutTerm::PressureFlick] > 0.0f, "Pressure flick pays bonus when defender <1300 uu");

    // Wall pop setup: touch near side wall popping up & infield
    ZeroSumSoccerRewardSystem sysW(cfg);
    Player bw = MakeCar(1, Team::BLUE, {3950, 0, 300}, {-300, 400, 400});
    bw.ballTouchedStep = true;
    sysW.Reset(MakeState({3950, 0, 300}, {0, 400, 100}, {bw, o}));
    auto rPop = sysW.ComputeDetailed(MakeState({3920, 30, 340}, {-900, 400, 800}, {bw, o}), false);
    CHECK(rPop.weighted_terms[0][(int)CoconutTerm::WallPopSetup] > 0.0f, "Wall pop touch sending ball up & infield pays");

    // Reward share alarm test: verify StatsTracker computes shares cleanly
    StatsTracker st;
    st.AddRewardShareSample((int)CoconutTerm::ContactQuality, 50.0);
    st.AddRewardShareSample((int)CoconutTerm::Goal, 50.0);
    CHECK(st.reward_abs_sum[(int)CoconutTerm::ContactQuality].load() > 49.0, "StatsTracker records reward shares");
}

int main() {
    TestZeroSumAndGoalPotential();
    TestPlainFlipGetsZeroReward();
    TestWallJumpWithoutBallIsNegativeOrZero();
    TestFlipResetGatedOnlyPaysWhenUsedOnBall();
    TestFlickPressureFlickWallPopAndShadow();
    std::cout << "Coconut tests finished: " << g_pass << " passed, " << g_fail << " failed.\n";
    return g_fail == 0 ? 0 : 1;
}
