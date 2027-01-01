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
    if (cfg.GetWeight("flip_reset_gated", 14.0f) > 0.0f)
        CHECK(outUse.weighted_terms[0][(int)CoconutTerm::FlipResetGated] > 0.0f,
              "Flip reset used on ball toward opponent goal pays positive reward");
    else
        CHECK(outUse.weighted_terms[0][(int)CoconutTerm::FlipResetGated] == 0.0f,
              "Flip reset pays 0 while flip_reset_gated weight is 0");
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
    CHECK(rCarry.weighted_terms[0][(int)CoconutTerm::PossessionCarry] == 0.0f
          && rCarry.weighted_terms[0][(int)CoconutTerm::RoofDribble] == 0.0f, "Brief roof contact does not yet pay a carry reward");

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
    if (cfg.GetWeight("wall_pop_setup", 3.0f) > 0.0f)
        CHECK(rPop.weighted_terms[0][(int)CoconutTerm::WallPopSetup] > 0.0f, "Wall pop touch sending ball up & infield pays");
    else
        CHECK(rPop.weighted_terms[0][(int)CoconutTerm::WallPopSetup] == 0.0f, "Wall pop pays 0 while wall_pop_setup weight is 0");

    // Reward share alarm test: verify StatsTracker computes shares cleanly
    StatsTracker st;
    st.AddRewardShareSample((int)CoconutTerm::ContactQuality, 50.0);
    st.AddRewardShareSample((int)CoconutTerm::Goal, 50.0);
    CHECK(st.reward_abs_sum[(int)CoconutTerm::ContactQuality].load() > 49.0, "StatsTracker records reward shares");
}

static void TestShotsAndDefensiveClears() {
    KitConfig cfg;
    cfg.LoadFromYaml("config.yaml");
    ZeroSumSoccerRewardSystem sys(cfg);
    const int shot = (int)CoconutTerm::ShotOnTarget;
    const int def = (int)CoconutTerm::DefensiveClear;

    Player b = MakeCar(1, Team::BLUE, {0, 2800, 17}, {0, 1400, 0});
    Player o = MakeCar(2, Team::ORANGE, {2000, 1000, 17}, {0, 0, 0}, {0, -1, 0});
    Player bt = b; bt.ballTouchedStep = true;
    Player ot = o; ot.ballTouchedStep = true;

    auto shotCase = [&](Player shooter, Vec bp, Vec before, Vec after) {
        sys.Reset(MakeState(bp, before, {b, o}));
        return sys.ComputeDetailed(MakeState(bp, after, {shooter, o}), false);
    };

    auto hard = shotCase(bt, {0, 3000, 150}, {0, 500, 0}, {0, 2200, 350});
    CHECK(hard.weighted_terms[0][shot] > 0.0f, "Hard touch sending ball into opponent goal pays shot_on_target");
    CHECK(std::fabs(hard.total[0] + hard.total[1]) < 1e-3f, "Shot reward remains zero-sum");

    auto repeat = sys.ComputeDetailed(MakeState({0, 3150, 160}, {0, 2700, 330}, {bt, o}), false);
    CHECK(repeat.weighted_terms[0][shot] == 0.0f, "Repeated contact on the same shot does not pay again");
    for (int i = 0; i < 35; ++i)
        sys.ComputeDetailed(MakeState({0, 3150, 150}, {0, 2200, 300}, {b, o}), false);
    auto lateRepeat = sys.ComputeDetailed(MakeState({0, 3200, 150}, {0, 3100, 300}, {bt, o}), false);
    CHECK(lateRepeat.weighted_terms[0][shot] == 0.0f, "Same ongoing shot stays locked after cooldown");

    CHECK(shotCase(b, {0, 3000, 150}, {0, 500, 0}, {0, 2200, 350}).weighted_terms[0][shot] == 0.0f,
          "Ball moving toward goal without contact pays no shot reward");
    CHECK(shotCase(bt, {0, 3000, 150}, {0, 0, 0}, {0, 800, 100}).weighted_terms[0][shot] == 0.0f,
          "Slow touch pays no shot reward");
    CHECK(shotCase(bt, {0, 3000, 150}, {0, 0, 0}, {1800, 2200, 350}).weighted_terms[0][shot] == 0.0f,
          "Hard touch wide of goal pays no shot reward");
    CHECK(shotCase(bt, {0, 3000, 150}, {0, 0, 0}, {0, 1600, 1600}).weighted_terms[0][shot] == 0.0f,
          "Hard touch over the crossbar pays no shot reward");
    CHECK(shotCase(bt, {0, 3000, 150}, {0, 2100, 350}, {0, 2200, 350}).weighted_terms[0][shot] == 0.0f,
          "Touch that barely changes an existing shot pays no shot reward");
    CHECK(IsBallOnTarget({0, 3000, 300}, {0, 1800, -500}, Team::BLUE),
          "Ball bouncing along the floor can still be on target");
    CHECK(IsBallOnTarget({0, 4500, 93.15f}, {0, 1800, 0}, Team::BLUE),
          "Rolling ball toward center of goal is on target");

    sys.Reset(MakeState({0, -3000, 150}, {0, -500, 0}, {b, o}));
    auto orangeShot = sys.ComputeDetailed(MakeState({0, -3000, 150}, {0, -2200, 350}, {b, ot}), false);
    CHECK(orangeShot.weighted_terms[1][shot] > 0.0f && orangeShot.weighted_terms[0][shot] == 0.0f,
          "Orange hard shot toward Blue goal pays Orange");
    CHECK(std::fabs(orangeShot.weighted_terms[1][shot] - hard.weighted_terms[0][shot]) < 1e-3f,
          "Shot reward is symmetric for both teams");

    // Orange shoots; Blue saves the on-target ball.
    sys.Reset(MakeState({0, -3500, 150}, {0, 0, 0}, {b, o}));
    sys.ComputeDetailed(MakeState({0, -3500, 150}, {0, -2000, 300}, {b, ot}), false);
    auto save = sys.ComputeDetailed(MakeState({0, -3700, 170}, {0, 1200, 200}, {bt, o}), false);
    CHECK(save.weighted_terms[0][def] > 0.0f, "Saving an on-target shot pays defensive_clear");
    CHECK(std::fabs(save.total[0] + save.total[1]) < 1e-3f, "Defensive reward remains zero-sum");

    sys.Reset(MakeState({1800, -3500, 150}, {0, -2000, 300}, {b, o}));
    auto clear = sys.ComputeDetailed(MakeState({1800, -3700, 170}, {0, 1200, 200}, {bt, o}), false);
    CHECK(clear.weighted_terms[0][def] > 0.0f, "Clearing an incoming ball in own half pays defensive_clear");
    CHECK(save.weighted_terms[0][def] > clear.weighted_terms[0][def], "On-target save pays more than a regular clear");

    for (int i = 0; i < 35; ++i)
        sys.ComputeDetailed(MakeState({1800, -3500, 150}, {0, -2000, 300}, {b, o}), false);
    auto repeatClear = sys.ComputeDetailed(MakeState({1800, -3700, 170}, {0, 1200, 200}, {bt, o}), false);
    CHECK(repeatClear.weighted_terms[0][def] == 0.0f, "Defense does not pay repeatedly without a new opponent play");

    sys.Reset(MakeState({0, -3500, 150}, {0, -2000, 300}, {b, o}));
    auto noTouch = sys.ComputeDetailed(MakeState({0, -3700, 170}, {0, 1200, 200}, {b, o}), false);
    CHECK(noTouch.weighted_terms[0][def] == 0.0f, "Defensive positioning or rebound without contact pays nothing");

    sys.Reset(MakeState({0, -3000, 150}, {0, 0, 0}, {b, o}));
    sys.ComputeDetailed(MakeState({0, -3000, 150}, {1500, -1500, 300}, {bt, o}), false);
    auto selfClear = sys.ComputeDetailed(MakeState({1800, -3300, 170}, {0, 1200, 200}, {bt, o}), false);
    CHECK(selfClear.weighted_terms[0][def] == 0.0f, "Clearing a self-created threat pays nothing");

    sys.Reset(MakeState({0, 3500, 150}, {0, 2000, 300}, {b, o}));
    auto orangeSave = sys.ComputeDetailed(MakeState({0, 3700, 170}, {0, -1200, 200}, {b, ot}), false);
    CHECK(orangeSave.weighted_terms[1][def] > 0.0f && orangeSave.weighted_terms[0][def] == 0.0f,
          "Orange saving a shot on its own goal pays Orange");

    StatsTracker tracker;
    ZeroSumSoccerRewardSystem tracked(cfg, &tracker);
    tracked.Reset(MakeState({0, -3500, 150}, {0, -2000, 300}, {b, o}));
    tracked.ComputeDetailed(MakeState({0, -3700, 170}, {0, 1200, 200}, {bt, o}), false);
    CHECK(tracker.saves_clears.load() == 1, "Defensive clear increments saves_clears counter");
}

static void TestKickoffRewards() {
    KitConfig cfg;
    cfg.LoadFromYaml("config.yaml");
    ArenaEpisodeMeta meta;
    meta.scenario = ScenarioKind::Kickoff;
    ZeroSumSoccerRewardSystem sys(cfg, nullptr, &meta);
    const int k = (int)CoconutTerm::Kickoff;

    Player b = MakeCar(1, Team::BLUE, {0, -3000, 17}, {0, 0, 0});
    Player o = MakeCar(2, Team::ORANGE, {0, 3000, 17}, {0, 0, 0}, {0, -1, 0});
    Player bt = b; bt.ballTouchedStep = true;
    Player ot = o; ot.ballTouchedStep = true;
    const GameState initial = MakeState({0, 0, 93}, {0, 0, 0}, {b, o});

    auto run = [&](int waitSteps, Player blue, Player orange, float resultY, float resultV,
                   float& firstBlue, float& firstOrange) {
        sys.Reset(initial);
        float sumB = 0.0f, sumO = 0.0f;
        for (int i = 0; i < waitSteps; ++i) {
            auto r = sys.ComputeDetailed(initial, false);
            // Approach shaping is allowed before the first touch, but symmetric starts stay symmetric.
            CHECK(std::fabs(r.weighted_terms[0][k] - r.weighted_terms[1][k]) < 1e-4f,
                  "Kickoff approach reward is symmetric before the first touch");
        }
        auto first = sys.ComputeDetailed(MakeState({0, 0, 93}, {0, resultV, 0}, {blue, orange}), false);
        firstBlue = first.weighted_terms[0][k];
        firstOrange = first.weighted_terms[1][k];
        CHECK(std::fabs(first.total[0] + first.total[1]) < 1e-3f, "First kickoff touch is zero-sum");

        float outcomeB = 0.0f, outcomeO = 0.0f;
        for (int i = 0; i < 8; ++i) {
            auto r = sys.ComputeDetailed(MakeState({0, resultY, 93}, {0, resultV, 0}, {b, o}), false);
            outcomeB += r.weighted_terms[0][k];
            outcomeO += r.weighted_terms[1][k];
            CHECK(std::fabs(r.total[0] + r.total[1]) < 1e-3f, "Kickoff outcome is zero-sum");
        }
        for (int i = 0; i < 5; ++i) {
            auto r = sys.ComputeDetailed(MakeState({0, resultY, 93}, {0, resultV, 0}, {bt, o}), false);
            CHECK(r.weighted_terms[0][k] == 0.0f && r.weighted_terms[1][k] == 0.0f,
                  "Kickoff reward is not paid again later in the same episode");
        }
        sumB = firstBlue + outcomeB;
        sumO = firstOrange + outcomeO;
        return std::vector<float>{sumB, sumO};
    };

    float fb, fo;
    auto fast = run(27, bt, o, 500, 1400, fb, fo);
    const float fastFirst = fb;
    CHECK(fb > 0.0f && fo == 0.0f, "Blue first touch on kickoff pays Blue");
    CHECK(fast[0] > fb && fast[1] == 0.0f, "Winning kickoff into opponent half pays additional reward");

    run(50, bt, o, 500, 1400, fb, fo);
    CHECK(fastFirst > fb && fb > 0.0f, "Faster kickoff first touch pays more than a slow one");

    auto orange = run(27, b, ot, -500, -1400, fb, fo);
    CHECK(orange[1] > fo && orange[0] == 0.0f, "Orange wins a mirrored kickoff");
    CHECK(std::fabs(orange[1] - fast[0]) < 1e-3f, "Kickoff reward is symmetric for both teams");

    auto lost = run(27, bt, o, -500, -1400, fb, fo);
    const float lostFirst = fb;
    CHECK(lost[0] == lostFirst && lost[1] > 0.0f, "Kickoff winner is determined by where the ball goes");

    run(27, bt, ot, 0, 0, fb, fo);
    CHECK(fb > 0.0f && std::fabs(fb - fo) < 1e-3f, "Simultaneous symmetric kickoff contact is a tie");

    meta.scenario = ScenarioKind::GroundDribbleRecovery;
    auto drill = run(27, bt, o, 500, 1400, fb, fo);
    CHECK(drill[0] == 0.0f && drill[1] == 0.0f, "Non-kickoff drills pay no kickoff reward");

    meta.scenario = ScenarioKind::Kickoff;
    sys.Reset(initial);
    Player flip = b;
    flip.isFlipping = true; flip.hasFlipped = true; flip.isOnGround = false;
    auto noBall = sys.ComputeDetailed(MakeState({0, 0, 93}, {0, 0, 0}, {flip, o}), false);
    CHECK(noBall.weighted_terms[0][k] == 0.0f, "Flipping during kickoff without touching ball pays nothing");
    auto resetFirst = sys.ComputeDetailed(MakeState({0, 0, 93}, {0, 1000, 0}, {bt, o}), false);
    CHECK(resetFirst.weighted_terms[0][k] > 0.0f, "New kickoff episode enables kickoff reward again");
}

static void TestSustainedRoofDribble() {
    KitConfig cfg;
    cfg.LoadFromYaml("config.yaml");
    StatsTracker tracker;
    ZeroSumSoccerRewardSystem sys(cfg, &tracker);
    const int roof = (int)CoconutTerm::RoofDribble;
    const int push = (int)CoconutTerm::PossessionCarry;

    auto simulate = [&](Team team, float forwardOffset, float ballZ, float relativeSpeed,
                        float direction, int steps, bool reverseLater = false) {
        const float d = (team == Team::BLUE) ? 1.0f : -1.0f;
        Player b = MakeCar(1, Team::BLUE, {3000, 0, 17}, {0, 0, 0});
        Player o = MakeCar(2, Team::ORANGE, {3000, 1000, 17}, {0, 0, 0}, {0, -1, 0});
        Player& actor = (team == Team::BLUE) ? b : o;
        actor.pos = {0, 0, 17};
        actor = MakeCar(actor.carId, team, {0, 0, 17}, {0, d * 900 * direction, 0}, {0, d, 0});
        sys.Reset(MakeState({0, d * forwardOffset, ballZ}, {0, d * (900 * direction + relativeSpeed), 0}, {b, o}));
        std::vector<float> rewards;
        for (int i = 1; i <= steps; ++i) {
            float sign = (reverseLater && i > 12) ? -1.0f : 1.0f;
            float y;
            if (!reverseLater || i <= 12) y = d * direction * 60.0f * i;
            else {
                // Return toward the starting point, then retrace the same forward path.
                int j = i - 12;
                y = d * (720.0f + (j <= 6 ? -60.0f * j : -360.0f + 60.0f * (j - 6)));
                sign = j <= 6 ? -1.0f : 1.0f;
            }
            actor.pos = {0, y, 17};
            actor.vel = {0, d * direction * sign * 900.0f, 0};
            actor.ballTouchedStep = true;
            Vec bp{0, y + d * forwardOffset, ballZ};
            Vec bv{0, actor.vel.y + d * relativeSpeed, 0};
            auto r = sys.ComputeDetailed(MakeState(bp, bv, {b, o}), false);
            const int idx = (team == Team::BLUE) ? 0 : 1;
            rewards.push_back(r.weighted_terms[idx][roof]);
            CHECK(std::fabs(r.total[0] + r.total[1]) < 1e-3f, "Roof dribble reward remains zero-sum");
            if (r.weighted_terms[idx][roof] > 0.0f)
                CHECK(r.weighted_terms[idx][push] == 0.0f, "Roof dribble does not double-pay generic possession");
        }
        return rewards;
    };
    auto sum = [](const std::vector<float>& v) {
        float s = 0.0f;
        for (float x : v) s += x;
        return s;
    };

    auto blue = simulate(Team::BLUE, 20, 150, 0, 1, 12);
    float early = 0.0f;
    for (int i = 0; i < 5; ++i) early += blue[i];
    CHECK(early == 0.0f, "Roof dribble must be sustained before paying");
    CHECK(blue[5] > 0.0f && blue.back() > 0.0f, "Sustained roof dribble toward opponent net pays");
    CHECK(tracker.roof_dribbles.load() == 1, "Sustained roof dribble counted once");
    CHECK(tracker.roof_dribble_steps.load() == 7, "Sustained roof dribble steps are tracked");

    auto orange = simulate(Team::ORANGE, 20, 150, 0, 1, 12);
    CHECK(std::fabs(sum(orange) - sum(blue)) < 1e-3f, "Roof dribble is symmetric for Orange");

    const int64_t beforeRoof = tracker.roof_dribbles.load();
    const int64_t beforePush = tracker.ground_pushes.load();
    auto groundPush = simulate(Team::BLUE, 150, 93, 0, 1, 12);
    CHECK(sum(groundPush) == 0.0f, "Pushing ball along the ground is not a roof dribble");
    CHECK(tracker.roof_dribbles.load() == beforeRoof && tracker.ground_pushes.load() > beforePush,
          "Ground pushes and roof dribbles have separate counters");

    CHECK(sum(simulate(Team::BLUE, 140, 140, 0, 1, 12)) == 0.0f, "Ball in front of the car is not a roof dribble");
    CHECK(sum(simulate(Team::BLUE, 20, 260, 0, 1, 12)) == 0.0f, "Ball too high above car is not a roof dribble");
    CHECK(sum(simulate(Team::BLUE, 20, 150, 500, 1, 12)) == 0.0f, "High relative velocity is not a roof dribble");
    CHECK(sum(simulate(Team::BLUE, 20, 150, 0, -1, 12)) == 0.0f, "Roof carry away from opponent net pays nothing");

    auto longCarry = simulate(Team::BLUE, 20, 150, 0, 1, 65);
    CHECK(longCarry.back() == 0.0f && sum(longCarry) > 0.0f, "Roof dribble payout is capped per episode");

    auto retrace = simulate(Team::BLUE, 20, 150, 0, 1, 24, true);
    float retracePay = 0.0f;
    for (int i = 12; i < 24; ++i) retracePay += retrace[i];
    CHECK(retracePay == 0.0f, "Retracing a previous roof dribble does not pay again");
}

static void TestFullFieldDefensiveRecovery() {
    KitConfig cfg;
    cfg.LoadFromYaml("config.yaml");
    ZeroSumSoccerRewardSystem sys(cfg);
    const int k = (int)CoconutTerm::ShadowDefense;

    for (int team = 0; team < 2; ++team) {
        const float d = team == 0 ? 1.0f : -1.0f;
        const Team me = team == 0 ? Team::BLUE : Team::ORANGE;
        const Team them = team == 0 ? Team::ORANGE : Team::BLUE;
        auto state = [&](float carY, float ballY, float ballV, bool goal = false) {
            Player a = MakeCar(1, me, {0, d * carY, 17}, {0, 0, 0});
            Player b = MakeCar(2, them, {1800, d * (ballY - 2500), 17}, {0, 0, 0});
            return MakeState({0, d * ballY, 93}, {0, d * ballV, 0}, {a, b}, goal);
        };
        for (float ballY : {1800.0f, -1800.0f}) {
            auto start = state(ballY + 1200, ballY, -1200);
            auto back = state(ballY - 500, ballY, -1200);
            sys.Reset(start);
            auto retreat = sys.ComputeDetailed(back, false);
            CHECK(retreat.weighted_terms[0][k] > 0.5f, "Returning behind an incoming ball pays in either half and team");
            CHECK(std::fabs(retreat.total[0] + retreat.total[1]) < 1e-3f, "Defensive recovery is zero-sum");
            auto leave = sys.ComputeDetailed(start, false);
            CHECK(leave.weighted_terms[0][k] < -0.5f, "Moving past an incoming ball reverses defensive recovery reward");

            sys.Reset(start);
            auto attack = sys.ComputeDetailed(back, false);
            auto end = sys.ComputeDetailed(state(ballY - 500, ballY, -1200, true), true);
            const float discounted = attack.weighted_terms[0][k] + cfg.gae_gamma * end.weighted_terms[0][k];
            const float initial = ComputeDefensiveRecoveryPotential(start.players[0], start);
            CHECK(end.weighted_terms[0][k] == 0.0f, "End of episode does not refund defensive exposure");
            CHECK(std::fabs(discounted - (ComputeDefensiveRecoveryPotential(back.players[0], back) - initial)
                  * cfg.GetWeight("shadow_defense", 16.0f)) < 1e-3f,
                  "Defensive potential reflects the change in exposure");

            sys.Reset(state(ballY - 500, ballY, 0));
            auto onset = sys.ComputeDetailed(start, false);
            CHECK(onset.weighted_terms[0][k] < 0.0f, "A new counter with the defender out of position is negative");
            sys.Reset(state(ballY - 500, ballY, 0));
            auto covered = sys.ComputeDetailed(back, false);
            CHECK(covered.weighted_terms[0][k] == 0.0f, "Creating an attack gives a covered defender no bonus");
        }

        sys.Reset(state(2800, 1800, 1200));
        auto follow = sys.ComputeDetailed(state(1000, 1800, 1200), false);
        CHECK(follow.weighted_terms[0][k] == 0.0f, "No defensive shaping while the ball moves toward opponent net");

        sys.Reset(state(1300, 1800, -1200));
        auto demo = state(1300, 1800, -1200);
        demo.players[0].isDemoed = true;
        CHECK(ComputeDefensiveRecoveryPotential(demo.players[0], demo) < -0.99f,
              "Demolished car has no defensive position");
        auto parked = state(-4900, 1800, -1200);
        auto covering = state(1300, 1800, -1200);
        CHECK(ComputeDefensiveRecoveryPotential(parked.players[0], parked)
              < ComputeDefensiveRecoveryPotential(covering.players[0], covering),
              "Covering the incoming ball is better than parking in own net");

        // Cycling through threat onset and recovery repeatedly must remain bounded.
        auto a = state(2800, 1800, 1200);
        auto b = state(1300, 1800, -1200);
        sys.Reset(a);
        float cycle = 0.0f, discount = 1.0f;
        for (int i = 0; i < 40; ++i) {
            auto r = sys.ComputeDetailed((i % 2 == 0) ? b : a, false);
            cycle += discount * r.weighted_terms[0][k];
        }
        auto end = sys.ComputeDetailed(a, true);
        cycle += discount * end.weighted_terms[0][k];
        CHECK(std::fabs(cycle) < 1e-3f, "Repeated defensive threat cycles cannot farm reward");
    }
}


static void TestRoofFlickSpeedAndBoostChanges() {
    KitConfig cfg;
    cfg.LoadFromYaml("config.yaml");
    const int roof = (int)CoconutTerm::RoofDribble;
    const int flick = (int)CoconutTerm::Flick;
    const int stb = (int)CoconutTerm::SpeedTowardBall;
    const int boost = (int)CoconutTerm::BoostEconomy;

    CHECK(std::fabs(cfg.GetWeight("roof_dribble", 0.0f) - 11.0f) < 1e-4f, "roof_dribble weight is 11");
    CHECK(std::fabs(cfg.GetWeight("possession_carry", 0.0f) - 0.45f) < 1e-4f, "possession_carry weight is 0.45");
    CHECK(std::fabs(cfg.GetWeight("flick", 0.0f) - 10.0f) < 1e-4f, "flick weight is 10");

    // Longer roof carry pays more per step than the start of the carry.
    {
        ZeroSumSoccerRewardSystem sys(cfg);
        Player b = MakeCar(1, Team::BLUE, {0, 0, 17}, {0, 900, 0});
        Player o = MakeCar(2, Team::ORANGE, {3000, 3000, 17}, {0, 0, 0}, {0, -1, 0});
        sys.Reset(MakeState({0, 20, 150}, {0, 900, 0}, {b, o}));
        float earlyPay = 0.0f, latePay = 0.0f;
        for (int i = 1; i <= 40; ++i) {
            float y = 60.0f * i;
            b.pos = {0, y, 17};
            auto r = sys.ComputeDetailed(MakeState({0, y + 20, 150}, {0, 900, 0}, {b, o}), false);
            if (i == 7) earlyPay = r.weighted_terms[0][roof];
            if (i == 38) latePay = r.weighted_terms[0][roof];
            CHECK(std::fabs(r.total[0] + r.total[1]) < 1e-3f, "Duration-scaled roof reward stays zero-sum");
        }
        CHECK(earlyPay > 0.0f && latePay > earlyPay * 1.8f, "Longer roof carry pays more per step than a short one");
    }

    // Flat flick off the roof (low vertical ball speed, fast toward goal) pays; needs a roof carry first.
    auto flatFlick = [&](bool withCarry) {
        ZeroSumSoccerRewardSystem sys(cfg);
        Player b = MakeCar(1, Team::BLUE, {0, 500, 17}, {0, 900, 0});
        Player o = MakeCar(2, Team::ORANGE, {3000, 3500, 17}, {0, 0, 0}, {0, -1, 0});
        sys.Reset(MakeState({0, 510, 155}, {0, 900, 0}, {b, o}));
        if (withCarry) {
            for (int i = 1; i <= 8; ++i) {
                b.pos = {0, 500 + 60.0f * i, 17};
                sys.ComputeDetailed(MakeState({0, 520 + 60.0f * i, 155}, {0, 520 + 60.0f * i, 0}, {b, o}), false);
            }
        }
        Player bf = b;
        bf.isOnGround = false; bf.isFlipping = true; bf.hasFlipped = true; bf.ballTouchedStep = true;
        auto r = sys.ComputeDetailed(MakeState({bf.pos.x, bf.pos.y + 110, 200}, {0, 1900, 40}, {bf, o}), false);
        return r.weighted_terms[0][flick];
    };
    CHECK(flatFlick(true) > 0.0f, "Flat flick off a roof carry toward goal pays");
    CHECK(flatFlick(false) == 0.0f, "Flat flick without a preceding roof carry pays nothing");

    // Boost: holding boost gives no bonus; boosting at supersonic speed is not penalized.
    {
        ZeroSumSoccerRewardSystem sys(cfg);
        Player b = MakeCar(1, Team::BLUE, {0, -2000, 17}, {0, 2250, 0});
        Player o = MakeCar(2, Team::ORANGE, {0, 3000, 17}, {0, 0, 0}, {0, -1, 0});
        b.boost = 60.0f;
        sys.Reset(MakeState({0, 0, 93}, {0, 0, 0}, {b, o}));
        auto hold = sys.ComputeDetailed(MakeState({0, 0, 93}, {0, 0, 0}, {b, o}), false);
        CHECK(hold.weighted_terms[0][boost] == 0.0f, "Holding boost gives no boost_economy bonus");
        b.isSupersonic = true;
        b.lastControls.boost = 1.0f;
        b.boost = 55.0f;
        auto sup = sys.ComputeDetailed(MakeState({0, 0, 93}, {0, 0, 0}, {b, o}), false);
        CHECK(sup.weighted_terms[0][boost] >= 0.0f, "Boosting at supersonic speed is not penalized");
    }

    // Speed: fast attacking car gets more speed reward than a slow one; slow near ball is penalized.
    {
        auto speedTerm = [&](float v, float carY, float ballY, float ballVy) {
            ZeroSumSoccerRewardSystem sys(cfg);
            Player b = MakeCar(1, Team::BLUE, {0, carY, 17}, {0, v, 0});
            Player o = MakeCar(2, Team::ORANGE, {2500, 4000, 17}, {0, 0, 0}, {0, -1, 0});
            sys.Reset(MakeState({0, ballY, 93}, {0, ballVy, 0}, {b, o}));
            auto r = sys.ComputeDetailed(MakeState({0, ballY, 93}, {0, ballVy, 0}, {b, o}), false);
            return r.weighted_terms[0][stb];
        };
        float fast = speedTerm(2000.0f, -3000.0f, 0.0f, 0.0f);
        float mid = speedTerm(1100.0f, -3000.0f, 0.0f, 0.0f);
        CHECK(fast > mid, "Faster attacking car earns more speed reward");
        float slowNear = speedTerm(100.0f, -300.0f, 0.0f, 0.0f);
        CHECK(slowNear < 0.0f, "Sitting slow next to a non-threatening ball is penalized");
        float slowDefend = speedTerm(100.0f, -1500.0f, -1000.0f, -1500.0f);
        CHECK(slowDefend >= 0.0f, "No hesitation penalty while the ball threatens our net");
    }
}

int main() {
    TestZeroSumAndGoalPotential();
    TestPlainFlipGetsZeroReward();
    TestWallJumpWithoutBallIsNegativeOrZero();
    TestFlipResetGatedOnlyPaysWhenUsedOnBall();
    TestFlickPressureFlickWallPopAndShadow();
    TestShotsAndDefensiveClears();
    TestFullFieldDefensiveRecovery();
    TestKickoffRewards();
    TestSustainedRoofDribble();
    TestRoofFlickSpeedAndBoostChanges();
    std::cout << "Coconut tests finished: " << g_pass << " passed, " << g_fail << " failed.\n";
    return g_fail == 0 ? 0 : 1;
}
