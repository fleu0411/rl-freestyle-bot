#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/DefaultObs.h>

#include "CombinedReward.h"
#include "Config.h"
#include "FreestyleRewards.h"
#include "GeneralRewards.h"
#include "MovementRewards.h"
#include "WallTakeoffDetector.h"

using namespace RLGC;
using namespace Freestyle;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
        g_failed++; \
    } else { \
        g_passed++; \
    } \
} while (0)

static Player MakeCar(uint32_t id, Team team, Vec pos, Vec vel, Vec fwd = {0,1,0}, Vec up = {0,0,1}) {
    Player p;
    p.carId = id;
    p.team = team;
    p.pos = pos;
    p.vel = vel;
    p.angVel = {0, 0, 0};
    p.rotMat.forward = SafeUnit(fwd);
    p.rotMat.up = SafeUnit(up);
    p.rotMat.right = SafeUnit(p.rotMat.up.Cross(p.rotMat.forward));
    p.isOnGround = (pos.z <= 25.0f);
    for (int i = 0; i < 4; ++i) p.wheelsWithContact[i] = p.isOnGround;
    p.boost = 100.0f;
    p.isDemoed = false;
    p.hasJumped = false;
    p.isJumping = false;
    p.hasFlipped = false;
    p.hasDoubleJumped = false;
    p.isFlipping = false;
    p.ballTouchedStep = false;
    p.flipRelTorque = {0, 0, 0};
    return p;
}

static GameState MakeState(Vec ballPos, Vec ballVel, std::vector<Player> players, bool goalScored = false) {
    GameState gs;
    gs.ball.pos = ballPos;
    gs.ball.vel = ballVel;
    gs.ball.angVel = {0, 0, 0};
    gs.players = std::move(players);
    gs.goalScored = goalScored;
    gs.deltaTime = 8.0f / 120.0f;
    return gs;
}

static void TestConfigLoading() {
    KitConfig cfg;
    bool loaded = cfg.LoadFromYaml("config.yaml");
    CHECK(loaded, "config.yaml loads cleanly");
    CHECK(std::fabs(cfg.GetWeight("goal_scored") - 15.0f) < 1e-4f, "goal_scored weight == 15.0");
    CHECK(std::fabs(cfg.GetWeight("empty_wall_jump") - (-0.25f)) < 1e-4f, "empty_wall_jump weight == -0.25");
    CHECK(std::fabs(cfg.GetWeight("wave_dash") - 0.25f) < 1e-4f, "wave_dash weight == 0.25");
    CHECK(std::fabs(cfg.GetWeight("zap_dash") - 0.0f) < 1e-4f, "zap_dash weight == 0.0");
    CHECK(std::fabs(cfg.GetWeight("velocity_player_to_ball") - 0.25f) < 1e-4f, "velocity_player_to_ball weight == 0.25");
    CHECK(std::fabs(cfg.GetWeight("ground_dribble") - 0.40f) < 1e-4f, "ground_dribble weight == 0.40");
    CHECK(std::fabs(cfg.GetWeight("flick") - 2.50f) < 1e-4f, "flick weight == 2.50");
    CHECK(std::fabs(cfg.GetWeight("combo_dribble_reset") - 2.00f) < 1e-4f, "combo_dribble_reset == 2.0");
    CHECK(std::fabs(cfg.GetWeight("combo_takeoff_dribble") - 0.50f) < 1e-4f, "combo_takeoff_dribble == 0.5");
    CHECK(std::fabs(cfg.GetWeight("combo_takeoff_chain") - 2.50f) < 1e-4f, "combo_takeoff_chain == 2.5");
    CHECK(cfg.curriculum.GetStage(0) == 1, "stage 1 at 0 ts");
    CHECK(cfg.curriculum.GetStage(25000000) == 2, "stage 2 at 25M ts");
    CHECK(cfg.curriculum.GetStage(100000000) == 3, "stage 3 at 100M ts");
    CHECK(cfg.curriculum.GetStage(350000000) == 4, "stage 4 at 350M ts");
}

static void TestWallTakeoffAndEmptyJump() {
    WallTakeoffConfig wcfg;
    WallTakeoffDetector det(8.0f / 120.0f, wcfg);
    std::unordered_map<uint32_t, float> mults{{1, 1.0f}};
    std::unordered_map<uint32_t, WallRewardTerms> terms;
    std::unordered_map<uint32_t, WallRewardEvents> evs;

    // 1. Valid wall takeoff: car on right wall (x=4080, up=-x), touches ball, jumps off, follows 0.4s (6 steps)
    Player p0 = MakeCar(1, Team::BLUE, {4080, 0, 600}, {0, 400, 400}, {0, 0.7f, 0.7f}, {-1, 0, 0});
    p0.isOnGround = true;
    GameState s0 = MakeState({4000, 50, 650}, {0, 400, 400}, {p0});
    det.Reset(s0);

    // Touch on wall
    p0.ballTouchedStep = true;
    GameState s1 = MakeState({3980, 80, 680}, {-150, 400, 420}, {p0});
    det.Compute(s1, mults, terms, evs);
    CHECK(evs[1].wall_takeoff == 0, "wall_takeoff not paid immediately on touch");

    // Jump off wall & follow for 6 steps (0.4s)
    int paidCount = 0;
    for (int step = 0; step < 8; ++step) {
        Player pa = MakeCar(1, Team::BLUE, {3980.0f - step * 35.0f, 120.0f + step * 30.0f, 700.0f + step * 25.0f},
                            {-300, 400, 350}, {-0.5f, 0.6f, 0.6f}, {0, 0, 1});
        pa.isOnGround = false;
        pa.hasJumped = true;
        pa.isJumping = (step == 0);
        pa.ballTouchedStep = (step == 3);
        Vec bpos = {3900.0f - step * 35.0f, 160.0f + step * 30.0f, 750.0f + step * 25.0f};
        Vec bvel = {-300, 400, 350};
        det.Compute(MakeState(bpos, bvel, {pa}), mults, terms, evs);
        paidCount += evs[1].wall_takeoff;
    }
    CHECK(paidCount == 1, "valid wall takeoff pays exactly once");

    // 2. Empty wall jump far from ball -> triggers empty_wall_jump penalty after grace (0.6s = 9 steps)
    WallTakeoffDetector det2(8.0f / 120.0f, wcfg);
    Player pw = MakeCar(1, Team::BLUE, {4080, 0, 600}, {0, 300, 200}, {0, 1, 0}, {-1, 0, 0});
    pw.isOnGround = true;
    det2.Reset(MakeState({-2000, 0, 200}, {0, 0, 0}, {pw}));
    int penCount = 0;
    for (int step = 0; step < 12; ++step) {
        Player pj = MakeCar(1, Team::BLUE, {3980.0f - step * 40.0f, 50.0f * step, 620.0f},
                            {-300, 300, 50}, {-1, 0, 0}, {0, 0, 1});
        pj.isOnGround = false;
        pj.hasJumped = true;
        det2.Compute(MakeState({-2000, 0, 200}, {0, 0, 0}, {pj}), mults, terms, evs);
        penCount += evs[1].empty_wall_jump;
    }
    CHECK(penCount == 1, "empty wall jump far from ball triggers penalty once");
}

static void TestWaveDashAndFlipResetAndCombos() {
    // Wave dash test
    MovementRewards mov(8.0f / 120.0f);
    std::unordered_map<uint32_t, MovementTerms> mTerms;
    std::unordered_map<uint32_t, MovementEvents> mEvs;

    Player pAir = MakeCar(1, Team::BLUE, {0, 0, 100}, {0, 800, -150}, {0, 1, 0}, {0, 0, 1});
    pAir.isOnGround = false;
    mov.Reset(MakeState({0, 2000, 93}, {0, 0, 0}, {pAir}));

    Player pFlip = pAir;
    pFlip.isFlipping = true;
    pFlip.hasFlipped = true;
    pFlip.pos.z = 80.0f;
    mov.Compute(MakeState({0, 2000, 93}, {0, 0, 0}, {pFlip}), mTerms, mEvs);

    Player pLand = MakeCar(1, Team::BLUE, {0, 100, 17}, {0, 1300, 0}, {0, 1, 0}, {0, 0, 1});
    pLand.isOnGround = true;
    pLand.hasFlipped = true;
    mov.Compute(MakeState({0, 2000, 93}, {0, 0, 0}, {pLand}), mTerms, mEvs);
    CHECK(mEvs[1].wave_dash == 1 && mTerms[1].wave_dash > 0.5f, "wave dash detected cleanly");

    // Flip reset + multi-reset + maktuf + combo_dribble_reset
    FreestyleRewards fs(8.0f / 120.0f);
    std::unordered_map<uint32_t, float> mults{{1, 1.0f}};
    std::unordered_map<uint32_t, FreestyleTerms> fTerms;
    std::unordered_map<uint32_t, FreestyleEvents> fEvs;

    Player pa = MakeCar(1, Team::BLUE, {0, 0, 800}, {0, 600, 200}, {0, 1, 0}, {0, 0, 1});
    pa.isOnGround = false;
    pa.hasJumped = true;
    pa.hasDoubleJumped = true; // no flip initially
    fs.Reset(MakeState({0, 120, 920}, {0, 620, 220}, {pa}));

    // 7 air-dribble steps with initial own touch
    for (int i = 0; i < 8; ++i) {
        Player p = MakeCar(1, Team::BLUE, {0, 50.0f * i, 820.0f + 10.0f * i}, {0, 620, 200}, {0, 1, 0}, {0, 0, 1});
        p.isOnGround = false;
        p.hasJumped = true;
        p.hasDoubleJumped = true;
        p.ballTouchedStep = (i == 0);
        fs.Compute(MakeState({0, 50.0f * i + 120.0f, 920.0f + 10.0f * i}, {0, 640, 220}, {p}), mults, fTerms, fEvs);
    }

    // Now upside-down reset under ball lifting ball
    Player pReset = MakeCar(1, Team::BLUE, {0, 420, 900}, {0, 620, 200}, {0, 1, 0}, {0, 0, -1});
    pReset.isOnGround = false;
    pReset.hasJumped = false; // RocketSim clears hasJumped on flip reset
    pReset.hasDoubleJumped = false;
    pReset.hasFlipped = false;
    pReset.ballTouchedStep = true;
    fs.Compute(MakeState({0, 480, 1000}, {0, 650, 450}, {pReset}), mults, fTerms, fEvs);

    CHECK(fEvs[1].flip_reset == 1, "flip reset detected");
    CHECK(fEvs[1].maktuf == 1, "maktuf reset detected when upside down lifting ball");
    CHECK(fEvs[1].combo_dribble_reset == 1, "combo_dribble_reset paid after sustained air dribble + reset");
}

static void TestSpaceAnnealZeroSumAndObsAction() {
    KitConfig cfg;
    StatsTracker stats;
    FreestyleRewardSystem sys(cfg, &stats, nullptr);

    CHECK(std::fabs(sys.GetAnnealFactor(0) - 1.0f) < 1e-4f, "anneal 1.0 before 50M");
    CHECK(std::fabs(sys.GetAnnealFactor(275000000) - (0.5f * (1.0f + cfg.reward_schedule.shaping_min_factor))) < 1e-3f, "anneal midpoint matches config");
    CHECK(std::fabs(sys.GetAnnealFactor(600000000) - cfg.reward_schedule.shaping_min_factor) < 1e-4f, "anneal reaches min_factor after 500M");

    // Space awareness: opponent far -> 1.5x, opponent close -> 0.25x
    Player p1 = MakeCar(1, Team::BLUE, {0, 0, 17}, {0, 0, 0});
    Player pFar = MakeCar(2, Team::ORANGE, {0, 3500, 17}, {0, 0, 0});
    auto mFar = ComputeSpaceMultipliers(MakeState({0, 0, 93}, {0, 0, 0}, {p1, pFar}), cfg.space_awareness);
    CHECK(std::fabs(mFar.freestyle[1] - 1.50f) < 1e-4f, "freestyle mult 1.50 when opponent far");

    Player pClose = MakeCar(2, Team::ORANGE, {0, 500, 17}, {0, 0, 0});
    auto mClose = ComputeSpaceMultipliers(MakeState({0, 0, 93}, {0, 0, 0}, {p1, pClose}), cfg.space_awareness);
    CHECK(std::fabs(mClose.freestyle[1] - 0.25f) < 1e-4f, "freestyle mult 0.25 when opponent close");
    CHECK(std::fabs(mClose.pressure[1] - 1.60f) < 1e-4f, "pressure mult 1.60 when opponent close");

    // DefaultObs (89 dims for 1v1) & DefaultAction (90 actions)
    DefaultObs obs;
    DefaultAction act;
    GameState gs = MakeState({0, 0, 93}, {0, 0, 0}, {p1, pFar});
    FList v = obs.BuildObs(gs.players[0], gs);
    CHECK(v.size() == 89, "DefaultObs 1v1 produces 89 floats");
    CHECK(act.GetActionAmount() == 90, "DefaultAction produces 90 actions");
}

static void TestGroundFlipNotDashAndCoreGameplayRewards() {
    // 1. Plain ground flip / speedflip MUST get zero dash reward and zero dash events
    MovementRewards mov(8.0f / 120.0f);
    std::unordered_map<uint32_t, MovementTerms> mTerms;
    std::unordered_map<uint32_t, MovementEvents> mEvs;

    Player p0 = MakeCar(1, Team::BLUE, {0, 0, 17}, {0, 900, 0}, {0, 1, 0}, {0, 0, 1});
    p0.isOnGround = true;
    mov.Reset(MakeState({0, 3000, 93}, {0, 0, 0}, {p0}));

    // Step 1: jump off ground upward
    Player p1 = MakeCar(1, Team::BLUE, {0, 60, 45}, {0, 950, 290}, {0, 1, 0}, {0, 0, 1});
    p1.isOnGround = false;
    p1.hasJumped = true;
    mov.Compute(MakeState({0, 3000, 93}, {0, 0, 0}, {p1}), mTerms, mEvs);

    // Step 2: trigger forward speedflip while moving upward/level
    Player p2 = MakeCar(1, Team::BLUE, {0, 130, 80}, {0, 1450, 180}, {0, 1, -0.2f}, {0, 0.2f, 0.98f});
    p2.isOnGround = false;
    p2.hasJumped = true;
    p2.isFlipping = true;
    p2.hasFlipped = true;
    mov.Compute(MakeState({0, 3000, 93}, {0, 0, 0}, {p2}), mTerms, mEvs);

    // Steps 3-6: mid-air flip arc
    int totalDashEv = 0;
    float totalDashRew = 0.0f;
    for (int s = 0; s < 4; ++s) {
        Player pm = MakeCar(1, Team::BLUE, {0, 220.0f + s * 100.0f, 95.0f - s * 15.0f}, {0, 1500, -100}, {0, 1, -0.15f}, {0, 0, 1});
        pm.isOnGround = false;
        pm.hasFlipped = true;
        mov.Compute(MakeState({0, 3000, 93}, {0, 0, 0}, {pm}), mTerms, mEvs);
        totalDashEv += mEvs[1].wave_dash + mEvs[1].zap_dash + mEvs[1].wall_dash + mEvs[1].chain_dash;
        totalDashRew += mTerms[1].wave_dash + mTerms[1].zap_dash + mTerms[1].wall_dash + mTerms[1].chain_dash;
    }

    // Step 7: land nose-down after normal speedflip, then flip again 2 steps later
    Player pLand = MakeCar(1, Team::BLUE, {0, 650, 17}, {0, 1500, 0}, {0, 0.98f, -0.18f}, {0, 0.18f, 0.98f});
    pLand.isOnGround = true;
    pLand.hasFlipped = false;
    mov.Compute(MakeState({0, 3000, 93}, {0, 0, 0}, {pLand}), mTerms, mEvs);
    totalDashEv += mEvs[1].wave_dash + mEvs[1].zap_dash + mEvs[1].wall_dash + mEvs[1].chain_dash;
    totalDashRew += mTerms[1].wave_dash + mTerms[1].zap_dash + mTerms[1].wall_dash + mTerms[1].chain_dash;

    // Immediate second ground flip (previously farmed zap_dash!)
    Player pFlip2 = MakeCar(1, Team::BLUE, {0, 760, 22}, {0, 1950, 50}, {0, 1, 0}, {0, 0, 1});
    pFlip2.isOnGround = true;
    pFlip2.isFlipping = true;
    pFlip2.hasFlipped = true;
    mov.Compute(MakeState({0, 3000, 93}, {0, 0, 0}, {pFlip2}), mTerms, mEvs);
    totalDashEv += mEvs[1].wave_dash + mEvs[1].zap_dash + mEvs[1].wall_dash + mEvs[1].chain_dash;
    totalDashRew += mTerms[1].wave_dash + mTerms[1].zap_dash + mTerms[1].wall_dash + mTerms[1].chain_dash;

    CHECK(totalDashEv == 0 && totalDashRew == 0.0f, "plain ground flip / speedflip gets zero dash reward and zero dash events");

    // 2. Real wall dash on vertical wall
    MovementRewards movW(8.0f / 120.0f);
    Player pw0 = MakeCar(1, Team::BLUE, {4085, 0, 500}, {0, 800, 0}, {0, 1, 0}, {-1, 0, 0});
    pw0.isOnGround = true;
    movW.Reset(MakeState({0, 2000, 93}, {0, 0, 0}, {pw0}));

    Player pw1 = pw0;
    pw1.isFlipping = true;
    pw1.hasFlipped = true;
    movW.Compute(MakeState({0, 2000, 93}, {0, 0, 0}, {pw1}), mTerms, mEvs);

    Player pw2 = MakeCar(1, Team::BLUE, {4085, 100, 500}, {0, 1300, 0}, {0, 1, 0}, {-1, 0, 0});
    pw2.isOnGround = true;
    pw2.hasFlipped = true;
    movW.Compute(MakeState({0, 2000, 93}, {0, 0, 0}, {pw2}), mTerms, mEvs);
    CHECK(mEvs[1].wall_dash == 1 && mTerms[1].wall_dash > 0.5f, "real wall dash on vertical wall is detected");

    // 3. Core gameplay: velocity_player_to_ball, ground_dribble, flick, save_or_clear
    GeneralRewards gen(8.0f / 120.0f);
    std::unordered_map<uint32_t, float> pmult{{1, 1.0f}};
    std::unordered_map<uint32_t, GeneralTerms> gTerms;
    std::unordered_map<uint32_t, GeneralEvents> gEvs;

    // Car driving toward ball -> positive velocity_player_to_ball
    Player pc = MakeCar(1, Team::BLUE, {0, -1000, 17}, {0, 1400, 0}, {0, 1, 0}, {0, 0, 1});
    pc.isOnGround = true;
    gen.Reset(MakeState({0, 0, 93}, {0, 0, 0}, {pc}));
    gen.Compute(MakeState({0, 0, 93}, {0, 0, 0}, {pc}), pmult, gTerms, &gEvs);
    CHECK(gTerms[1].velocity_player_to_ball > 0.5f, "velocity_player_to_ball positive when moving toward ball");

    // Ground dribble on roof moving toward orange goal (+Y)
    Player pd = MakeCar(1, Team::BLUE, {0, 500, 17}, {0, 900, 0}, {0, 1, 0}, {0, 0, 1});
    pd.isOnGround = true;
    gen.Compute(MakeState({0, 520, 155}, {0, 920, 0}, {pd}), pmult, gTerms, &gEvs);
    CHECK(gEvs[1].ground_dribble == 1 && gTerms[1].ground_dribble > 0.2f, "ground_dribble rewarded when carrying ball toward goal");

    // Flick right after dribble: dodge + touch launching ball forward & upward toward goal
    Player pf = MakeCar(1, Team::BLUE, {0, 600, 45}, {0, 950, 150}, {0, 1, 0}, {0, 0, 1});
    pf.isOnGround = false;
    pf.isFlipping = true;
    pf.hasFlipped = true;
    pf.ballTouchedStep = true;
    gen.Compute(MakeState({0, 650, 210}, {0, 1850, 550}, {pf}), pmult, gTerms, &gEvs);
    CHECK(gEvs[1].flick == 1 && gTerms[1].flick > 0.5f, "flick rewarded when dodging off dribble to launch ball toward goal");

    // Save / defensive clear: ball heading toward own goal (-Y for Blue) in defensive third, redirected away
    GeneralRewards genSave(8.0f / 120.0f);
    Player ps = MakeCar(1, Team::BLUE, {0, -4000, 17}, {0, 600, 0}, {0, 1, 0}, {0, 0, 1});
    ps.isOnGround = true;
    genSave.Reset(MakeState({0, -3900, 110}, {0, -1200, 0}, {ps}));
    ps.ballTouchedStep = true;
    genSave.Compute(MakeState({0, -3900, 130}, {0, 900, 200}, {ps}), pmult, gTerms, &gEvs);
    CHECK(gEvs[1].save_or_clear == 1 && gTerms[1].save_or_clear > 0.5f, "save_or_clear rewarded when redirecting threat away from own goal");
}

int main() {
    TestConfigLoading();
    TestWallTakeoffAndEmptyJump();
    TestWaveDashAndFlipResetAndCombos();
    TestSpaceAnnealZeroSumAndObsAction();
    TestGroundFlipNotDashAndCoreGameplayRewards();

    std::cout << "Tests finished: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
