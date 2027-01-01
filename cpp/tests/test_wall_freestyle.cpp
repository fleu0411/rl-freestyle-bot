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
        CHECK(rSum > 20.0f && rSum < 200.0f && rew.ep_r_chain <= 71.0f, "Air dribble chain pays positive but respects anti-exploit cap");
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


    // 7. Rolling curriculum gates: every stage requires consistent 70% success.
    {
        WallFreestyleConfig cfg;
        cfg.min_steps_stage_c = 120000000; // Keep the synthetic test shorter; production default remains configurable.
        const int64_t M = 1000000;

        struct Feed {
            int episodes = 1000;
            int a1 = 700, a2 = 700, chain5 = 700, nobounce = 700, reset = 700;
            float placement = 0.5f;
        };
        auto add = [](WallFreestyleStats& st, const Feed& f, int v = 0) {
            st.total_episodes.fetch_add(f.episodes);
            auto& c = st.gate_counts[v];
            c[GM_EPISODES].fetch_add(f.episodes);
            c[GM_A1].fetch_add(f.a1);
            c[GM_A2].fetch_add(f.a2);
            c[GM_CHAIN5].fetch_add(f.chain5);
            c[GM_NOBOUNCE].fetch_add(f.nobounce);
            st.no_bounce_dribble_goals.fetch_add(f.nobounce);
            c[GM_NOBOUNCE_PLACEMENT].fetch_add((int64_t)std::llround(f.nobounce * f.placement * 1000.0f));
            c[GM_RESET_TOUCH].fetch_add(f.reset);
        };
        Feed bad;
        bad.a1 = bad.a2 = bad.chain5 = bad.nobounce = bad.reset = 0;
        auto start = [&](WallFreestyleStats& st, int stage) {
            st.curriculum_stage.store(stage);
            st.stage_enter_ts = 0;
            st.MaybeAdvanceStage(cfg, 0);
        };
        // Fill a long period and see whether the stage advances.
        auto run = [&](int stage, const Feed& f, int end = 200) {
            WallFreestyleStats st;
            start(st, stage);
            for (int t = 10; t <= end && st.curriculum_stage.load() == stage; t += 10) {
                add(st, f);
                st.MaybeAdvanceStage(cfg, t * M);
            }
            return st.curriculum_stage.load();
        };

        Feed good;
        CHECK(run(0, good) == 1, "A -> B advances at exactly 70%");
        CHECK(run(1, good) == 2, "B -> C advances at exactly 70% and placement 0.5");
        CHECK(run(2, good) == 3, "C -> D advances at exactly 70%");
        CHECK(run(3, good) == 3, "Stage D is final");
        {
            Feed f = good; f.a1 = 699; f.a2 = 699;
            CHECK(run(0, f) == 0, "A blocked below 70% controlled touches");
            f = good; f.a2 = 699;
            CHECK(run(0, f) == 0, "A blocked below 70% two-touch close chains");
            f = good; f.chain5 = 699;
            CHECK(run(1, f) == 1, "B blocked below 70% five-touch chains");
            f = good; f.nobounce = 699;
            CHECK(run(1, f) == 1, "B blocked below 70% no-bounce goals");
            f = good; f.placement = 0.49f;
            CHECK(run(1, f) == 1, "B blocked when no-bounce goal placement is below 0.5");
            f = good; f.reset = 699;
            CHECK(run(2, f) == 2, "C blocked below 70% reset follow-ups");
            f = good; f.nobounce = 699;
            CHECK(run(2, f) == 2, "C blocked when no-bounce goals decay below 70%");
        }

        for (int stage = 0; stage < 3; ++stage) {
            WallFreestyleConfig c = cfg;
            c.min_steps_stage_a = 0;
            c.min_steps_stage_b = 0;
            c.min_steps_stage_c = 0;
            WallFreestyleStats st;
            st.curriculum_stage.store(stage);
            st.MaybeAdvanceStage(c, 100 * M);
            add(st, good); st.MaybeAdvanceStage(c, 110 * M);
            CHECK(st.bc_consecutive_checks == 0, "No check passes before minimum observed window");
            add(st, good); st.MaybeAdvanceStage(c, 120 * M);
            CHECK(st.bc_consecutive_checks == 1 && st.curriculum_stage.load() == stage, "First passing check does not advance");
            add(st, good); st.MaybeAdvanceStage(c, 130 * M);
            CHECK(st.bc_consecutive_checks == 2 && st.curriculum_stage.load() == stage, "Second passing check does not advance");

            WallFreestyleStats interrupted;
            interrupted.curriculum_stage.store(stage);
            interrupted.MaybeAdvanceStage(c, 100 * M);
            add(interrupted, good); interrupted.MaybeAdvanceStage(c, 120 * M);
            add(interrupted, good); interrupted.MaybeAdvanceStage(c, 130 * M);
            Feed manyBad = bad; manyBad.episodes = 20000;
            add(interrupted, manyBad); interrupted.MaybeAdvanceStage(c, 140 * M);
            CHECK(interrupted.bc_consecutive_checks == 0 && interrupted.curriculum_stage.load() == stage,
                  "Failed check resets the streak in every stage");

            add(st, good); st.MaybeAdvanceStage(c, 140 * M);
            CHECK(st.curriculum_stage.load() == stage + 1, "Third passing check spanning 20M advances");
        }

        {
            WallFreestyleStats st; start(st, 0);
            for (int t = 10; t <= 30; t += 10) { add(st, good); st.MaybeAdvanceStage(cfg, t * M); }
            CHECK(st.curriculum_stage.load() == 0, "A respects minimum training steps");
            add(st, good); st.MaybeAdvanceStage(cfg, 40 * M);
            CHECK(st.curriculum_stage.load() == 1, "A advances once minimum steps are met");

            WallFreestyleStats sb; start(sb, 1);
            for (int t = 10; t <= 110; t += 10) { add(sb, good); sb.MaybeAdvanceStage(cfg, t * M); }
            CHECK(sb.curriculum_stage.load() == 1, "B respects 120M minimum steps");
            add(sb, good); sb.MaybeAdvanceStage(cfg, 120 * M);
            CHECK(sb.curriculum_stage.load() == 2, "B advances after 120M sustained success");
        }
        {
            WallFreestyleConfig c = cfg;
            c.curriculum_check_interval = 2 * M;
            c.min_steps_stage_a = 0;
            WallFreestyleStats st; st.MaybeAdvanceStage(c, 0);
            for (int t = 2; t <= 38; t += 2) { add(st, good); st.MaybeAdvanceStage(c, t * M); }
            CHECK(st.curriculum_stage.load() == 0, "Frequent checks still need to span 20M steps");
            add(st, good); st.MaybeAdvanceStage(c, 40 * M);
            CHECK(st.curriculum_stage.load() == 1, "Advances when frequent passing checks span 20M");
        }
        {
            // Recent decline overrides good cumulative history, and recent improvement replaces bad history.
            WallFreestyleConfig c = cfg;
            c.auto_advance = true;
            c.min_steps_stage_a = 1000 * M;
            WallFreestyleStats st; st.MaybeAdvanceStage(c, 0);
            for (int t = 10; t <= 200; t += 10) { add(st, good); st.MaybeAdvanceStage(c, t * M); }
            for (int t = 210; t <= 250; t += 10) { add(st, bad); st.MaybeAdvanceStage(c, t * M); }
            c.min_steps_stage_a = 40 * M;
            for (int t = 260; t <= 280; t += 10) { add(st, bad); st.MaybeAdvanceStage(c, t * M); }
            CHECK(st.curriculum_stage.load() == 0 && st.GetRolling(280 * M).Rate(GM_A1) == 0.0,
                  "Rolling window discards old good history");
            for (int t = 290; t <= 350; t += 10) { add(st, good); st.MaybeAdvanceStage(c, t * M); }
            CHECK(st.curriculum_stage.load() == 1, "Recent improvement advances despite poor cumulative history");
        }
        {
            std::filesystem::path dir = "/tmp/test_wall_freestyle_gate";
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
            auto conf = (dir / "config.yaml").string();
            {
                std::ofstream f(conf);
                f << "training:\n  device: cuda\n curriculum_fake: 1\n"
                  << "curriculum_gates:\n  a_controlled_touch: 0.65 # tuned\n  b_chain5: 0.8\n  c_reset_touch: 0.75\n  close_distance: 350\n  required_checks: 4\n"
                  << "rlbot:\n  a_controlled_touch: 0.1\n";
            }
            WallFreestyleConfig loaded;
            LoadWallCurriculumConfig(conf, loaded);
            CHECK(std::fabs(loaded.gate_a1_rate - 0.65) < 1e-9 && std::fabs(loaded.gate_b_chain5_rate - 0.8) < 1e-9 &&
                  std::fabs(loaded.gate_c_reset_touch_rate - 0.75) < 1e-9 && loaded.close_distance == 350.0f &&
                  loaded.gate_required_checks == 4, "Curriculum thresholds load from config");
            WallFreestyleStats tuned; tuned.MaybeAdvanceStage(loaded, 0);
            Feed f = good; f.a1 = 660; f.a2 = 700;
            for (int t = 10; t <= 40; t += 10) { add(tuned, f); tuned.MaybeAdvanceStage(loaded, t * M); }
            CHECK(tuned.curriculum_stage.load() == 0 && tuned.bc_consecutive_checks == 3, "Configured check count is enforced");
            add(tuned, f); tuned.MaybeAdvanceStage(loaded, 50 * M);
            CHECK(tuned.curriculum_stage.load() == 1, "Configured thresholds change advancement");

            for (const char* invalid : {"curriculum_gates:\n  a_controlled_touch: 1.5\n",
                                        "curriculum_gates:\n  a_controled_touch: 0.7\n"}) {
                { std::ofstream out(conf); out << invalid; }
                bool threw = false;
                try { WallFreestyleConfig x; LoadWallCurriculumConfig(conf, x); }
                catch (const std::exception&) { threw = true; }
                CHECK(threw, "Invalid curriculum config is rejected");
            }

            WallFreestyleStats st;
            st.data_dir = dir;
            st.curriculum_stage.store(1);
            st.stage_enter_ts = 5 * M;
            st.GetRolling(10 * M);
            Feed v0 = bad; v0.episodes = 500; v0.a1 = 500; v0.a2 = 250; v0.chain5 = 100;
            v0.nobounce = 250; v0.placement = 0.6f; v0.reset = 50;
            add(st, v0, 2);
            Feed v1 = bad; v1.episodes = 500;
            add(st, v1, 1);
            st.gate_counts[2][GM_POGO].fetch_add(500);
            st.WriteStats(dir, 30 * M, 200000, "test");
            for (const char* name : {"training_stats.json", "freestyle_stats.jsonl"}) {
                std::ifstream in(dir / name);
                std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                CHECK(all.find("\"no_bounce_dribble_goal_rate\":0.2500") != std::string::npos, "Stats contain rolling no_bounce_dribble_goal_rate");
                CHECK(all.find("\"gate_a1_rate\":0.5000") != std::string::npos &&
                      all.find("\"gate_a2_rate\":0.2500") != std::string::npos &&
                      all.find("\"chain5_rate\":0.1000") != std::string::npos &&
                      all.find("\"nobounce_goal_rate\":0.2500") != std::string::npos &&
                      all.find("\"reset_touch_rate\":0.0500") != std::string::npos &&
                      all.find("\"good_placement_goal_rate\":") != std::string::npos,
                      "Both stats files contain all gate rates");
                size_t under = all.find("\"UnderBallAir\":{\"episodes\":500,\"gate_a1_rate\":1.0000");
                size_t rolling = all.find("\"RollingUpWall\":{\"episodes\":500,\"gate_a1_rate\":0.0000");
                CHECK(under != std::string::npos && rolling != std::string::npos &&
                      all.find("\"PoppedOffWall\"") != std::string::npos &&
                      all.find("\"NearWallMidAir\"") != std::string::npos,
                      "Stats break down rates by start variant");
                CHECK(all.find("\"stage_d_advanced_reached\":{") != std::string::npos &&
                      all.find("\"advanced_pogo_rate\":false") != std::string::npos,
                      "Advanced move reporting checks the 70% threshold");
            }
            WallFreestyleStats restored;
            restored.data_dir = dir;
            CHECK(restored.LoadCurriculum(40 * M) && restored.curriculum_stage.load() == 1 && restored.stage_enter_ts == 5 * M,
                  "Curriculum stage persists across restarts under current gates");
            { std::ofstream out(dir / "curriculum_state.txt"); out << "2 5\n"; }
            WallFreestyleStats legacy; legacy.data_dir = dir;
            CHECK(legacy.LoadCurriculum(40 * M) && legacy.curriculum_stage.load() == 0 && legacy.stage_enter_ts == 40 * M,
                  "Stage reached under old gates returns to A");
            { std::ofstream out(dir / "curriculum_state.txt"); out << "0 5\n"; }
            WallFreestyleStats legacyA; legacyA.data_dir = dir;
            CHECK(legacyA.LoadCurriculum(40 * M) && legacyA.curriculum_stage.load() == 0,
                  "Legacy stage A remains A");
            std::filesystem::remove_all(dir);
        }
    }

    // 8. No-bounce air dribble goal bonus
    {
        CHECK(IsNoBounceDribbleGoal(true, false, 3, 0.5f), "Clean 3-touch goal qualifies");
        CHECK(!IsNoBounceDribbleGoal(true, true, 3, 0.5f), "Goal after bounce does not qualify");
        CHECK(!IsNoBounceDribbleGoal(true, false, 2, 0.5f), "Two-touch goal does not qualify");
        CHECK(!IsNoBounceDribbleGoal(false, false, 4, 0.5f), "No goal does not qualify");
        CHECK(!IsNoBounceDribbleGoal(true, false, 4, 4.0f), "Stale dribble does not qualify");

        WallFreestyleConfig cfg;
        float b3c = NoBounceDribbleGoalBonus(cfg, 1, true, false, 3, 0.0f);
        float b3t = NoBounceDribbleGoalBonus(cfg, 1, true, false, 3, 1.0f);
        float b5c = NoBounceDribbleGoalBonus(cfg, 1, true, false, 5, 0.0f);
        CHECK(b3c > 0.0f && b3t > b3c && b5c > b3c, "Bonus scales with chain length and placement");
        CHECK(NoBounceDribbleGoalBonus(cfg, 1, true, false, 20, 1.0f) == NoBounceDribbleGoalBonus(cfg, 1, true, false, 10, 1.0f), "Bonus chain scaling is capped");
        CHECK(NoBounceDribbleGoalBonus(cfg, 1, true, false, 10, 1.0f) > NoBounceDribbleGoalBonus(cfg, 1, true, false, 6, 1.0f), "Bonus still grows beyond six touches");
        CHECK(NoBounceDribbleGoalBonus(cfg, 0, true, false, 4, 1.0f) == 0.0f, "No bonus in stage A");
        CHECK(NoBounceDribbleGoalBonus(cfg, 1, true, true, 4, 1.0f) == 0.0f, "No bonus for weak roller");

        WallFreestyleConfig noBonus = cfg;
        noBonus.w_no_bounce_dribble_goal = 0.0f;

        // Runs an episode and returns the difference in total reward versus the same episode with the bonus disabled,
        // also checking that the episode counter records the clean goal.
        auto run = [&](int stage, int touches, bool bounce, float goalX, float goalZ, bool repeatGoal, bool* counted, bool weak) {
            auto one = [&](const WallFreestyleConfig& c, WallFreestyleStats& st) {
                st.curriculum_stage.store(stage);
                WallFreestyleRewardSystem rew(c, &st);
                auto init = MakeState(Vec(0, 3000, 700), Vec(0, 400, 100), Vec(0, 2850, 650), Vec(0, 400, 100));
                rew.Reset(init);
                float total = 0.0f;
                for (int k = 0; k < touches; ++k) {
                    Vec v = weak ? Vec(0, 400, 50) : Vec(0, 1000, 200);
                    auto ts = MakeState(Vec(0, 3200 + k * 100, 700), v, Vec(0, 3060 + k * 100, 650), Vec(0, 800, 100), false, true, false, true);
                    total += rew.GetReward(ts.players[0], ts, false);
                    auto idle = MakeState(Vec(0, 3200 + k * 100, 700), v, Vec(0, 3060 + k * 100, 650), Vec(0, 800, 100));
                    total += rew.GetReward(idle.players[0], idle, false);
                }
                if (bounce) {
                    auto ground = MakeState(Vec(0, 4500, 100), Vec(0, 1000, 100), Vec(0, 4000, 650), Vec(0, 800, 100));
                    total += rew.GetReward(ground.players[0], ground, false);
                }
                auto goal = MakeState(Vec(goalX, 5200, goalZ), Vec(0, 1200, 0), Vec(0, 4800, 600), Vec(0, 800, 0), false, true, false, false, true);
                total += rew.GetReward(goal.players[0], goal, true);
                if (repeatGoal) total += rew.GetReward(goal.players[0], goal, true);
                rew.Reset(init);
return total;
            };
            WallFreestyleStats a, b;
            float with = one(cfg, a);
            float without = one(noBonus, b);
            if (counted) *counted = a.no_bounce_dribble_goals.load() == 1;
            return with - without;
        };

        bool counted = false;
        float center = run(1, 3, false, 0, 120, false, &counted, false);
        CHECK(center > 0.0f && counted, "Stage B pays bonus and counts clean 3-touch goal");
        float corner = run(1, 3, false, 780, 520, false, &counted, false);
        CHECK(corner > center && counted, "Corner goal pays more than low center goal");
        float longer = run(1, 5, false, 0, 120, false, &counted, false);
        CHECK(longer > center && counted, "Longer chain pays more");
        float capped6 = run(1, 10, false, 780, 520, false, nullptr, false);
        float capped8 = run(1, 12, false, 780, 520, false, nullptr, false);
        CHECK(std::fabs(capped6 - capped8) < 0.01f && capped8 <= cfg.w_no_bounce_dribble_goal * 10.0f + 0.01f, "Integrated bonus is capped");
        float repeated = run(1, 3, false, 780, 520, true, &counted, false);
        CHECK(std::fabs(repeated - corner) < 0.01f && counted, "Bonus is paid only once per episode");
        CHECK(std::fabs(run(1, 4, true, 780, 520, false, &counted, false)) < 0.01f && !counted, "Bouncing goal gets no bonus and is not counted");
        CHECK(std::fabs(run(1, 2, false, 780, 520, false, &counted, false)) < 0.01f && !counted, "Two-touch goal gets no bonus and is not counted");
        CHECK(std::fabs(run(0, 4, false, 780, 520, false, &counted, false)) < 0.01f, "Stage A gets no no-bounce bonus");
        CHECK(std::fabs(run(1, 4, false, 780, 520, false, nullptr, true)) < 0.01f, "Weak final touch gets no bonus");
    }

    // 9. Per-episode detection of the 70% curriculum conditions
    {
        WallFreestyleConfig cfg;
        enum Mode { NORMAL, FAR_BETWEEN, UNCONTROLLED, BOUNCE, SLOW };
        auto episode = [&](int stage, int touches, Mode mode, bool goal, float x, float z,
                           WallFreestyleStats& st, int variant = 0) -> float {
            st.curriculum_stage.store(stage);
            WallFreestyleRewardSystem rew(cfg, &st);
            rew.startVariantPtr = &variant;
            auto init = MakeState(Vec(0, 3000, 700), Vec(0, 400, 100), Vec(0, 2850, 650), Vec(0, 400, 100));
            rew.Reset(init);
            float chainReward = 0.0f;
            for (int k = 0; k < touches; ++k) {
                Vec v = mode == UNCONTROLLED ? Vec(0, -500, -600) : Vec(0, 1000, 200);
                auto ts = MakeState(Vec(0, 3200, 700), v, Vec(0, 3060, 650), Vec(0, 800, 100), false, true, false, true);
                rew.GetReward(ts.players[0], ts, false);
                auto idle = MakeState(Vec(0, 3200, 700), v,
                    mode == FAR_BETWEEN ? Vec(0, 2400, 650) : Vec(0, 3060, 650), Vec(0, 800, 100));
                rew.GetReward(idle.players[0], idle, false);
                if (mode == SLOW) {
                    for (int j = 0; j < 20; ++j) rew.GetReward(idle.players[0], idle, false);
                }
                if (mode == BOUNCE && k == 1) {
                    auto ground = MakeState(Vec(0, 3200, 100), Vec(0, 1000, 100), Vec(0, 3060, 650), Vec(0, 800, 100));
                    rew.GetReward(ground.players[0], ground, false);
                }
            }
            if (goal) {
                auto gs = MakeState(Vec(x, 5200, z), Vec(0, 1200, 0), Vec(0, 4800, 600), Vec(0, 800, 0), false, false, false, false, true);
                // The final shot must not erase an already completed chain.
                gs.players[0].ballTouchedStep = false;
                rew.GetReward(gs.players[0], gs, true);
            }
            chainReward = rew.ep_r_chain;
            rew.Reset(init);
            return chainReward;
        };
        auto count = [](WallFreestyleStats& st, int metric) {
            int64_t n = 0;
            for (int v = 0; v < 5; ++v) n += st.gate_counts[v][metric].load();
            return n;
        };

        {
            WallFreestyleStats st;
            episode(1, 5, NORMAL, true, 780, 520, st, 3);
            CHECK(count(st, GM_EPISODES) == 1 && st.gate_counts[3][GM_EPISODES] == 1, "Episode attributed to its start variant");
            CHECK(count(st, GM_A1) == 1 && count(st, GM_A2) == 1 && count(st, GM_CHAIN5) == 1,
                  "Five controlled close touches satisfy touch and chain gates");
            CHECK(count(st, GM_NOBOUNCE) == 1 && count(st, GM_GOOD_PLACEMENT) == 1 &&
                  count(st, GM_NOBOUNCE_PLACED) == 1, "Placed no-bounce goal detected");
        }
        {
            WallFreestyleStats st;
            episode(1, 4, NORMAL, true, 0, 120, st);
            CHECK(count(st, GM_A2) == 1 && count(st, GM_CHAIN5) == 0, "Four touches are not a five-touch chain");
            CHECK(count(st, GM_NOBOUNCE) == 1 && count(st, GM_GOOD_PLACEMENT) == 0, "Low center goal is no-bounce but poorly placed");
        }
        {
            WallFreestyleStats st;
            episode(1, 5, FAR_BETWEEN, false, 0, 0, st);
            CHECK(count(st, GM_A1) == 1 && count(st, GM_A2) == 0 && count(st, GM_CHAIN5) == 0,
                  "Losing the ball between touches breaks the close chain");
        }
        {
            WallFreestyleStats st;
            episode(1, 5, UNCONTROLLED, false, 0, 0, st);
            CHECK(count(st, GM_A1) == 0 && count(st, GM_A2) == 0, "Uncontrolled touches do not satisfy gates");
        }
        {
            WallFreestyleStats st;
            episode(1, 5, SLOW, false, 0, 0, st);
            CHECK(count(st, GM_A1) == 1 && count(st, GM_A2) == 0, "Touches too far apart in time do not form a chain");
        }
        {
            WallFreestyleStats st;
            episode(1, 5, BOUNCE, true, 780, 520, st);
            CHECK(count(st, GM_NOBOUNCE) == 0 && count(st, GM_CHAIN5) == 0 &&
                  count(st, GM_GOOD_PLACEMENT) == 1 && count(st, GM_NOBOUNCE_OR_PLACED) == 1,
                  "Bounced goal is not counted as no-bounce");
        }
        {
            WallFreestyleStats a, b, c, d, e, repeat;
            float a10 = episode(0, 10, NORMAL, false, 0, 0, a);
            float b4 = episode(1, 4, NORMAL, false, 0, 0, b);
            float b6 = episode(1, 6, NORMAL, false, 0, 0, c);
            float b10 = episode(1, 10, NORMAL, false, 0, 0, d);
            float b20 = episode(1, 20, NORMAL, false, 0, 0, e);
            CHECK(a10 == 0.0f, "Long-chain reward starts in stage B");
            CHECK(b6 - b4 > b4 && b10 > b6, "Stage B rewards later close touches more strongly");
            CHECK(std::fabs(b20 - b10) < 0.001f, "Stage B chain reward is capped at ten touches");
            CHECK(LongCloseChainReward(cfg, 11) == 0.0f, "No chain reward beyond cap");
            (void)repeat;
        }
        {
            // Variant changes occur before the previous episode's reward reset;
            // the completed episode must keep its original variant.
            WallFreestyleStats st;
            int variant = 0;
            WallFreestyleRewardSystem rew(cfg, &st);
            rew.startVariantPtr = &variant;
            auto s0 = MakeState(Vec(0, 2500, 900), Vec(0, 400, 100), Vec(0, 2420, 760), Vec(0, 400, 100), false, false, false);
            rew.Reset(s0);
            for (int k = 0; k < 6; ++k) rew.GetReward(s0.players[0], s0, false);
            auto reset = MakeState(Vec(0, 2550, 920), Vec(0, 420, 150), Vec(0, 2530, 800), Vec(0, 420, 150),
                                   false, true, false, true, false, Vec(0, 1, 0), Vec(0, 0, -1));
            rew.GetReward(reset.players[0], reset, false);
            CHECK(!rew.epGate[GM_RESET_TOUCH], "Flip reset alone does not satisfy reset follow-up gate");
            auto idle = reset; idle.players[0].ballTouchedStep = false;
            rew.GetReward(idle.players[0], idle, false);
            auto follow = MakeState(Vec(0, 2600, 950), Vec(0, 800, 150), Vec(0, 2460, 830), Vec(0, 500, 100),
                                    false, true, false, true);
            rew.GetReward(follow.players[0], follow, false);
            CHECK(rew.epGate[GM_RESET_TOUCH], "Flip reset followed by controlled touch satisfies gate");
            variant = 1;
            rew.Reset(s0);
            CHECK(st.gate_counts[0][GM_RESET_TOUCH] == 1 && st.gate_counts[1][GM_EPISODES] == 0,
                  "Completed episode retains original start variant");

            for (int k = 0; k < 6; ++k) rew.GetReward(s0.players[0], s0, false);
            rew.GetReward(reset.players[0], reset, false);
            rew.GetReward(idle.players[0], idle, false);
            auto badFollow = follow;
            badFollow.ball.vel = Vec(0, -500, -600);
            rew.GetReward(badFollow.players[0], badFollow, false);
            CHECK(st.total_flip_resets.load() == 2, "Negative follow-up test actually obtained a flip reset");
            rew.Reset(s0);
            CHECK(st.gate_counts[1][GM_RESET_TOUCH] == 0, "Uncontrolled touch after reset does not satisfy gate");
        }
    }

    std::cout << "WallFreestyle unit tests: " << g_pass << " passed, " << g_fail << " failed.\n";
    return (g_fail == 0) ? 0 : 1;
}
