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


    // 7. Rolling curriculum gates
    {
        WallFreestyleConfig cfg;
        cfg.min_steps_stage_a = 40000000;
        auto add = [](WallFreestyleStats& st, int episodes, int air, int chain, int noBounce) {
            st.total_episodes.fetch_add(episodes);
            st.total_air_touches.fetch_add((int64_t)episodes * air);
            st.total_chain_sum.fetch_add((int64_t)episodes * chain);
            st.no_bounce_dribble_goals.fetch_add(noBounce);
        };
        const int64_t M = 1000000;

        // A -> B uses recent performance, not the cumulative average.
        {
            WallFreestyleStats st;
            st.stage_enter_ts = 0;
            st.MaybeAdvanceStage(cfg, 0);
            for (int t = 10; t <= 100; t += 10) {
                add(st, 1000, 0, 0, 0);
                st.MaybeAdvanceStage(cfg, t * M);
            }
            CHECK(st.curriculum_stage.load() == 0, "A stays A while recent play is poor");
            for (int t = 110; t <= 150; t += 10) {
                add(st, 1000, 2, 2, 0);
                st.MaybeAdvanceStage(cfg, t * M);
            }
            CHECK(st.curriculum_stage.load() == 1, "A -> B advances when rolling window improves despite poor cumulative history");

            WallFreestyleStats st2;
            st2.MaybeAdvanceStage(cfg, 0);
            for (int t = 10; t <= 30; t += 10) {
                add(st2, 1000, 3, 3, 0);
                st2.MaybeAdvanceStage(cfg, t * M);
            }
            CHECK(st2.curriculum_stage.load() == 0, "A -> B respects minimum steps");

            // Good old history must not unlock A -> B after recent decline.
            WallFreestyleStats st3;
            st3.MaybeAdvanceStage(cfg, 0);
            cfg.min_steps_stage_a = 1000 * M;
            for (int t = 10; t <= 200; t += 10) {
                add(st3, 1000, 3, 3, 0);
                st3.MaybeAdvanceStage(cfg, t * M);
            }
            for (int t = 210; t <= 250; t += 10) {
                add(st3, 1000, 0, 0, 0);
                st3.MaybeAdvanceStage(cfg, t * M);
            }
            CHECK((double)st3.total_chain_sum.load() / st3.total_episodes.load() > 1.4, "Cumulative history still looks good");
            cfg.min_steps_stage_a = 40000000;
            add(st3, 1000, 0, 0, 0);
            st3.MaybeAdvanceStage(cfg, 260 * M);
            CHECK(st3.curriculum_stage.load() == 0, "A -> B ignores good history outside rolling window");
        }

        auto startB = [&](WallFreestyleStats& st) {
            st.curriculum_stage.store(1);
            st.stage_enter_ts = 0;
            st.MaybeAdvanceStage(cfg, 0);
        };
        // Feed one 10M interval: 1000 episodes.
        auto feed = [&](WallFreestyleStats& st, int t, int good, int chain) {
            add(st, 1000, chain, chain, good);
            st.MaybeAdvanceStage(cfg, (int64_t)t * M);
        };

        {
            WallFreestyleStats st; startB(st);
            for (int t = 10; t <= 120; t += 10) feed(st, t, 0, 2);
            for (int t = 130; t <= 200; t += 10) feed(st, t, 190, 4);
            CHECK(st.curriculum_stage.load() == 1, "B -> C blocked at 19% no-bounce goals");
            auto m1 = st.GetRolling(200 * M);
            CHECK(std::fabs(m1.noBounceRate - 0.19) < 0.001, "Rolling no-bounce rate is correct");
        }
        {
            WallFreestyleStats st; startB(st);
            for (int t = 10; t <= 200; t += 10) feed(st, t, 300, 2);
            CHECK(st.curriculum_stage.load() == 1, "B -> C blocked when average chain is below 3");
        }
        {
            WallFreestyleStats st; startB(st);
            for (int t = 10; t <= 110; t += 10) feed(st, t, 200, 3);
            CHECK(st.curriculum_stage.load() == 1, "B -> C respects 120M minimum steps in stage B");
            feed(st, 120, 200, 3);
            CHECK(st.curriculum_stage.load() == 2, "B -> C advances at 20% and chain 3.0 after 120M and sustained checks");
        }
        {
            WallFreestyleStats st; startB(st);
            for (int t = 10; t <= 120; t += 10) feed(st, t, 0, 1);
            // Window holds the last ~40M steps, so fill it with good episodes first.
            int t = 120;
            bool sawIntermediate = false;
            bool failedOnce = false;
            for (; t < 400 && st.curriculum_stage.load() == 1; ) {
                t += 10;
                feed(st, t, 500, 4);
                if (st.bc_consecutive_checks == 1 || st.bc_consecutive_checks == 2) {
                    sawIntermediate = true;
                    CHECK(st.curriculum_stage.load() == 1, "B -> C waits for three consecutive checks");
                }
                if (!failedOnce && st.bc_consecutive_checks == 2) {
                    // Reset the streak by a failed check: replace rolling window by adding a lot of bad episodes.
                    t += 10;
                    add(st, 20000, 0, 0, 0);
                    st.MaybeAdvanceStage(cfg, (int64_t)t * M);
                    CHECK(st.bc_consecutive_checks == 0, "Failed check resets consecutive count");
                    CHECK(st.curriculum_stage.load() == 1, "Failed check prevents B -> C");
                    failedOnce = true;
                }
            }
            CHECK(sawIntermediate, "Observed intermediate passing checks");
            CHECK(failedOnce, "Test exercised a failed intermediate check");
            CHECK(st.curriculum_stage.load() == 2, "B -> C eventually advances after sustained recovery");
        }
        {
            // Even if a check interval were shorter, the passing checks must span 20M steps.
            WallFreestyleConfig fast = cfg;
            fast.curriculum_check_interval = 2000000;
            fast.min_steps_stage_b = 0;
            WallFreestyleStats st;
            st.curriculum_stage.store(1);
            st.MaybeAdvanceStage(fast, 0);
            for (int t = 2; t <= 18; t += 2) {
                add(st, 1000, 4, 4, 500);
                st.MaybeAdvanceStage(fast, (int64_t)t * M);
            }
            // t=20 first full check... 
            add(st, 1000, 4, 4, 500); st.MaybeAdvanceStage(fast, 20 * M);
            add(st, 1000, 4, 4, 500); st.MaybeAdvanceStage(fast, 22 * M);
            add(st, 1000, 4, 4, 500); st.MaybeAdvanceStage(fast, 24 * M);
            CHECK(st.curriculum_stage.load() == 1, "Three quick passing checks spanning less than 20M do not advance");
            for (int t = 26; t <= 44; t += 2) {
                add(st, 1000, 4, 4, 500);
                st.MaybeAdvanceStage(fast, (int64_t)t * M);
            }
            CHECK(st.curriculum_stage.load() == 2, "Advances once passing checks span 20M steps");
        }
        {
            // Stats output and curriculum persistence.
            std::filesystem::path dir = "/tmp/test_wall_freestyle_gate";
            std::filesystem::remove_all(dir);
            WallFreestyleStats st;
            st.data_dir = dir;
            st.curriculum_stage.store(1);
            st.stage_enter_ts = 5 * M;
            st.GetRolling(10 * M);
            add(st, 1000, 3, 3, 250);
            st.WriteStats(dir, 30 * M, 200000, "test");
            std::ifstream f(dir / "training_stats.json");
            std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            CHECK(all.find("\"no_bounce_dribble_goal_rate\":0.2500") != std::string::npos, "Stats contain rolling no_bounce_dribble_goal_rate");
            std::ifstream f2(dir / "freestyle_stats.jsonl");
            std::string all2((std::istreambuf_iterator<char>(f2)), std::istreambuf_iterator<char>());
            CHECK(all2.find("\"no_bounce_dribble_goal_rate\":0.2500") != std::string::npos, "JSONL contains rolling no_bounce_dribble_goal_rate");
            WallFreestyleStats restored;
            restored.data_dir = dir;
            CHECK(restored.LoadCurriculum(40 * M) && restored.curriculum_stage.load() == 1 && restored.stage_enter_ts == 5 * M,
                  "Curriculum stage persists across restarts");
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
        CHECK(NoBounceDribbleGoalBonus(cfg, 1, true, false, 20, 1.0f) == NoBounceDribbleGoalBonus(cfg, 1, true, false, 6, 1.0f), "Bonus chain scaling is capped");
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
        float capped6 = run(1, 6, false, 780, 520, false, nullptr, false);
        float capped8 = run(1, 8, false, 780, 520, false, nullptr, false);
        CHECK(std::fabs(capped6 - capped8) < 0.01f && capped8 <= cfg.w_no_bounce_dribble_goal * 6.0f + 0.01f, "Integrated bonus is capped");
        float repeated = run(1, 3, false, 780, 520, true, &counted, false);
        CHECK(std::fabs(repeated - corner) < 0.01f && counted, "Bonus is paid only once per episode");
        CHECK(std::fabs(run(1, 4, true, 780, 520, false, &counted, false)) < 0.01f && !counted, "Bouncing goal gets no bonus and is not counted");
        CHECK(std::fabs(run(1, 2, false, 780, 520, false, &counted, false)) < 0.01f && !counted, "Two-touch goal gets no bonus and is not counted");
        CHECK(std::fabs(run(0, 4, false, 780, 520, false, &counted, false)) < 0.01f, "Stage A gets no no-bounce bonus");
        CHECK(std::fabs(run(1, 4, false, 780, 520, false, nullptr, true)) < 0.01f, "Weak final touch gets no bonus");
    }

    std::cout << "WallFreestyle unit tests: " << g_pass << " passed, " << g_fail << " failed.\n";
    return (g_fail == 0) ? 0 : 1;
}
