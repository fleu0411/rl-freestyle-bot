// CPU-only tests for counted curriculum gates, all-wall starts, flip rules and demotion.
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include <RLGymCPP/Gamestates/GameState.h>
#include "WallFreestyleRewards.h"
#include "WallFreestyleStateSetter.h"
#include "ScriptedWallSetup.h"

using namespace RLGC;
using namespace Freestyle;

static int passed = 0, failed = 0;
#define CHECK(c, msg) do { if (c) ++passed; else { ++failed; std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n"; } } while (0)
static bool Near(double a, double b, double e = 1e-4) { return std::fabs(a - b) <= e; }

static GameState State(bool flip = true, bool flipping = false, bool touch = false,
                       Vec vel = Vec(0, 1400, 200), bool inverted = false, float separation = 150) {
    GameState s{};
    s.deltaTime = 8.0f / 120.0f;
    s.ball.pos = Vec(0, 0, 1200);
    s.ball.vel = vel;
    Player p{};
    p.carId = 1;
    p.team = Team::BLUE;
    p.pos = Vec(0, 0, 1200 - separation);
    p.vel = vel;
    p.rotMat.forward = Vec(0, 1, 0);
    p.rotMat.up = inverted ? Vec(0, 0, -1) : Vec(0, 0, 1);
    p.rotMat.right = p.rotMat.up.Cross(p.rotMat.forward);
    p.isOnGround = false;
    p.hasJumped = true;
    p.hasDoubleJumped = !flip;
    p.hasFlipped = !flip;
    p.airTimeSinceJump = flip ? 0.1f : 2.0f;
    p.isFlipping = flipping;
    p.ballTouchedStep = touch;
    p.boost = 100;
    s.players.push_back(p);
    return s;
}
static float Step(WallFreestyleRewardSystem& r, GameState s, bool final = false) {
    return r.GetReward(s.players[0], s, final);
}
static void Write(const std::filesystem::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::trunc);
    f << s;
}

int main(int argc, char** argv) {
    const std::filesystem::path dir = "/tmp/test_wall_all_walls";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto conf = dir / "config.yaml";

    // Configurable exclusion and weighted aggregation.
    {
        WallFreestyleConfig cfg;
        int excluded = 0;
        for (int v = 0; v < START_VARIANT_COUNT; ++v) {
            bool practice = v >= 4;
            CHECK(cfg.gate_excluded_starts[v] == practice, "Only practice starts are excluded by default");
            excluded += cfg.gate_excluded_starts[v] ? 1 : 0;
        }
        CHECK(excluded == 3, "Three default exclusions");
        WallFreestyleStats::RollingMetrics m;
        m.span = 40000000;
        m.gates[0][GM_EPISODES] = 900;
        m.gates[0][GM_A1] = m.gates[0][GM_A2] = 450;
        m.gates[1][GM_EPISODES] = 300;
        m.gates[1][GM_A1] = m.gates[1][GM_A2] = 300;
        for (int v = 4; v < 7; ++v) {
            m.gates[v][GM_EPISODES] = 5000;
            m.gates[v][GM_A1] = m.gates[v][GM_A2] = 5000;
        }
        // Duplicate per-wall buckets must not be counted twice.
        m.gates[START_VARIANT_BUCKETS] = m.gates[0];
        auto counted = WallFreestyleStats::CountedMetrics(cfg, m);
        CHECK(counted.Count(GM_EPISODES) == 1200, "Only counted starts contribute to gates");
        CHECK(Near(counted.Rate(GM_A1), 0.625), "Counted starts are weighted by episode count");
        CHECK(!WallFreestyleStats::GatePasses(cfg, 0, m), "Practice successes cannot inflate advancement");
        WallFreestyleStats stats;
        auto js = stats.GateJson(m, 0);
        CHECK(js.find("\"gate_a1_rate\":0.6250") != std::string::npos, "Exported gate uses counted starts");
        CHECK(js.find("\"gate_episodes\":1200,") != std::string::npos &&
              js.find("\"gate_episodes_all_starts\":16200,") != std::string::npos, "Both totals are exported");
        CHECK(js.find("\"gate_a1_rate_all_starts\":0.9722") != std::string::npos, "All-start comparison is exported");

        Write(conf, "curriculum_gates:\n  gate_excluded_starts: []\n");
        LoadWallCurriculumConfig(conf.string(), cfg);
        CHECK(WallFreestyleStats::GatePasses(cfg, 0, m), "Empty exclusion list counts every start");
        Write(conf, "curriculum_gates:\n  gate_excluded_starts:\n    - AirDribbleMid\n    - ResetReady\n  required_checks: 2\n");
        LoadWallCurriculumConfig(conf.string(), cfg);
        CHECK(!cfg.gate_excluded_starts[4] && cfg.gate_excluded_starts[5] && cfg.gate_excluded_starts[6] &&
              cfg.gate_required_checks == 2, "Block list exclusion loads");
        Write(conf, "curriculum_gates:\n  gate_excluded_starts: [UnknownStart]\n");
        bool threw = false;
        try { WallFreestyleConfig c; LoadWallCurriculumConfig(conf.string(), c); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "Unknown excluded start is rejected");
        if (std::filesystem::exists("config_freestyle.yaml")) {
            WallFreestyleConfig c;
            LoadWallCurriculumConfig("config_freestyle.yaml", c);
            CHECK(c.gate_excluded_starts == WallFreestyleConfig().gate_excluded_starts, "Training config excludes practice starts");
        }
        auto weak = m;
        for (int v = 2; v < 4; ++v) {
            weak.gates[v][GM_EPISODES] = 3000;
            weak.gates[v][GM_A1] = weak.gates[v][GM_A2] = 3000;
        }
        CHECK(WallFreestyleStats::GatePasses(WallFreestyleConfig(), 0, weak), "Original start types count toward advancement");
    }

    // Original flips versus flip resets in every stage.
    for (int stage = 0; stage < 4; ++stage) {
        WallFreestyleConfig cfg;
        {
            WallFreestyleStats st; st.curriculum_stage = stage;
            WallFreestyleRewardSystem r(cfg, &st);
            int variant = 0, wall = stage + 1;
            r.startVariantPtr = &variant; r.startWallPtr = &wall;
            r.Reset(State());
            Step(r, State(false, true, true));
            Step(r, State(false, false, false));
            Step(r, State(false, false, true)); // Within 0.25 s after the dodge started.
            CHECK(r.controlledAirTouches == 0 && r.bestCloseChain == 0, "Original flip touches do not count");
            CHECK(Near(r.ep_r_air_touch, 0) && Near(r.ep_r_chain, 0) && Near(r.ep_r_air_prox, 0),
                  "Original flip touches and proximity earn no carry reward");
            CHECK(st.dodge_air_touches == 2, "Flip touches are recorded");
            Step(r, State(false, false, false));
            Step(r, State(false, false, true));
            CHECK(r.controlledAirTouches == 1, "Touch after the flip window counts");
            r.Reset(State());
            CHECK(st.gate_counts[variant][GM_EPISODES] == 1 &&
                  st.gate_counts[START_VARIANT_BUCKETS + wall][GM_EPISODES] == 1,
                  "Episode is recorded under its start and wall");
        }
        {
            WallFreestyleStats st; st.curriculum_stage = stage;
            WallFreestyleRewardSystem r(cfg, &st);
            r.Reset(State(false));
            for (int k = 0; k < 6; ++k) Step(r, State(false));
            Step(r, State(true, false, true, Vec(0, 1400, 200), true));
            Step(r, State(true));
            int before = r.controlledAirTouches;
            float touchBefore = r.ep_r_air_touch;
            Step(r, State(false, true, true));
            CHECK(r.ep_r_air_touch > touchBefore, "Reset flip touch receives touch reward");
            CHECK(r.controlledAirTouches == before + 1, "Reset flip touch counts in every stage");
            CHECK(st.dodge_air_touches == 0 && st.reset_dodge_air_touches == 1, "Reset flip is tracked separately");
            CHECK(r.ep_r_reset > 0 && (stage == 0 || r.ep_r_chain > 0), "Reset flip touch receives reset and stage-appropriate chain rewards");
            Step(r, State(false), true);
            CHECK(st.wasted_flips == 0, "Reset flip is not penalized");
            r.Reset(State(false));
            CHECK(st.gate_counts[START_VARIANT_COUNT][GM_A2] == 1, "Reset flip touch counts toward curriculum");
        }
        {
            WallFreestyleStats st; st.curriculum_stage = stage;
            WallFreestyleRewardSystem r(cfg, &st);
            r.Reset(State());
            Step(r, State(false, true, false));
            for (int k = 0; k < 12; ++k) Step(r, State(false));
            CHECK(st.wasted_flips == (stage <= 1 ? 1 : 0), "Wasted original flip is penalized once in A and B");
        }
        {
            WallFreestyleStats st; st.curriculum_stage = stage;
            WallFreestyleRewardSystem r(cfg, &st);
            r.Reset(State());
            for (int k = 0; k < 3; ++k) {
                Step(r, State(true, false, true));
                Step(r, State());
            }
            GameState f = State(false, true, true, Vec(0, 1600, 100));
            f.ball.pos = Vec(0, 5050, 500);
            f.players[0].pos = Vec(0, 4900, 400);
            Step(r, f);
            GameState g = State(false, true, false, Vec(0, 1600, 100));
            g.ball.pos = Vec(0, 5200, 480);
            g.goalScored = true;
            Step(r, g, true);
            CHECK(r.ep_r_goal > 0, "A legitimate finishing flip goal still earns a goal reward");
            CHECK(st.wasted_flips == 0, "Scoring flip is not penalized");
        }
    }

    // Momentum reward in stage B onward.
    for (int stage = 0; stage < 4; ++stage) {
        auto momentum = [&](Vec vel, float separation, bool bounce = false, bool dodge = false) {
            WallFreestyleConfig cfg;
            WallFreestyleStats st; st.curriculum_stage = stage;
            WallFreestyleRewardSystem r(cfg, &st);
            r.Reset(State(true, false, false, vel));
            Step(r, State(true, false, true, vel));
            GameState s = State(!dodge, dodge, false, vel, false, separation);
            if (bounce) {
                GameState ground = s;
                ground.ball.pos.z = 93;
                Step(r, ground);
            }
            float before = r.epMomentumReward;
            Step(r, s);
            return r.epMomentumReward - before;
        };
        float toward = momentum(Vec(0, 1500, 200), 150);
        CHECK(stage == 0 ? Near(toward, 0) : toward > 0, "Momentum reward starts in stage B");
        CHECK(Near(momentum(Vec(0, -1500, 200), 150), 0), "No momentum reward away from the net");
        CHECK(Near(momentum(Vec(1500, 0, 200), 150), 0), "No momentum reward across the field");
        CHECK(Near(momentum(Vec(0, 1500, 200), 600), 0), "No momentum reward far from the ball");
        CHECK(Near(momentum(Vec(0, 1500, 200), 150, true), 0), "No momentum reward after a bounce");
        CHECK(Near(momentum(Vec(0, 1500, 200), 150, false, true), 0), "No momentum reward during an original flip");
        if (stage > 0)
            CHECK(toward > momentum(Vec(0, 800, 200), 150), "Faster ball toward the net earns more");
    }

    // One-time migration from version 70.
    {
        auto statsJson = [&](double a1, double a2, const std::string& extra = "") {
            Write(dir / "training_stats.json",
                "{\"start_variants\":{"
                "\"PoppedOffWall\":{\"episodes\":1000,\"gate_a1_rate\":" + std::to_string(a1) +
                ",\"gate_a2_rate\":" + std::to_string(a2) + "},"
                "\"AirDribbleMid\":{\"episodes\":9000,\"gate_a1_rate\":1,\"gate_a2_rate\":1}}," +
                "\"end\":0" + extra + "}");
        };
        auto load = [&](int64_t ts) {
            WallFreestyleStats s; s.data_dir = dir;
            CHECK(s.LoadCurriculum(ts), "Curriculum state loads");
            return std::pair<int, int64_t>(s.curriculum_stage.load(), s.stage_enter_ts);
        };
        Write(dir / "curriculum_state.txt", "1 100 70\n");
        statsJson(.8538, .6463);
        auto d = load(2000);
        CHECK(d.first == 0 && d.second == 2000, "Inflated stage B returns to stage A");
        statsJson(1, 1);
        d = load(3000);
        CHECK(d.first == 0 && d.second == 2000, "Demotion persists across restarts");

        // After legitimately advancing again, the one-time migration must not repeat.
        {
            WallFreestyleStats s; s.data_dir = dir; s.LoadCurriculum(3000);
            WallFreestyleConfig cfg;
            cfg.min_steps_stage_a = 0;
            cfg.gate_min_episodes = 100;
            cfg.rolling_min_observed_steps = 1;
            cfg.gate_required_checks = 1;
            cfg.gate_required_span = 0;
            s.MaybeAdvanceStage(cfg, 3000);
            for (auto k : {GM_EPISODES, GM_A1, GM_A2}) s.gate_counts[0][k] = 1000;
            s.MaybeAdvanceStage(cfg, 10003000);
            CHECK(s.curriculum_stage == 1, "Can advance again after meeting corrected gates");
        }
        statsJson(.1, .1);
        d = load(20000000);
        CHECK(d.first == 1, "Later advancement persists across restarts");

        Write(dir / "curriculum_state.txt", "1 100 70\n");
        statsJson(.9, .8);
        d = load(1000);
        CHECK(d.first == 1, "Stage remains provisionally when recorded rates pass");
        {
            WallFreestyleStats s; s.data_dir = dir; s.LoadCurriculum(1000);
            CHECK(s.pendingFlipDemotionCheck, "Pending corrected-rate check persists");
            WallFreestyleConfig cfg;
            s.MaybeAdvanceStage(cfg, 1000);
            s.gate_counts[0][GM_EPISODES] = 1000;
            s.gate_counts[0][GM_A1] = 800;
            s.gate_counts[0][GM_A2] = 600;
            s.gate_counts[4][GM_EPISODES] = 5000;
            s.gate_counts[4][GM_A1] = 5000;
            s.gate_counts[4][GM_A2] = 5000;
            s.MaybeAdvanceStage(cfg, 10001000);
            CHECK(s.curriculum_stage == 0 && !s.pendingFlipDemotionCheck, "Corrected fresh sample causes demotion");
        }
        d = load(20000000);
        CHECK(d.first == 0, "Delayed demotion persists across restarts");

        Write(dir / "curriculum_state.txt", "1 100 70\n");
        statsJson(.85, .75, ",\"dodge_air_touch_share\":0.151");
        d = load(1000);
        CHECK(d.first == 0, "Recorded flip-touch share is included in reassessment");

        Write(dir / "curriculum_state.txt", "1 100 70\n");
        statsJson(.9, .8, ",\"dodge_air_touch_share\":0.05");
        d = load(1000);
        CHECK(d.first == 1, "Sufficient corrected performance keeps the stage");
    }

    // All walls, both teams.
    {
        const std::array<std::array<float, 3>, 3> samples = {{
            {{3950, 1000, 0}}, {{2000, 5000, 1}}, {{3500, 4500, 2}}
        }};
        for (auto p : samples)
            for (float sx : {-1.0f, 1.0f})
                for (float sy : {-1.0f, 1.0f}) {
                    auto w = ScriptedWallSetup::NearestWall(sx * p[0], sy * p[1]);
                    bool sameX = w.nx * sx > 0.0f;
                    if (w.type == 1) sameX = (w.x * sx) > 0.0f;
                    bool sameY = w.type == 0 || (w.ny * sy) > 0.0f;
                    CHECK(w.type == (int)p[2] && sameX && sameY, "Script selects the nearest wall on every side");
                    CHECK(!(w.type == 1 && std::fabs(w.x) < 900), "Script does not target the goal mouth");
                }
    }
    if (std::filesystem::exists("collision_meshes")) {
        RocketSim::Init("collision_meshes", true);
        for (Team team : {Team::BLUE, Team::ORANGE}) {
            Arena* arena = Arena::Create(GameMode::SOCCAR);
            Car* car = arena->AddCar(team);
            WallFreestyleStateSetter setter(1234);
            const float sign = team == Team::ORANGE ? -1.0f : 1.0f;
            for (int v = 0; v < 4; ++v) {
                for (auto& row : setter.startWeights) { row.fill(0); row[v] = 1; }
                std::array<int, WALL_START_COUNT> counts{};
                std::array<int, 4> quadrants{};
                bool valid = true, speeds = true, sim = true;
                const int N = 600;
                for (int i = 0; i < N; ++i) {
                    setter.ResetArena(arena);
                    BallState b = arena->ball->GetState();
                    CarState c = car->GetState();
                    int w = setter.current_wall;
                    if (w < 0 || w >= WALL_START_COUNT) { valid = false; continue; }
                    ++counts[w];
                    float x = sign * b.pos.x, y = sign * b.pos.y;
                    quadrants[(x > 0 ? 1 : 0) + (y > 0 ? 2 : 0)]++;
                    int type = w / 2;
                    if ((y < 0) != (w % 2 == 0)) valid = false;
                    if (type == 0 && std::fabs(x) < 1500) valid = false;
                    if (type == 1 && (std::fabs(y) < 2500 || std::fabs(x) < 900)) valid = false;
                    if (type == 2 && std::fabs(x) + std::fabs(y) < 5500) valid = false;
                    if (std::fabs(b.pos.x) > 4096 || std::fabs(b.pos.y) > 5120 ||
                        std::fabs(c.pos.x) > 4096 || std::fabs(c.pos.y) > 5120 ||
                        std::fabs(b.pos.x) + std::fabs(b.pos.y) > 8065 ||
                        std::fabs(c.pos.x) + std::fabs(c.pos.y) > 8065) valid = false;
                    if (v == 1) {
                        if (b.vel.z < 1199 || b.vel.z > 1801 || c.vel.z < 1100 || !c.isOnGround) speeds = false;
                    }
                    if (v == 0 && (b.vel.z < 949 || (c.isOnGround && std::fabs(c.rotMat.up.z) >= 0.65f))) speeds = false;
                    if (i < 30) {
                        for (int k = 0; k < 4; ++k) arena->Step(8);
                        auto bb = arena->ball->GetState();
                        auto cc = car->GetState();
                        if (!std::isfinite(bb.pos.x + bb.pos.y + bb.pos.z + cc.pos.x + cc.pos.y + cc.pos.z)) sim = false;
                    }
                }
                bool balanced = true;
                for (int n : counts) if (n < N / 6 - 45 || n > N / 6 + 45) balanced = false;
                for (int n : quadrants) if (n < N / 4 - 50 || n > N / 4 + 50) balanced = false;
                std::string name = std::string(StartVariantName(v)) + (team == Team::ORANGE ? " orange" : " blue");
                CHECK(balanced, name + " covers every wall, half and side evenly");
                CHECK(valid, name + " spawns inside the field outside goal mouths");
                CHECK(speeds, name + " starts with fast upward momentum");
                CHECK(sim, name + " simulates");
            }
            for (auto& row : setter.startWeights) { row.fill(0); row[4] = 1; }
            setter.ResetArena(arena);
            CHECK(setter.current_wall == -1 && setter.current_variant == 4, "Practice starts remain available");
            delete arena;
        }
    } else {
        CHECK(false, "collision_meshes required for spawn tests");
    }

    // Optional trace consumed by the Python parity test.
    if (argc > 1) {
        std::ofstream f(argv[1]);
        f << std::setprecision(9);
        const std::array<std::array<float, 2>, 7> points = {{
            {{3700, -1000}}, {{3700, 1500}}, {{2000, -4800}}, {{2000, 4800}},
            {{3500, -4300}}, {{3500, 4300}}, {{300, 4800}}
        }};
        std::array<int, 6> seen{};
        for (int team = 0; team < 2; ++team)
        for (float mirror : {-1.0f, 1.0f})
        for (auto p : points) {
            ScriptedWallSetup::WallSetupController ctl;
            ctl.Reset();
            auto w = ScriptedWallSetup::NearestWall(mirror * p[0], p[1]);
            for (int t = 0; t < 300; ++t) {
                ScriptedWallSetup::Obs o;
                float bd = 900, bz = 93, cd = 1800, cz = 17.5f;
                float bv = 0, cv = 100, up = 0;
                if (t < 10) { bd = 700; cd = -200; }
                else if (t < 30) { bd = 1100; cd = 1350; }
                else if (t < 50) { bd = 800; cd = 950; bv = 1200; cv = 1300; up = 0; }
                else if (t < 65) { bd = 300; bz = 180; cd = 400; cz = 100; bv = 1400; cv = 1600; up = 400; }
                else if (t < 90) { bd = 100; bz = 220 + (t - 65) * 12; cd = 20; cz = bz - 130; bv = 0; cv = 0; up = 1400; }
                else if (t < 150) { bd = 250; bz = 800; cd = 130; cz = 550; bv = -250; cv = 100; up = 1000; }
                else if (t >= 150) { bd = 900; cd = 1800; }
                auto pos = [&](float d, float z) {
                    return std::array<float, 3>{{w.x - w.nx * d, w.y - w.ny * d, z}};
                };
                o.ballPos = pos(bd, bz);
                o.carPos = pos(cd, cz);
                if (t < 10) {
                    o.carPos[0] += -w.ny * 40.0f;
                    o.carPos[1] += w.nx * 40.0f;
                }
                o.ballVel = {{w.nx * bv, w.ny * bv, up}};
                o.carVel = {{w.nx * cv, w.ny * cv, up}};
                o.carForward = {{w.nx, w.ny, 0}};
                o.carUp = {{0, 0, 1}};
                if (t >= 65 && t < 150) {
                    o.carForward = {{0.8f * w.nx * 0.1f, 0.8f * w.ny * 0.1f, 0.9968f}};
                    float n = std::sqrt(o.carForward[0]*o.carForward[0]+o.carForward[1]*o.carForward[1]+o.carForward[2]*o.carForward[2]);
                    for (auto& x : o.carForward) x /= n;
                    o.carUp = {{-o.carForward[2] * w.nx, -o.carForward[2] * w.ny, 0.08f}};
                }
                if (t >= 95 && t < 150) {
                    float dx=o.ballPos[0]-o.carPos[0], dy=o.ballPos[1]-o.carPos[1], dz=o.ballPos[2]-o.carPos[2];
                    float n=std::sqrt(dx*dx+dy*dy+dz*dz);
                    o.carForward={{dx/n,dy/n,dz/n}};
                    o.carUp={{-w.nx*o.carForward[2],-w.ny*o.carForward[2],
                              w.nx*o.carForward[0]+w.ny*o.carForward[1]}};
                }
                o.onGround = t < 95 || t >= 150;
                o.carRight = {{o.carUp[1]*o.carForward[2]-o.carUp[2]*o.carForward[1],
                               o.carUp[2]*o.carForward[0]-o.carUp[0]*o.carForward[2],
                               o.carUp[0]*o.carForward[1]-o.carUp[1]*o.carForward[0]}};
                o.boost = (t % 23 == 0) ? 20.0f : 80.0f;
                o.team = team;
                for (auto* v : {&o.ballPos,&o.ballVel,&o.carPos,&o.carVel,&o.carForward,&o.carUp,&o.carRight}) {
                    if (team == 1) { (*v)[0] = -(*v)[0]; (*v)[1] = -(*v)[1]; }
                    for (float x : *v) f << x << " ";
                }
                ScriptedWallSetup::Controls c;
                bool active = ctl.Step(o, c);
                seen[(int)ctl.state]++;
                f << o.onGround << " " << o.boost << " " << team << " " << (t == 0) << " "
                  << active << " " << (int)ctl.state << " "
                  << c.throttle << " " << c.steer << " " << c.pitch << " " << c.yaw << " "
                  << c.roll << " " << c.jump << " " << c.boost << " " << c.handbrake << "\n";
            }
        }
        for (int s = 1; s <= 5; ++s) CHECK(seen[s] > 0, "Parity trace covers every scripted setup state");
    }
    std::filesystem::remove_all(dir);
    std::cout << "All-wall unit tests: " << passed << " passed, " << failed << " failed.\n";
    return failed == 0 ? 0 : 1;
}
