#pragma once

#include <cmath>
#include <random>
#include <fstream>
#include <mutex>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/StateSetters/StateSetter.h>
#include "Config.h"
#include "StatsTracker.h"

namespace Freestyle {


struct ReplayStartState {
    float v[47];
};
static_assert(sizeof(ReplayStartState) == 47 * sizeof(float), "replay state packing");

inline std::vector<ReplayStartState>& ReplayStates() {
    static std::vector<ReplayStartState> states;
    return states;
}

inline void LoadReplayStates(const std::string& path) {
    static std::once_flag once;
    std::call_once(once, [&]() {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open replay states: " + path);
        char magic[4];
        in.read(magic, 4);
        if (!in || std::string(magic, 4) != "RPL1")
            throw std::runtime_error("Replay states file has bad magic: " + path);
        uint32_t count = 0;
        in.read(reinterpret_cast<char*>(&count), 4);
        if (!in || count == 0) throw std::runtime_error("Replay states file is empty: " + path);
        auto& states = ReplayStates();
        states.resize(count);
        in.read(reinterpret_cast<char*>(states.data()), (std::streamsize)count * sizeof(ReplayStartState));
        if (!in) throw std::runtime_error("Replay states file is truncated: " + path);
        std::cout << "[ReplayStarts] loaded " << states.size() << " states from " << path << std::endl;
    });
}

inline void ApplyReplayState(Arena* arena, const ReplayStartState& st) {
    const float* v = st.v;
    BallState bs = arena->ball->GetState();
    bs.pos = Vec(v[0], v[1], v[2]);
    bs.vel = Vec(v[3], v[4], v[5]);
    bs.angVel = Vec(v[6], v[7], v[8]);
    arena->ball->SetState(bs);

    auto applyCar = [&](Car* car, int off) {
        CarState cs = car->GetState();
        cs.pos = Vec(v[off], v[off+1], v[off+2]);
        cs.vel = Vec(v[off+3], v[off+4], v[off+5]);
        cs.angVel = Vec(v[off+6], v[off+7], v[off+8]);
        cs.rotMat.forward = Vec(v[off+9], v[off+10], v[off+11]);
        cs.rotMat.right = Vec(v[off+12], v[off+13], v[off+14]);
        cs.rotMat.up = Vec(v[off+15], v[off+16], v[off+17]);
        cs.boost = std::clamp(v[off+18], 0.0f, 100.0f);
        cs.isDemoed = false;
        cs.demoRespawnTimer = 0;
        bool airborne = cs.pos.z > 45.0f;
        cs.isOnGround = !airborne;
        cs.hasJumped = airborne;
        cs.hasDoubleJumped = false;
        cs.hasFlipped = false;
        cs.isJumping = false;
        cs.isFlipping = false;
        car->SetState(cs);
    };
    for (Car* car : arena->_cars) {
        if (car->team == Team::BLUE) applyCar(car, 9);
        else applyCar(car, 28);
    }
}

class FreestyleCurriculumSetter : public RLGC::StateSetter {
public:
    const KitConfig& cfg;
    StatsTracker* stats;
    ArenaEpisodeMeta* arenaMeta;
    int forced_stage;
    std::mt19937 rng;

    FreestyleCurriculumSetter(
        const KitConfig& config,
        StatsTracker* statsTracker,
        ArenaEpisodeMeta* meta,
        int forcedStage = 0,
        uint32_t seed = 42
    ) : cfg(config), stats(statsTracker), arenaMeta(meta), forced_stage(forcedStage), rng(seed) {}

    float RandUniform(float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        return dist(rng);
    }

    float Rand01() { return RandUniform(0.0f, 1.0f); }

    ScenarioKind ChooseScenario(int& outStage) {
        int64_t ts = stats ? stats->cumulative_timesteps.load(std::memory_order_relaxed) : 0;
        outStage = cfg.curriculum.GetStage(ts, forced_stage);
        if (!cfg.curriculum.enabled)
            return ScenarioKind::Kickoff;

        const auto& p = cfg.curriculum.stages[std::clamp(outStage - 1, 0, 3)];
        float weights[6] = {
            std::max(0.0f, p.kickoff),
            std::max(0.0f, p.ground_dribble_recovery),
            std::max(0.0f, p.wall_roll_setup),
            std::max(0.0f, p.wall_under_ball),
            std::max(0.0f, p.air_dribble_setup),
            std::max(0.0f, p.high_aerial_reset),
        };
        float total = 0.0f;
        for (float w : weights) total += w;
        if (total <= 0.0f) return ScenarioKind::Kickoff;

        float r = RandUniform(0.0f, total);
        float acc = 0.0f;
        for (int i = 0; i < 6; ++i) {
            acc += weights[i];
            if (r <= acc) return (ScenarioKind)i;
        }
        return ScenarioKind::Kickoff;
    }

    static void SetBall(Arena* arena, Vec pos, Vec vel) {
        BallState bs = arena->ball->GetState();
        bs.pos = pos;
        bs.vel = vel;
        bs.angVel = Vec(0, 0, 0);
        arena->ball->SetState(bs);
    }

    static void SetCarPose(
        Car* car,
        Vec pos,
        Vec vel,
        float pitch = 0.0f,
        float yaw = 0.0f,
        float roll = 0.0f,
        float boost = 100.0f
    ) {
        CarState cs = car->GetState();
        cs.pos = pos;
        cs.vel = vel;
        cs.angVel = Vec(0, 0, 0);
        cs.rotMat = Angle(yaw, pitch, roll).ToRotMat();
        cs.boost = std::clamp(boost, 0.0f, 100.0f);
        cs.isDemoed = false;
        cs.hasJumped = false;
        cs.hasDoubleJumped = false;
        cs.hasFlipped = false;
        cs.isJumping = false;
        cs.isFlipping = false;
        car->SetState(cs);
    }

    static Vec SafeDir2(Vec v) {
        v.z = 0;
        float n = std::sqrt(v.x * v.x + v.y * v.y);
        if (n < 1e-3f) return Vec(0, 1, 0);
        return Vec(v.x / n, v.y / n, 0);
    }

    // Place a car with an explicit orientation (forward + up), used for wall poses.
    static void SetCarBasis(Car* car, Vec pos, Vec vel, Vec fwd, Vec up, float boost) {
        CarState cs = car->GetState();
        cs.pos = pos;
        cs.vel = vel;
        cs.angVel = Vec(0, 0, 0);
        fwd = fwd.Normalized();
        up = (up - fwd * up.Dot(fwd)).Normalized();
        cs.rotMat.forward = fwd;
        cs.rotMat.up = up;
        cs.rotMat.right = fwd.Cross(up);
        cs.boost = std::clamp(boost, 0.0f, 100.0f);
        cs.isDemoed = false;
        cs.hasJumped = false;
        cs.hasDoubleJumped = false;
        cs.hasFlipped = false;
        cs.isJumping = false;
        cs.isFlipping = false;
        car->SetState(cs);
    }

    void PlaceDefenders(const std::vector<Car*>& cars, Car* attacker, float attack_sign, bool far_space) {
        constexpr float PI = 3.14159265358979323846f;
        for (Car* car : cars) {
            if (car == attacker) continue;
            if (car->team == attacker->team) {
                SetCarPose(
                    car,
                    Vec(RandUniform(-1200.0f, 1200.0f), -attack_sign * 2200.0f, 17.0f),
                    Vec(0, 0, 0),
                    0.0f, attack_sign * (PI * 0.5f), 0.0f, 60.0f
                );
            } else {
                float dy = far_space
                    ? attack_sign * RandUniform(3300.0f, 4600.0f)
                    : attack_sign * RandUniform(1200.0f, 2600.0f);
                float dx = far_space
                    ? RandUniform(-1200.0f, 1200.0f)
                    : RandUniform(-1500.0f, 1500.0f);
                float yaw = (attack_sign > 0.0f) ? (-PI * 0.5f) : (PI * 0.5f);
                SetCarPose(
                    car,
                    Vec(dx, dy, 17.0f),
                    Vec(0, 0, 0),
                    0.0f, yaw, 0.0f, RandUniform(45.0f, 100.0f)
                );
            }
        }
    }

    void ResetArena(Arena* arena) override {
        constexpr float PI = 3.14159265358979323846f;
        int stage = 1;
        ScenarioKind scenario = ChooseScenario(stage);
        bool useReplay = false;
        if (cfg.replay_start_share > 0.0f && !ReplayStates().empty()) {
            float kick = std::max(0.0f, cfg.kickoff_start_share);
            float replay = std::max(0.0f, cfg.replay_start_share);
            float drill = std::max(0.0f, cfg.drill_start_share);
            float total = kick + replay + drill;
            if (total > 0.0f) {
                float r = RandUniform(0.0f, total);
                if (r < kick) {
                    scenario = ScenarioKind::Kickoff;
                } else if (r < kick + replay) {
                    scenario = ScenarioKind::Replay;
                    useReplay = true;
                } else if (scenario == ScenarioKind::Kickoff) {
                    const auto& p = cfg.curriculum.stages[std::clamp(stage - 1, 0, 3)];
                    float drills[5] = {
                        std::max(0.0f, p.ground_dribble_recovery),
                        std::max(0.0f, p.wall_roll_setup),
                        std::max(0.0f, p.wall_under_ball),
                        std::max(0.0f, p.air_dribble_setup),
                        std::max(0.0f, p.high_aerial_reset),
                    };
                    float dt = 0.0f;
                    for (float w : drills) dt += w;
                    if (dt <= 0.0f) scenario = ScenarioKind::GroundDribbleRecovery;
                    else {
                        float rr = RandUniform(0.0f, dt);
                        float acc = 0.0f;
                        scenario = ScenarioKind::GroundDribbleRecovery;
                        for (int i = 0; i < 5; ++i) {
                            acc += drills[i];
                            if (rr <= acc) { scenario = (ScenarioKind)(i + 1); break; }
                        }
                    }
                }
            }
        }
        if (arenaMeta) {
            arenaMeta->scenario = scenario;
            arenaMeta->stage = stage;
        }

        // Clean kickoff baseline so boost pads / timers are valid
        arena->ResetToRandomKickoff();

        if (useReplay) {
            const auto& states = ReplayStates();
            std::uniform_int_distribution<size_t> pick(0, states.size() - 1);
            ApplyReplayState(arena, states[pick(rng)]);
            return;
        }

        if (scenario == ScenarioKind::Kickoff)
            return;

        std::vector<Car*> cars(arena->_cars.begin(), arena->_cars.end());
        if (cars.empty()) return;

        std::uniform_int_distribution<size_t> carDist(0, cars.size() - 1);
        Car* attacker = cars[carDist(rng)];
        float attack_sign = (attacker->team == Team::BLUE) ? 1.0f : -1.0f;
        float side = (Rand01() < 0.5f) ? -1.0f : 1.0f;

        if (scenario == ScenarioKind::GroundDribbleRecovery) {
            float bx = RandUniform(-1800.0f, 1800.0f);
            float by = attack_sign * RandUniform(-1200.0f, 800.0f);
            SetBall(arena,
                Vec(bx, by, RandUniform(100.0f, 220.0f)),
                Vec(RandUniform(-250.0f, 250.0f), attack_sign * RandUniform(200.0f, 700.0f), RandUniform(0.0f, 200.0f))
            );
            bool drop_recovery = Rand01() < 0.4f;
            float az = drop_recovery ? RandUniform(180.0f, 380.0f) : 17.0f;
            float yaw = (attack_sign > 0.0f) ? (PI * 0.5f) : (-PI * 0.5f);
            float pitch = drop_recovery ? RandUniform(-0.35f, 0.25f) : 0.0f;
            SetCarPose(
                attacker,
                Vec(bx - side * RandUniform(150.0f, 450.0f), by - attack_sign * RandUniform(350.0f, 750.0f), az),
                Vec(RandUniform(-200.0f, 200.0f), attack_sign * RandUniform(600.0f, 1300.0f), drop_recovery ? -150.0f : 0.0f),
                pitch,
                yaw + RandUniform(-0.35f, 0.35f),
                drop_recovery ? RandUniform(-0.4f, 0.4f) : 0.0f,
                RandUniform(40.0f, 100.0f)
            );
            PlaceDefenders(cars, attacker, attack_sign, Rand01() < 0.5f);
        } else if (scenario == ScenarioKind::WallRollSetup) {
            // Wall hit drill: ball rolling up / along, or resting on, a side wall or the
            // opponent's back wall, with the car on the ground (sometimes already on the wall) near it.
            const float SW = RLGC::CommonValues::SIDE_WALL_X;
            const float BW = RLGC::CommonValues::BACK_WALL_Y;
            const bool back = Rand01() < 0.30f;
            const bool resting = Rand01() < 0.30f;
            Vec bpos, bvel, cpos, cvel, fwd, up;
            if (!back) {
                float bz = resting ? RandUniform(150.0f, 420.0f) : RandUniform(220.0f, 700.0f);
                float by = attack_sign * RandUniform(-1800.0f, 2200.0f);
                bpos = Vec(side * (SW - 93.15f - 2.0f), by, bz);
                if (resting)
                    bvel = Vec(0, attack_sign * RandUniform(0.0f, 120.0f), RandUniform(-40.0f, 40.0f));
                else
                    bvel = Vec(side * RandUniform(0.0f, 80.0f), attack_sign * RandUniform(300.0f, 900.0f), RandUniform(150.0f, 650.0f));
                bool car_on_wall = Rand01() < 0.30f;
                if (car_on_wall) {
                    cpos = Vec(side * (SW - 17.0f), by - attack_sign * RandUniform(250.0f, 600.0f), std::max(200.0f, bz - RandUniform(80.0f, 260.0f)));
                    fwd = Vec(0, attack_sign, 0.25f);
                    up = Vec(-side, 0, 0);
                    cvel = Vec(side * 60.0f, attack_sign * RandUniform(500.0f, 1000.0f), RandUniform(0.0f, 250.0f));
                } else {
                    cpos = Vec(side * (SW - RandUniform(350.0f, 900.0f)), by - attack_sign * RandUniform(500.0f, 1100.0f), 17.0f);
                    fwd = SafeDir2(bpos - cpos);
                    up = Vec(0, 0, 1);
                    cvel = fwd * RandUniform(700.0f, 1400.0f);
                }
            } else {
                // Opponent back wall (the wall behind the opponent's goal).
                float bx = side * RandUniform(1100.0f, 2700.0f);
                float bz = resting ? RandUniform(150.0f, 420.0f) : RandUniform(250.0f, 750.0f);
                bpos = Vec(bx, attack_sign * (BW - 93.15f - 2.0f), bz);
                if (resting)
                    bvel = Vec(RandUniform(-80.0f, 80.0f), 0, RandUniform(-40.0f, 40.0f));
                else
                    bvel = Vec(-side * RandUniform(200.0f, 700.0f), attack_sign * RandUniform(0.0f, 80.0f), RandUniform(150.0f, 600.0f));
                cpos = Vec(bx + side * RandUniform(100.0f, 500.0f), attack_sign * (BW - RandUniform(700.0f, 1400.0f)), 17.0f);
                fwd = SafeDir2(bpos - cpos);
                up = Vec(0, 0, 1);
                cvel = fwd * RandUniform(700.0f, 1400.0f);
            }
            SetBall(arena, bpos, bvel);
            SetCarBasis(attacker, cpos, cvel, fwd, up, RandUniform(30.0f, 80.0f));
            PlaceDefenders(cars, attacker, attack_sign, Rand01() < 0.6f);
        } else if (scenario == ScenarioKind::WallUnderBall) {
            // Off-wall drill: car driving on a side wall, ball just popped off that wall above/ahead of it.
            const float SW = RLGC::CommonValues::SIDE_WALL_X;
            float by = attack_sign * RandUniform(-1200.0f, 1800.0f);
            float bz = RandUniform(550.0f, 1100.0f);
            float off = RandUniform(160.0f, 420.0f);
            Vec bpos(side * (SW - 93.15f - off), by + attack_sign * RandUniform(50.0f, 350.0f), bz + RandUniform(80.0f, 300.0f));
            Vec bvel(-side * RandUniform(250.0f, 650.0f), attack_sign * RandUniform(250.0f, 750.0f), RandUniform(150.0f, 500.0f));
            SetBall(arena, bpos, bvel);
            float cz = std::max(220.0f, bz - RandUniform(120.0f, 320.0f));
            Vec cpos(side * (SW - 17.0f), by - attack_sign * RandUniform(0.0f, 200.0f), cz);
            Vec fwd(0, attack_sign, RandUniform(0.3f, 0.9f));
            Vec up(-side, 0, 0);
            Vec cvel(side * 60.0f, attack_sign * RandUniform(500.0f, 1000.0f), RandUniform(250.0f, 600.0f));
            SetCarBasis(attacker, cpos, cvel, fwd, up, RandUniform(50.0f, 100.0f));
            PlaceDefenders(cars, attacker, attack_sign, Rand01() < 0.7f);
        } else if (scenario == ScenarioKind::AirDribbleSetup) {
            // Air dribble drill: ball in the air ahead of / above the car, both moving toward the opponent half.
            float bx = side * RandUniform(300.0f, 2400.0f);
            float by = attack_sign * RandUniform(-1500.0f, 1500.0f);
            float bz = RandUniform(450.0f, 1000.0f);
            Vec bvel(-side * RandUniform(0.0f, 300.0f), attack_sign * RandUniform(400.0f, 900.0f), RandUniform(-100.0f, 300.0f));
            SetBall(arena, Vec(bx, by, bz), bvel);
            bool from_ground = Rand01() < 0.35f;
            float back = RandUniform(120.0f, 320.0f);
            Vec cpos, cvel, fwd;
            if (from_ground) {
                cpos = Vec(bx - bvel.x * 0.3f, by - attack_sign * (back + 350.0f), 17.0f);
                cvel = Vec(bvel.x, attack_sign * RandUniform(900.0f, 1400.0f), 0);
                fwd = Vec(bvel.x * 0.3f, attack_sign, 0.35f);
            } else {
                cpos = Vec(bx - bvel.x * 0.2f, by - attack_sign * back, std::max(120.0f, bz - RandUniform(120.0f, 260.0f)));
                cvel = Vec(bvel.x, attack_sign * RandUniform(600.0f, 1100.0f), RandUniform(150.0f, 450.0f));
                fwd = Vec(bvel.x * 0.3f, attack_sign, 0.45f);
            }
            SetCarBasis(attacker, cpos, cvel, fwd, Vec(0, 0, 1), RandUniform(35.0f, 80.0f));
            PlaceDefenders(cars, attacker, attack_sign, Rand01() < 0.7f);
        } else if (scenario == ScenarioKind::HighAerialReset) {
            // Reset drill: high ball near the car, full boost, car under the ball (half the time rolled over).
            float bx = side * RandUniform(200.0f, 1800.0f);
            float by = attack_sign * RandUniform(-800.0f, 2000.0f);
            float bz = RandUniform(1000.0f, 1600.0f);
            Vec bvel(-side * RandUniform(0.0f, 250.0f), attack_sign * RandUniform(200.0f, 650.0f), RandUniform(-50.0f, 250.0f));
            SetBall(arena, Vec(bx, by, bz), bvel);
            Vec cpos(bx - bvel.x * 0.2f + RandUniform(-60.0f, 60.0f), by - attack_sign * RandUniform(80.0f, 260.0f), bz - RandUniform(170.0f, 300.0f));
            Vec cvel(bvel.x, bvel.y, bvel.z + RandUniform(150.0f, 400.0f));
            bool inverted = Rand01() < 0.5f;
            Vec fwd(0, attack_sign, inverted ? -0.2f : 0.35f);
            Vec up = inverted ? Vec(0, 0, -1) : Vec(0, 0, 1);
            SetCarBasis(attacker, cpos, cvel, fwd, up, 100.0f);
            PlaceDefenders(cars, attacker, attack_sign, Rand01() < 0.8f);
        }
    }
};

} // namespace Freestyle
