#pragma once

#include <cmath>
#include <random>
#include <vector>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/StateSetters/StateSetter.h>
#include "Config.h"
#include "StatsTracker.h"

namespace Freestyle {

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
        if (arenaMeta) {
            arenaMeta->scenario = scenario;
            arenaMeta->stage = stage;
        }

        // Clean kickoff baseline so boost pads / timers are valid
        arena->ResetToRandomKickoff();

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
            float wx = side * (RLGC::CommonValues::SIDE_WALL_X - 240.0f);
            float by = attack_sign * RandUniform(-600.0f, 1400.0f);
            float bz = RandUniform(280.0f, 620.0f);
            SetBall(arena,
                Vec(wx, by, bz),
                Vec(side * 120.0f, attack_sign * RandUniform(350.0f, 750.0f), RandUniform(380.0f, 700.0f))
            );
            float yaw = std::atan2(attack_sign * 0.8f, side * 0.6f);
            SetCarPose(
                attacker,
                Vec(side * (RLGC::CommonValues::SIDE_WALL_X - 420.0f), by - attack_sign * RandUniform(280.0f, 520.0f), std::max(25.0f, bz - 220.0f)),
                Vec(side * 300.0f, attack_sign * RandUniform(550.0f, 950.0f), 250.0f),
                0.15f, yaw, 0.0f, RandUniform(75.0f, 100.0f)
            );
            PlaceDefenders(cars, attacker, attack_sign, Rand01() < 0.75f);
        } else if (scenario == ScenarioKind::WallUnderBall) {
            float wx = side * (RLGC::CommonValues::SIDE_WALL_X - 110.0f);
            float by = attack_sign * RandUniform(-200.0f, 1800.0f);
            float bz = RandUniform(650.0f, 1050.0f);
            SetBall(arena,
                Vec(wx - side * 40.0f, by, bz),
                Vec(-side * RandUniform(60.0f, 180.0f), attack_sign * RandUniform(250.0f, 600.0f), RandUniform(250.0f, 520.0f))
            );
            float roll = -side * (PI * 0.5f);
            float yaw = (attack_sign > 0.0f) ? (PI * 0.5f) : (-PI * 0.5f);
            SetCarPose(
                attacker,
                Vec(side * (RLGC::CommonValues::SIDE_WALL_X - 30.0f), by - attack_sign * 160.0f, bz - 220.0f),
                Vec(0.0f, attack_sign * RandUniform(400.0f, 800.0f), RandUniform(350.0f, 650.0f)),
                0.55f, yaw, roll, RandUniform(80.0f, 100.0f)
            );
            PlaceDefenders(cars, attacker, attack_sign, Rand01() < 0.80f);
        } else if (scenario == ScenarioKind::AirDribbleSetup) {
            float bx = side * RandUniform(400.0f, 2200.0f);
            float by = attack_sign * RandUniform(-400.0f, 1800.0f);
            float bz = RandUniform(750.0f, 1250.0f);
            float bvx = -side * RandUniform(150.0f, 450.0f);
            float bvy = attack_sign * RandUniform(450.0f, 850.0f);
            float bvz = RandUniform(150.0f, 420.0f);
            SetBall(arena, Vec(bx, by, bz), Vec(bvx, bvy, bvz));
            float yaw = std::atan2(bvy, bvx);
            SetCarPose(
                attacker,
                Vec(bx - bvx * 0.22f, by - bvy * 0.22f, bz - RandUniform(140.0f, 230.0f)),
                Vec(bvx * 1.05f, bvy * 1.05f, bvz + 120.0f),
                0.45f, yaw, 0.0f, RandUniform(80.0f, 100.0f)
            );
            PlaceDefenders(cars, attacker, attack_sign, Rand01() < 0.80f);
        } else if (scenario == ScenarioKind::HighAerialReset) {
            float bx = side * RandUniform(200.0f, 1600.0f);
            float by = attack_sign * RandUniform(200.0f, 2400.0f);
            float bz = RandUniform(1050.0f, 1550.0f);
            float bvx = -side * RandUniform(80.0f, 320.0f);
            float bvy = attack_sign * RandUniform(350.0f, 750.0f);
            float bvz = RandUniform(80.0f, 320.0f);
            SetBall(arena, Vec(bx, by, bz), Vec(bvx, bvy, bvz));
            float yaw = std::atan2(bvy, bvx);
            bool inverted = Rand01() < 0.5f;
            SetCarPose(
                attacker,
                Vec(bx - bvx * 0.25f, by - bvy * 0.25f, bz - RandUniform(190.0f, 310.0f)),
                Vec(bvx * 1.05f, bvy * 1.05f, bvz + 180.0f),
                0.35f, yaw, inverted ? PI : 0.0f, RandUniform(85.0f, 100.0f)
            );
            PlaceDefenders(cars, attacker, attack_sign, Rand01() < 0.85f);
        }
    }
};

} // namespace Freestyle
