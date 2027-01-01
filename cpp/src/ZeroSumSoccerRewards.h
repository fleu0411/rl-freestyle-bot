#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

#include <RLGymCPP/Rewards/Reward.h>
#include "Config.h"
#include "Helpers.h"
#include "StatsTracker.h"

namespace Freestyle {

// Clean-room zero-sum 1v1 + contact-gated freestyle reward system.
// Every positive reward requires ball involvement or competitive field progress;
// all competitive terms are zero-sum against the opponent (r_i - mean(r_opp)).
enum class CoconutTerm : int {
    Goal = 0,
    GoalPotential,
    VelBallToGoal,
    ContactQuality,
    SpeedTowardBall,
    FaceBall,
    PossessionCarry,
    BoostEconomy,
    DemoAttack,
    ShadowDefense,
    Recover1v1,
    AerialTouch,
    AirDribble,
    FlipResetGated,
    Flick,
    PressureFlick,
    MustyFlick,
    WallPopSetup,
    ChainDashProgress,
    EmptyWallJump,
    ShotOnTarget,
    DefensiveClear,
    Kickoff,
    RoofDribble,
    SpeedFlip,
    Count
};

inline constexpr int kNumCoconutTerms = (int)CoconutTerm::Count;

inline const char* CoconutTermName(int idx) {
    static constexpr const char* kNames[kNumCoconutTerms] = {
        "goal",
        "goal_potential",
        "vel_ball_to_goal",
        "contact_quality",
        "speed_toward_ball",
        "face_ball",
        "possession_carry",
        "boost_economy",
        "demo_attack",
        "shadow_defense",
        "recover_1v1",
        "aerial_touch",
        "air_dribble",
        "flip_reset_gated",
        "flick",
        "pressure_flick",
        "musty_flick",
        "wall_pop_setup",
        "chain_dash_progress",
        "empty_wall_jump",
        "shot_on_target",
        "defensive_clear",
        "kickoff",
        "roof_dribble",
        "speed_flip"
    };
    if (idx < 0 || idx >= kNumCoconutTerms) return "unknown";
    return kNames[idx];
}

// Solid angle of triangle (a, b, c) as viewed from origin o (Van Oosterom & Strackee formula).
inline float TriangleSolidAngle(const Vec& o, const Vec& a, const Vec& b, const Vec& c) {
    Vec ra = SafeUnit(a - o);
    Vec rb = SafeUnit(b - o);
    Vec rc = SafeUnit(c - o);
    Vec crossBC{
        rb.y * rc.z - rb.z * rc.y,
        rb.z * rc.x - rb.x * rc.z,
        rb.x * rc.y - rb.y * rc.x
    };
    float num = std::fabs(ra.Dot(crossBC));
    float den = 1.0f + ra.Dot(rb) + rb.Dot(rc) + rc.Dot(ra);
    return 2.0f * std::atan2(num, std::max(1e-6f, den));
}

// Approximate solid angle subtended by a Soccar goal mouth at y = goalY from ball position.
inline float GoalMouthSolidAngle(const Vec& ballPos, float goalY) {
    constexpr float halfW = 892.755f;
    constexpr float goalH = 642.775f;
    Vec bl{-halfW, goalY, 0.0f};
    Vec br{ halfW, goalY, 0.0f};
    Vec tr{ halfW, goalY, goalH};
    Vec tl{-halfW, goalY, goalH};
    return TriangleSolidAngle(ballPos, bl, br, tr) + TriangleSolidAngle(ballPos, bl, tr, tl);
}

// Smooth potential in [0, 1] representing Blue's goal-scoring probability from ball position.
inline float ComputeBlueGoalPotential(const RLGC::GameState& state) {
    if (state.goalScored) {
        return (state.ball.pos.y > 0.0f) ? 1.0f : 0.0f;
    }
    float angOrange = GoalMouthSolidAngle(state.ball.pos, RLGC::CommonValues::BACK_WALL_Y);
    float angBlue   = GoalMouthSolidAngle(state.ball.pos, -RLGC::CommonValues::BACK_WALL_Y);
    float denom = angOrange + angBlue;
    if (denom < 1e-6f) return 0.5f;
    return std::clamp(angOrange / denom, 0.0f, 1.0f);
}

// Predict whether the ball reaches the opponent goal mouth, including floor bounces.
inline bool IsBallOnTarget(const Vec& p, const Vec& v, Team attackingTeam) {
    const float dir = (attackingTeam == Team::BLUE) ? 1.0f : -1.0f;
    const float vy = v.y * dir;
    const float remaining = (float)RLGC::CommonValues::BACK_WALL_Y - p.y * dir;
    if (vy <= 1.0f || remaining <= 0.0f) return false;
    const float t = remaining / vy;
    if (t > 3.5f) return false;

    const float x = p.x + v.x * t;
    if (std::fabs(x) > 892.755f - 40.0f) return false;

    constexpr float g = 650.0f;
    constexpr float floorZ = 92.75f;
    constexpr float ceilingZ = 2044.0f - 92.75f;
    float z = std::max(floorZ, p.z);
    float vz = v.z;
    float left = t;
    for (int bounce = 0; bounce < 8; ++bounce) {
        const float segment = left;
        const float h = std::max(0.0f, z - floorZ);
        if (h <= 0.01f && std::fabs(vz) < 80.0f) return true; // rolling along the floor
        const float hit = (vz + std::sqrt(vz * vz + 2.0f * g * h)) / g;
        const float span = std::min(segment, hit);
        if (vz > 0.0f) {
            const float apex = std::min(span, vz / g);
            if (z + vz * apex - 0.5f * g * apex * apex > ceilingZ) return false;
        }
        if (hit > left) {
            z = z + vz * left - 0.5f * g * left * left;
            return z <= 642.775f - 20.0f;
        }
        vz = -0.6f * (vz - g * hit);
        z = floorZ;
        left -= hit;
    }
    return false;
}

// Potential for recovering to the goal side of a ball that is moving toward our net.
// Active anywhere on the field, so recovery starts before a counter enters our half.
// Non-positive exposure: creating an attack never gives the opposing defender a bonus.
inline float ComputeDefensiveRecoveryPotential(const RLGC::Player& car, const RLGC::GameState& state) {
    if (state.goalScored) return 0.0f;
    const float dir = (car.team == Team::BLUE) ? 1.0f : -1.0f;
    const float incoming = -state.ball.vel.y * dir;
    const float threat = std::clamp((incoming - 150.0f) / 850.0f, 0.0f, 1.0f);
    if (threat <= 0.0f) return 0.0f;
    if (car.isDemoed) return -threat;

    const Vec own = OwnGoalPos(car);
    const Vec b{state.ball.pos.x, state.ball.pos.y, 0.0f};
    const Vec g{own.x, own.y, 0.0f};
    const Vec c{car.pos.x, car.pos.y, 0.0f};
    const float len = SafeNorm2D(g - b);
    const Vec toward_own = (len > 1.0f) ? SafeUnit(g - b) : Vec{0.0f, -dir, 0.0f};
    const float near = std::min(150.0f, len * 0.30f);
    const float far = std::min(1100.0f, len * 0.85f);
    const float along = std::clamp((c - b).Dot(toward_own), near, far);
    const Vec target = b + toward_own * along;
    const float excess = std::max(0.0f, SafeNorm2D(c - target) - 150.0f);
    return -threat * (excess / (1400.0f + excess));
}

struct CoconutRewardStepOutput {
    std::vector<float> total;
    std::vector<std::array<float, kNumCoconutTerms>> weighted_terms;
};

class ZeroSumSoccerRewardSystem : public RLGC::Reward {
public:
    const KitConfig& cfg;
    StatsTracker* stats;
    ArenaEpisodeMeta* arenaMeta;

    float dt;
    float gamma;
    int step_count = 0;
    bool episode_counted = false;

    float prev_blue_goal_pot = 0.5f;
    Vec prev_ball_pos{0, 0, 93.15f};
    Vec prev_ball_vel{0, 0, 0};

    std::array<float, kNumCoconutTerms> w{};

    struct CarState {
        bool prev_on_surface = true;
        bool prev_on_wall = false;
        bool prev_had_flip = true;
        bool prev_is_flipping = false;
        bool prev_has_flipped = false;
        bool prev_demoed = false;
        float prev_boost = 33.0f;
        float prev_speed = 0.0f;
        float prev_horiz_speed = 0.0f;
        float prev_z = 17.0f;
        float last_wall_z = 0.0f;
        Vec wall_normal{0, 0, 0};
        float wall_limit = 4096.0f;

        int air_steps = 0;
        float air_travel_dist = 0.0f;
        Vec prev_pos{0, 0, 17.0f};

        int last_touch_step = -999;
        int last_air_touch_step = -999;
        int air_dribble_touches = 0;

        // Ground carry / flick tracking
        int last_carry_step = -999;
        int last_flick_step = -999;
        int last_musty_step = -999;

        // Flip reset (gated: pays ONLY when reset flip is actually used on ball)
        bool reset_armed = false;
        int reset_armed_step = -999;
        bool reset_flip_fired = false;
        int reset_flip_step = -999;

        // Wall pop setup (touch near wall -> follow-up airborne touch)
        bool wall_pop_armed = false;
        int wall_pop_step = -999;

        // Empty wall jump anti-farm
        bool empty_wj_active = false;
        int empty_wj_start = -999;
        int last_empty_wj_pen = -999;

        // Shadow defense potential
        bool shadow_gate_on = false;
        float prev_shadow_phi = 0.0f;

        // Real dash toward ball tracking (wave/wall dash only; plain ground flip = 0)
        int last_flip_step = -999;
        bool flip_was_airborne = false;
        float flip_z = 17.0f;
        float flip_vz = 0.0f;
        float flip_speed = 0.0f;
        float flip_horiz = 0.0f;
        bool flip_kind_wall = false;
        Vec flip_up{0, 0, 1};
        int last_dash_step = -999;
        int episode_dash_rewards = 0;

        int roof_steps = 0;
        int roof_paid_steps = 0;
        float roof_best_progress = -10000.0f;
        // Last step the ball was balanced on the roof (strict), and how long that carry lasted.
        int last_roof_bal_step = -999;
        int roof_carry_len = 0;

        // Speed flip (dodge that adds useful velocity)
        bool left_ground_from_floor = false;
        bool sf_active = false;
        int sf_start = -999;
        Vec sf_dir{0, 0, 0};
        float sf_base = 0.0f;
        int last_sf_reward_step = -9999;
        bool sf_watch_landing = false;
        int sf_dodge_step = -999;
        int sf_bad_land_step = -999;
        bool sf_bad_pending = false;

        // Kickoff approach tracking
        bool ko_dodge = false;
        int ko_dodge_step = -999;
        float ko_dodge_base_fwd = 0.0f;
        bool ko_dodge_diag = false;
        bool ko_dodge_paid = false;
        bool ko_cancel_paid = false;
        float ko_prev_dist = -1.0f;
        int ko_paid_steps = 0;

        // Wall touch / air dribble anti-farm
        int last_wall_touch_step = -9999;
        float ad_best_progress = -10000.0f;
        int ad_paid_touches = 0;
    };

    std::unordered_map<uint32_t, CarState> cars;
    std::array<int, 2> last_shot_step{{-9999, -9999}};
    std::array<int, 2> last_clear_step{{-9999, -9999}};
    std::array<bool, 2> shot_active{{false, false}};
    std::array<bool, 2> defense_eligible{{true, true}};
    std::array<bool, 2> cleared_this_step{{false, false}};
    bool kickoff_active = false;
    int kickoff_first_step = -1;
    std::unordered_map<uint32_t, float> kickoff_start_dist;

    ZeroSumSoccerRewardSystem(
        const KitConfig& config,
        StatsTracker* statsTracker = nullptr,
        ArenaEpisodeMeta* meta = nullptr
    ) : cfg(config),
        stats(statsTracker),
        arenaMeta(meta),
        dt((float)config.action_repeat / 120.0f),
        gamma(config.gae_gamma)
    {
        w[(int)CoconutTerm::Goal]              = cfg.GetWeight("goal", 130.0f);
        w[(int)CoconutTerm::GoalPotential]     = cfg.GetWeight("goal_potential", 6.0f);
        w[(int)CoconutTerm::VelBallToGoal]     = cfg.GetWeight("vel_ball_to_goal", 2.0f);
        w[(int)CoconutTerm::ContactQuality]    = cfg.GetWeight("contact_quality", 12.0f);
        w[(int)CoconutTerm::SpeedTowardBall]   = cfg.GetWeight("speed_toward_ball", 0.35f);
        w[(int)CoconutTerm::FaceBall]          = cfg.GetWeight("face_ball", 0.08f);
        w[(int)CoconutTerm::PossessionCarry]   = cfg.GetWeight("possession_carry", 0.45f);
        w[(int)CoconutTerm::Kickoff]           = cfg.GetWeight("kickoff", 25.0f);
        w[(int)CoconutTerm::RoofDribble]       = cfg.GetWeight("roof_dribble", 14.0f);
        w[(int)CoconutTerm::BoostEconomy]      = cfg.GetWeight("boost_economy", 1.0f);
        w[(int)CoconutTerm::DemoAttack]        = cfg.GetWeight("demo_attack", 6.0f);
        w[(int)CoconutTerm::ShadowDefense]     = cfg.GetWeight("shadow_defense", 16.0f);
        w[(int)CoconutTerm::Recover1v1]        = cfg.GetWeight("recover_1v1", 1.5f);
        w[(int)CoconutTerm::AerialTouch]       = cfg.GetWeight("aerial_touch", 4.0f);
        w[(int)CoconutTerm::AirDribble]        = cfg.GetWeight("air_dribble", 3.5f);
        w[(int)CoconutTerm::FlipResetGated]    = cfg.GetWeight("flip_reset_gated", 14.0f);
        w[(int)CoconutTerm::Flick]             = cfg.GetWeight("flick", 12.0f);
        w[(int)CoconutTerm::PressureFlick]     = cfg.GetWeight("pressure_flick", 10.0f);
        w[(int)CoconutTerm::MustyFlick]        = cfg.GetWeight("musty_flick", 6.0f);
        w[(int)CoconutTerm::WallPopSetup]      = cfg.GetWeight("wall_pop_setup", 3.0f);
        w[(int)CoconutTerm::ChainDashProgress] = cfg.GetWeight("chain_dash_progress", 0.8f);
        w[(int)CoconutTerm::EmptyWallJump]     = cfg.GetWeight("empty_wall_jump", -1.0f);
        w[(int)CoconutTerm::ShotOnTarget]      = cfg.GetWeight("shot_on_target", 30.0f);
        w[(int)CoconutTerm::DefensiveClear]    = cfg.GetWeight("defensive_clear", 24.0f);
        w[(int)CoconutTerm::SpeedFlip]         = cfg.GetWeight("speed_flip", 7.0f);
    }

    void Reset(const RLGC::GameState& initialState) override {
        step_count = 0;
        episode_counted = false;
        prev_blue_goal_pot = ComputeBlueGoalPotential(initialState);
        prev_ball_pos = initialState.ball.pos;
        prev_ball_vel = initialState.ball.vel;
        cars.clear();
        last_shot_step.fill(-9999);
        last_clear_step.fill(-9999);
        shot_active.fill(false);
        defense_eligible.fill(true);
        cleared_this_step.fill(false);
        kickoff_active = arenaMeta && arenaMeta->scenario == ScenarioKind::Kickoff;
        kickoff_first_step = -1;
        kickoff_start_dist.clear();

        for (const auto& p : initialState.players) {
            kickoff_start_dist[p.carId] = SafeNorm2D(initialState.ball.pos - p.pos);
            CarState s;
            bool on_wall = IsOnWall(p);
            bool surface = IsOnArenaSurface(p) || on_wall;
            s.prev_on_surface = surface;
            s.prev_on_wall = on_wall;
            s.prev_had_flip = p.HasFlipOrJump();
            s.prev_is_flipping = p.isFlipping;
            s.prev_has_flipped = p.hasFlipped;
            s.prev_demoed = p.isDemoed;
            s.prev_boost = p.boost;
            s.prev_speed = SafeNorm(p.vel);
            s.prev_horiz_speed = SafeNorm2D(p.vel);
            s.prev_z = p.pos.z;
            s.prev_pos = p.pos;
            s.air_steps = surface ? 0 : 2;
            s.shadow_gate_on = true;
            s.prev_shadow_phi = ComputeDefensiveRecoveryPotential(p, initialState);
            if (on_wall) {
                s.last_wall_z = p.pos.z;
                if (std::fabs(p.rotMat.up.x) >= std::fabs(p.rotMat.up.y)) {
                    s.wall_normal = Vec{(p.pos.x > 0.0f) ? -1.0f : 1.0f, 0.0f, 0.0f};
                    s.wall_limit = RLGC::CommonValues::SIDE_WALL_X;
                } else {
                    s.wall_normal = Vec{0.0f, (p.pos.y > 0.0f) ? -1.0f : 1.0f, 0.0f};
                    s.wall_limit = RLGC::CommonValues::BACK_WALL_Y;
                }
            }
            cars[p.carId] = s;
        }
    }

    CoconutRewardStepOutput ComputeDetailed(const RLGC::GameState& state, bool isFinal) {
        step_count++;
        const int now = step_count;
        const size_t n = state.players.size();

        CoconutRewardStepOutput out;
        out.total.assign(n, 0.0f);
        out.weighted_terms.assign(n, {});

        const Vec& bpos = state.ball.pos;
        const Vec& bvel = state.ball.vel;
        float delta_bvel = SafeNorm(bvel - prev_ball_vel);

        float cur_blue_pot = ComputeBlueGoalPotential(state);
        float delta_blue_pot = cur_blue_pot - prev_blue_goal_pot;

        int wave_max_steps = std::max(1, (int)std::lround(0.14f / dt));
        int wall_max_steps = std::max(1, (int)std::lround(0.25f / dt));
        int flick_win = std::max(3, (int)std::lround(0.35f / dt));
        int reset_use_win = std::max(8, (int)std::lround(2.50f / dt));
        int wall_pop_win = std::max(6, (int)std::lround(1.40f / dt));
        int empty_grace = std::max(3, (int)std::lround(0.60f / dt));
        int empty_cd = std::max(8, (int)std::lround(1.50f / dt));

        // A paid shot stays locked while it remains on target.
        for (int t = 0; t < 2; ++t) {
            const Team team = (t == 0) ? Team::BLUE : Team::ORANGE;
            const float dir = (t == 0) ? 1.0f : -1.0f;
            if (shot_active[t] && !(prev_ball_vel.y * dir >= 900.0f && IsBallOnTarget(prev_ball_pos, prev_ball_vel, team)))
                shot_active[t] = false;
            cleared_this_step[t] = false;
        }

        std::vector<std::array<float, kNumCoconutTerms>> raw_w(n);
        std::vector<float> comp_sum(n, 0.0f);
        std::vector<float> indiv_sum(n, 0.0f);

        for (size_t i = 0; i < n; ++i) {
            const auto& car = state.players[i];
            auto& s = cars[car.carId];
            auto& wt = raw_w[i];
            wt.fill(0.0f);

            const Vec& pos = car.pos;
            const Vec& vel = car.vel;
            const Vec& fwd = car.rotMat.forward;
            const Vec& up = car.rotMat.up;
            float speed = SafeNorm(vel);
            float hspeed = SafeNorm2D(vel);
            float dist_ball = SafeNorm(bpos - pos);
            float opp_dist_ball = NearestOpponentDistance(car.carId, car.team, bpos, state);
            Vec att_goal = AttackGoalPos(car);
            Vec def_goal = OwnGoalPos(car);
            Vec to_att = SafeUnit(att_goal - bpos);
            Vec to_own = SafeUnit(def_goal - bpos);
            Vec to_ball = SafeUnit(bpos - pos);
            float vel_to_goal = std::clamp(bvel.Dot(to_att) / RLGC::CommonValues::BALL_MAX_SPEED, -1.0f, 1.0f);

            bool on_wall = IsOnWall(car);
            bool surface = IsOnArenaSurface(car) || on_wall;
            bool airborne = !surface;
            bool floor = surface && !on_wall && pos.z < 120.0f && up.z > 0.72f;
            bool just_landed = (!s.prev_on_surface) && surface;
            bool departed_wall = s.prev_on_wall && airborne;
            bool has_flip = car.HasFlipOrJump();
            bool flip_triggered = (car.isFlipping && !s.prev_is_flipping)
                               || (car.hasFlipped && !s.prev_has_flipped);
            bool touched = car.ballTouchedStep;

            if (on_wall) {
                s.last_wall_z = pos.z;
                if (std::fabs(up.x) >= std::fabs(up.y)) {
                    s.wall_normal = Vec{(pos.x > 0.0f) ? -1.0f : 1.0f, 0.0f, 0.0f};
                    s.wall_limit = RLGC::CommonValues::SIDE_WALL_X;
                } else {
                    s.wall_normal = Vec{0.0f, (pos.y > 0.0f) ? -1.0f : 1.0f, 0.0f};
                    s.wall_limit = RLGC::CommonValues::BACK_WALL_Y;
                }
            }

            if (airborne) {
                s.air_travel_dist += SafeNorm(pos - s.prev_pos);
            } else {
                s.air_travel_dist = 0.0f;
                s.air_dribble_touches = 0;
                s.reset_armed = false;
                s.reset_flip_fired = false;
            }

            // 1. Goal scored / conceded
            if (state.goalScored) {
                float g = TeamScored(state, car.team) ? 1.0f : -1.0f;
                wt[(int)CoconutTerm::Goal] = g * w[(int)CoconutTerm::Goal];
            }

            // 2. Potential-based goal probability shaping (non-farmable)
            float signed_dp = (car.team == Team::BLUE) ? delta_blue_pot : -delta_blue_pot;
            wt[(int)CoconutTerm::GoalPotential] = (2.0f * signed_dp) * w[(int)CoconutTerm::GoalPotential];

            // 3. Ball velocity toward opponent goal
            wt[(int)CoconutTerm::VelBallToGoal] = vel_to_goal * w[(int)CoconutTerm::VelBallToGoal];

            if (!car.isDemoed) {
                // 4. Speed toward ball (small, tapered when defending)
                float v_to_ball = vel.Dot(to_ball) / RLGC::CommonValues::CAR_MAX_SPEED;
                bool ball_threat = (bvel.Dot(to_own) > 250.0f) && (opp_dist_ball + 250.0f < dist_ball);
                float stb = ball_threat ? (std::max(0.0f, v_to_ball) * 0.25f) : std::max(0.0f, v_to_ball);
                // Attacking pace: when the ball is not threatening our net and we are not ahead of it,
                // reward raw speed (ramps from 1000 to 2300 uu/s). Zero while defending, so it
                // cannot pull the car out of a defensive position.
                const float pace_dir = (car.team == Team::BLUE) ? 1.0f : -1.0f;
                const bool ahead_of_ball = (pos.y - bpos.y) * pace_dir > 150.0f;
                const bool ball_incoming = bvel.Dot(to_own) > 250.0f;
                if (!ball_threat && !ball_incoming && !ahead_of_ball) {
                    // Ramp starts at 1300 (was 1000) so the pay gradient favours ~1800-2300 uu/s.
                    const float pace = std::clamp((speed - 1300.0f) / 1000.0f, 0.0f, 1.0f);
                    stb += 0.6f * pace;
                    // Hesitation: slow (<500 uu/s) while close to a non-threatening ball and not
                    // carrying it on the roof. Small, and never applied while defending.
                    const Vec hrel = bpos - pos;
                    const bool roof_now = floor && car.isOnGround && up.z > 0.85f
                        && hrel.Dot(fwd) >= -60.0f && hrel.Dot(fwd) <= 85.0f
                        && std::fabs(hrel.Dot(car.rotMat.right)) <= 65.0f
                        && (bpos.z - pos.z) >= 108.0f && (bpos.z - pos.z) <= 185.0f
                        && bpos.z >= 125.0f && SafeNorm(bvel - vel) < 320.0f;
                    if (dist_ball < 700.0f && speed < 500.0f && floor && !roof_now) {
                        stb -= 0.5f * (1.0f - speed / 500.0f);
                    }
                }
                wt[(int)CoconutTerm::SpeedTowardBall] = stb * w[(int)CoconutTerm::SpeedTowardBall];

                // 5. Face ball (tiny)
                if (dist_ball < 3000.0f) {
                    float fb = std::max(0.0f, fwd.Dot(to_ball));
                    wt[(int)CoconutTerm::FaceBall] = fb * w[(int)CoconutTerm::FaceBall];
                }

                // 6. Contact quality touches
                if (touched) {
                    if (stats) stats->ball_touches.fetch_add(1, std::memory_order_relaxed);
                    if ((now - s.last_touch_step) >= 3) {
                        float imp = std::min(1.0f, delta_bvel / 1600.0f);
                        float goal_bonus = std::max(0.0f, vel_to_goal);
                        // Penalize soft accidental wheel touches near floor
                        bool soft_wheel = (pos.z < 120.0f && up.Dot(to_ball) < -0.5f && delta_bvel < 350.0f);
                        float cq = (0.30f + 0.70f * imp + 0.45f * goal_bonus) * (soft_wheel ? 0.4f : 1.0f);
                        wt[(int)CoconutTerm::ContactQuality] = cq * w[(int)CoconutTerm::ContactQuality];
                        s.last_touch_step = now;
                    }
                }

                // 7. Possession & ground carry toward opponent net
                float dist_2d = SafeNorm2D(bpos - pos);
                float rel_spd = SafeNorm(bvel - vel);
                bool on_roof = floor && dist_2d < 165.0f && bpos.z >= 105.0f && bpos.z <= 235.0f && rel_spd < 480.0f;
                if (on_roof) {
                    s.last_carry_step = now;
                }
                bool close_control = (dist_ball < 260.0f) && (dist_ball <= opp_dist_ball + 100.0f)
                                  && ((now - s.last_touch_step) <= (int)std::lround(1.2f / dt));
                float fwd_prog = bvel.Dot(to_att);
                const Vec roof_rel = bpos - pos;
                const float roof_long = roof_rel.Dot(fwd);
                const float roof_lat = roof_rel.Dot(car.rotMat.right);
                const float roof_height = bpos.z - pos.z;
                // Ball balanced over the hood/roof, rather than pushed along the floor in front.
                const bool balanced_on_roof = floor && car.isOnGround && up.z > 0.85f
                    && roof_long >= -60.0f && roof_long <= 85.0f
                    && std::fabs(roof_lat) <= 65.0f
                    && roof_height >= 108.0f && roof_height <= 185.0f
                    && bpos.z >= 125.0f && rel_spd < 320.0f;

                if ((close_control || on_roof) && !balanced_on_roof && fwd_prog > 150.0f) {
                    float scale = std::clamp(fwd_prog / 1400.0f, 0.0f, 1.0f);
                    float mult = on_roof ? 1.0f : 0.6f;
                    wt[(int)CoconutTerm::PossessionCarry] = (0.35f + 0.65f * scale) * mult * w[(int)CoconutTerm::PossessionCarry];
                    if (stats) stats->ground_pushes.fetch_add(1, std::memory_order_relaxed);
                }
                // Preserve the legacy counter; roof_dribbles is the stricter separate measure.
                if (on_roof && fwd_prog > 150.0f && stats)
                    stats->ground_dribbles.fetch_add(1, std::memory_order_relaxed);

                const float roof_dir = (car.team == Team::BLUE) ? 1.0f : -1.0f;
                const bool roof_advancing = balanced_on_roof && !state.goalScored
                    && fwd_prog > 300.0f && vel.Dot(to_att) > 250.0f
                    && fwd.y * roof_dir > 0.3f
                    && (bpos.y - prev_ball_pos.y) * roof_dir > 0.0f;
                if (balanced_on_roof && !state.goalScored) {
                    s.roof_carry_len = (now - s.last_roof_bal_step <= 2) ? s.roof_carry_len + 1 : 1;
                    s.last_roof_bal_step = now;
                }
                if (roof_advancing) {
                    s.roof_steps++;
                    const int sustain = std::max(1, (int)std::lround(0.40f / dt));
                    const int roof_cap = std::max(1, (int)std::lround(3.0f / dt));
                    if (s.roof_steps == sustain && stats)
                        stats->roof_dribbles.fetch_add(1, std::memory_order_relaxed);
                    if (s.roof_steps >= sustain) {
                        if (stats) stats->roof_dribble_steps.fetch_add(1, std::memory_order_relaxed);
                        const float along = bpos.y * roof_dir;
                        if (along > s.roof_best_progress) {
                            s.roof_best_progress = along;
                            if (s.roof_paid_steps < roof_cap) {
                                const float scale = std::clamp(fwd_prog / 1400.0f, 0.0f, 1.0f);
                                // Longer carries pay more per step: 1x at the 0.4 s sustain point,
                                // ramping to 2.5x once the carry has lasted ~2.4 s.
                                const float held_s = (float)(s.roof_steps - sustain) * dt;
                                const float dur_mult = 1.0f + 1.5f * std::clamp(held_s / 2.0f, 0.0f, 1.0f);
                                wt[(int)CoconutTerm::RoofDribble] = (0.45f + 0.55f * scale) * dur_mult
                                    * w[(int)CoconutTerm::RoofDribble];
                                s.roof_paid_steps++;
                            }
                        }
                    }
                } else {
                    s.roof_steps = 0;
                }

                // 8. Boost economy (change + small keep - waste)
                float b_now = std::clamp(car.boost / 100.0f, 0.0f, 1.0f);
                float b_prev = std::clamp(s.prev_boost / 100.0f, 0.0f, 1.0f);
                float b_delta = std::sqrt(b_now) - std::sqrt(b_prev);
                float b_pickup = (b_delta > 0.01f) ? b_delta : 0.0f;
                bool boosting = (car.lastControls.boost > 0.5f && car.boost > 0.0f);
                float b_waste = 0.0f;
                // No penalty for boosting at supersonic speed and no reward for holding boost:
                // both discouraged committing to speed.
                if (boosting && dist_ball > 1800.0f && vel.Dot(to_ball) < 0.0f) b_waste += 0.20f;
                float b_keep = 0.0f;
                wt[(int)CoconutTerm::BoostEconomy] = (b_pickup + b_keep - b_waste) * w[(int)CoconutTerm::BoostEconomy];

                // 9. Victim-gated demos / attacking bumps
                float demo_val = 0.0f;
                if (car.eventState.demo) {
                    demo_val += 1.0f;
                } else if (car.eventState.bump && !car.eventState.bumped) {
                    // Only reward bump when near play (not random mid-field bump)
                    if (dist_ball < 2200.0f) demo_val += 0.15f;
                }
                if (car.eventState.demoed || (car.isDemoed && !s.prev_demoed)) {
                    demo_val -= 1.0f;
                }
                wt[(int)CoconutTerm::DemoAttack] = demo_val * w[(int)CoconutTerm::DemoAttack];

                // 10. Full-field defensive recovery. Zero while the ball moves toward the opponent,
                // continuous across threat transitions; differences telescope over cycles.
                {
                    // Do not refund outstanding defensive exposure when a goal or episode ends.
                    if (isFinal || state.goalScored) {
                        wt[(int)CoconutTerm::ShadowDefense] = 0.0f;
                    } else if (s.shadow_gate_on) {
                        const float phi = ComputeDefensiveRecoveryPotential(car, state);
                        wt[(int)CoconutTerm::ShadowDefense] =
                            (phi - s.prev_shadow_phi) * w[(int)CoconutTerm::ShadowDefense];
                    }
                    const float phi = (isFinal || state.goalScored)
                        ? s.prev_shadow_phi : ComputeDefensiveRecoveryPotential(car, state);
                    s.shadow_gate_on = true;
                    s.prev_shadow_phi = phi;
                }

                // 11. 1v1 Recovery (only after airborne ball interaction, never aimless flips)
                bool recent_air_ball = (now - s.last_air_touch_step) <= (int)std::lround(2.0f / dt);
                if (just_landed && floor && s.air_steps >= 6 && recent_air_ball) {
                    float align_vel = fwd.Dot(SafeUnit(vel));
                    float align_ball = fwd.Dot(to_ball);
                    if (align_vel > 0.65f && align_ball > 0.20f && speed > 650.0f) {
                        float rec = align_vel * std::min(1.0f, speed / RLGC::CommonValues::CAR_MAX_SPEED);
                        wt[(int)CoconutTerm::Recover1v1] = rec * w[(int)CoconutTerm::Recover1v1];
                    }
                }

                // 12. Aerial touch (height + airborne travel distance)
                if (touched && airborne && bpos.z > 280.0f && pos.z > 220.0f) {
                    float h_frac = std::clamp((bpos.z - 280.0f) / 1400.0f, 0.0f, 1.0f);
                    float d_frac = std::clamp(s.air_travel_dist / 1500.0f, 0.0f, 1.0f);
                    float at_val = 0.35f + 0.45f * h_frac + 0.35f * d_frac;
                    wt[(int)CoconutTerm::AerialTouch] = at_val * w[(int)CoconutTerm::AerialTouch];
                    s.last_air_touch_step = now;
                    s.air_dribble_touches++;
                    if (stats) {
                        stats->air_touches.fetch_add(1, std::memory_order_relaxed);
                        stats->aerial_touches.fetch_add(1, std::memory_order_relaxed);
                    }
                }

                // 13. Touch-gated air dribble (follow-up airborne touches + brief carry toward opponent net)
                if (airborne && bpos.z > 280.0f && pos.z > 200.0f && s.air_dribble_touches >= 1) {
                    bool recent_at = (now - s.last_air_touch_step) <= std::max(2, (int)std::lround(0.55f / dt));
                    if (s.air_dribble_touches <= 1 && touched) {
                        s.ad_best_progress = bpos.y * ((car.team == Team::BLUE) ? 1.0f : -1.0f);
                        s.ad_paid_touches = 0;
                    }
                    if (recent_at && dist_ball < 260.0f && vel_to_goal > 0.05f) {
                        const float prog = bpos.y * ((car.team == Team::BLUE) ? 1.0f : -1.0f);
                        float ad = 0.0f;
                        if (touched && s.air_dribble_touches >= 2) {
                            // Follow-up touch pays only if the ball got further toward the opponent
                            // goal since the last paid air touch, and at most 4 paid touches per carry.
                            if (prog > s.ad_best_progress + 120.0f && s.ad_paid_touches < 4) {
                                ad = 0.60f + 0.60f * vel_to_goal;
                                s.ad_best_progress = prog;
                                s.ad_paid_touches++;
                                if (stats) stats->air_dribble_touches.fetch_add(1, std::memory_order_relaxed);
                            }
                        } else if (!touched && prog >= s.ad_best_progress - 50.0f) {
                            // Brief carry between touches: only while not losing ground.
                            ad = 0.12f * (0.4f + 0.6f * vel_to_goal);
                        }
                        wt[(int)CoconutTerm::AirDribble] = ad * w[(int)CoconutTerm::AirDribble];
                    }
                }

                // 14. Flip reset GATED (ZERO reward on obtain; pays ONLY when reset flip is used on ball!)
                if (airborne && pos.z > 280.0f && bpos.z > 320.0f) {
                    bool gained_flip = (!s.prev_had_flip) && has_flip;
                    Vec car_down = Vec{-up.x, -up.y, -up.z};
                    bool underside_ball = car_down.Dot(to_ball) > 0.45f && dist_ball < 260.0f;
                    if (gained_flip && underside_ball && !s.reset_armed) {
                        s.reset_armed = true;
                        s.reset_armed_step = now;
                        s.reset_flip_fired = false;
                    }
                }
                if (s.reset_armed) {
                    if ((now - s.reset_armed_step) > reset_use_win) {
                        s.reset_armed = false;
                        s.reset_flip_fired = false;
                    } else {
                        if (flip_triggered && !s.reset_flip_fired) {
                            s.reset_flip_fired = true;
                            s.reset_flip_step = now;
                        }
                        if (s.reset_flip_fired && touched && (now - s.reset_flip_step) <= std::max(4, (int)std::lround(0.75f / dt))) {
                            float shot_scale = 0.50f + std::max(0.0f, vel_to_goal) * 1.25f;
                            float imp_scale = std::min(1.2f, delta_bvel / 1200.0f);
                            wt[(int)CoconutTerm::FlipResetGated] = (shot_scale * (0.5f + 0.5f * imp_scale)) * w[(int)CoconutTerm::FlipResetGated];
                            s.reset_armed = false;
                            s.reset_flip_fired = false;
                            if (stats) stats->flip_resets.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }

                // 15 & 16. Flick & Pressure Flick (dodge off carry launching ball toward goal)
                // Flick off a real roof carry. Gated on the strict balanced-on-roof state (not the
                // loose "near and above" carry), within 0.45 s. Flat flicks count too: the ball must
                // either pop up or leave fast toward the opponent goal.
                const int roof_flick_win = std::max(3, (int)std::lround(0.45f / dt));
                bool recent_carry = (now - s.last_roof_bal_step) <= roof_flick_win;
                bool is_dodging = car.isFlipping || car.hasFlipped;
                const float flick_dir = (car.team == Team::BLUE) ? 1.0f : -1.0f;
                const float flick_goalward = bvel.y * flick_dir;
                if (recent_carry && is_dodging && touched
                    && delta_bvel > 450.0f && (bvel.z > 140.0f || flick_goalward > 1100.0f)
                    && vel_to_goal > 0.15f
                    && (now - s.last_flick_step) >= 10) {
                    float power = std::min(1.5f, delta_bvel / 1100.0f);
                    float shot = 0.6f + std::min(1.0f, vel_to_goal * 1.3f);
                    // Longer preceding roof carry -> more credit (up to 1.75x at ~1.5 s).
                    const float carry_s = (float)s.roof_carry_len * dt;
                    const float carry_mult = 1.0f + 0.75f * std::clamp(carry_s / 1.5f, 0.0f, 1.0f);
                    // Flick that puts the ball on target pays extra.
                    const bool flick_on_target = flick_goalward >= 900.0f && IsBallOnTarget(bpos, bvel, car.team);
                    const float target_mult = flick_on_target ? 1.6f : 1.0f;
                    const float flick_val = power * shot * carry_mult * target_mult;
                    wt[(int)CoconutTerm::Flick] = flick_val * w[(int)CoconutTerm::Flick];
                    if (stats) stats->flicks.fetch_add(1, std::memory_order_relaxed);
                    if (opp_dist_ball < 1300.0f) {
                        wt[(int)CoconutTerm::PressureFlick] = flick_val * w[(int)CoconutTerm::PressureFlick];
                    }
                    s.last_flick_step = now;
                    s.last_carry_step = -999;
                    s.last_roof_bal_step = -999;
                }

                // 17. Musty flick (backflip scoop touch from below/behind ball toward goal)
                bool is_backflip = car.flipRelTorque.y < -0.5f;
                if (touched && (car.isFlipping || (now - s.last_flip_step) <= 4)
                    && is_backflip && delta_bvel > 500.0f && bvel.z > 200.0f
                    && vel_to_goal > 0.15f && (now - s.last_musty_step) >= 15) {
                    float power = std::min(1.5f, delta_bvel / 1200.0f);
                    wt[(int)CoconutTerm::MustyFlick] = (power * (0.5f + vel_to_goal)) * w[(int)CoconutTerm::MustyFlick];
                    s.last_musty_step = now;
                    if (stats) stats->musty.fetch_add(1, std::memory_order_relaxed);
                }

                // 18. Wall pop setup (ZERO reward for takeoff without ball; pays ONLY on wall ball-pop + follow-up air touch)
                float side_wall_dist = RLGC::CommonValues::SIDE_WALL_X - std::fabs(bpos.x);
                if (touched && side_wall_dist < 240.0f && bpos.z > 140.0f) {
                    float infield_sign = (bpos.x > 0.0f) ? -1.0f : 1.0f;
                    float infield_v = bvel.x * infield_sign;
                    if (bvel.z > 500.0f && infield_v > 500.0f && !s.wall_pop_armed) {
                        float pop_score = 0.30f + 0.35f * std::min(1.0f, bvel.z / 1500.0f) + 0.35f * std::min(1.0f, infield_v / 1500.0f);
                        wt[(int)CoconutTerm::WallPopSetup] = pop_score * w[(int)CoconutTerm::WallPopSetup];
                        s.wall_pop_armed = true;
                        s.wall_pop_step = now;
                        if (stats) stats->wall_takeoffs.fetch_add(1, std::memory_order_relaxed);
                    }
                } else if (s.wall_pop_armed) {
                    if (surface || (now - s.wall_pop_step) > wall_pop_win) {
                        s.wall_pop_armed = false;
                    } else if (touched && airborne && bpos.z > 250.0f && dist_ball < 260.0f) {
                        wt[(int)CoconutTerm::WallPopSetup] = 1.0f * w[(int)CoconutTerm::WallPopSetup];
                        s.wall_pop_armed = false;
                        if (stats) stats->wall_takeoff_air_touch.fetch_add(1, std::memory_order_relaxed);
                    }
                }

                // 18b. Wall touch that sends the ball toward the opponent half (side or back wall).
                // Counted in wall_pop_setup. Pays once per touch with a 1 s cooldown, scaled by how
                // goalward the ball leaves; nothing for wall touches that send it back toward our half.
                {
                    const float wdir = (car.team == Team::BLUE) ? 1.0f : -1.0f;
                    const bool ball_near_wall = (RLGC::CommonValues::SIDE_WALL_X - std::fabs(bpos.x)) < 320.0f
                                             || (RLGC::CommonValues::BACK_WALL_Y - std::fabs(bpos.y)) < 320.0f;
                    const bool car_at_wall = on_wall || s.prev_on_wall
                        || (RLGC::CommonValues::SIDE_WALL_X - std::fabs(pos.x)) < 300.0f
                        || (RLGC::CommonValues::BACK_WALL_Y - std::fabs(pos.y)) < 300.0f;
                    if (touched && ball_near_wall && car_at_wall && bpos.z > 120.0f
                        && (now - s.last_wall_touch_step) >= std::max(4, (int)std::lround(1.0f / dt))) {
                        s.last_wall_touch_step = now;
                        if (stats) stats->wall_touches.fetch_add(1, std::memory_order_relaxed);
                        const float goalward = bvel.y * wdir;
                        const float gained = (bvel.y - prev_ball_vel.y) * wdir;
                        if (goalward > 300.0f && gained > 150.0f) {
                            float wv = 0.35f + 0.65f * std::min(1.0f, goalward / 1800.0f);
                            wt[(int)CoconutTerm::WallPopSetup] += wv * w[(int)CoconutTerm::WallPopSetup];
                        }
                    }
                }

                // 19. Real wave/wall dash ONLY when advancing toward the ball (plain ground flip = 0)
                if (flip_triggered) {
                    s.flip_kind_wall = (s.prev_on_wall || on_wall);
                    s.flip_up = up;
                    s.last_flip_step = now;
                    s.flip_was_airborne = (!s.prev_on_surface) && (!surface) && (s.air_steps >= 1);
                    s.flip_z = pos.z;
                    s.flip_vz = vel.z;
                    s.flip_speed = s.prev_speed;
                    s.flip_horiz = s.prev_horiz_speed;
                }
                int since_flip = now - s.last_flip_step;
                bool dash_ready = (now - s.last_dash_step) >= 4;
                bool toward_ball_good = (SafeUnit(vel).Dot(to_ball) > 0.65f) && (dist_ball < 3200.0f) && (dist_ball > 300.0f);
                if (dash_ready && !touched && s.last_flip_step > 0 && s.episode_dash_rewards < 4 && toward_ball_good) {
                    float dh = hspeed - s.prev_horiz_speed;
                    float ds = speed - s.prev_speed;
                    bool real_wave = just_landed && floor && s.flip_was_airborne
                                  && since_flip >= 1 && since_flip <= wave_max_steps
                                  && s.flip_vz <= 60.0f && s.flip_z <= 115.0f
                                  && up.z > 0.78f && dh > 260.0f && (hspeed - s.flip_horiz) > 220.0f;
                    bool real_wall = on_wall && s.flip_kind_wall && pos.z > 200.0f
                                  && since_flip >= 1 && since_flip <= wall_max_steps
                                  && ds > 240.0f && (speed - s.flip_speed) > 200.0f && speed > 900.0f;
                    if (real_wave || real_wall) {
                        wt[(int)CoconutTerm::ChainDashProgress] = 1.0f * w[(int)CoconutTerm::ChainDashProgress];
                        s.last_dash_step = now;
                        s.last_flip_step = -999;
                        s.flip_was_airborne = false;
                        s.episode_dash_rewards++;
                        if (stats) {
                            if (real_wave) stats->wave_dash.fetch_add(1, std::memory_order_relaxed);
                            if (real_wall) stats->wall_dash.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }

                // 21. Hard shot on target: actual contact must add meaningful goalward speed.
                const int team_idx = (car.team == Team::BLUE) ? 0 : 1;
                const float attack_dir = (car.team == Team::BLUE) ? 1.0f : -1.0f;
                const Team other_team = (car.team == Team::BLUE) ? Team::ORANGE : Team::BLUE;
                const float before_attack = prev_ball_vel.y * attack_dir;
                const float after_attack = bvel.y * attack_dir;
                bool paid_shot = false;
                if (touched) {
                    const float remaining = (float)RLGC::CommonValues::BACK_WALL_Y - prev_ball_pos.y * attack_dir;
                    const bool direct_goal = state.goalScored && TeamScored(state, car.team);
                    const bool wrong_goal = state.goalScored && !TeamScored(state, car.team);
                    const int shot_cd = std::max(1, (int)std::lround(2.0f / dt));
                    if (remaining > 0.0f && !wrong_goal
                        && after_attack >= 1200.0f
                        && (after_attack - before_attack) >= 400.0f
                        && !shot_active[team_idx]
                        && (now - last_shot_step[team_idx]) >= shot_cd) {
                        const bool on_target = direct_goal || IsBallOnTarget(bpos, bvel, car.team);
                        if (on_target) {
                            const float power = std::clamp((after_attack - 1200.0f) / 1800.0f, 0.0f, 1.0f);
                            const float proximity = 1.0f - 0.25f * std::clamp(remaining / 7000.0f, 0.0f, 1.0f);
                            wt[(int)CoconutTerm::ShotOnTarget] = (0.55f + 0.45f * power) * proximity
                                * w[(int)CoconutTerm::ShotOnTarget];
                            last_shot_step[team_idx] = now;
                            shot_active[team_idx] = true;
                            paid_shot = true;
                        }
                    }

                    // 22. Defensive clear / save: only a contact that stops an incoming threat.
                    const float incoming = -before_attack;
                    const float incoming_after = -after_attack;
                    const bool own_half = (-prev_ball_pos.y * attack_dir) >= -200.0f;
                    const int clear_cd = std::max(1, (int)std::lround(2.0f / dt));
                    if (!paid_shot && own_half && incoming >= 300.0f && !wrong_goal
                        && defense_eligible[team_idx]
                        && (now - last_clear_step[team_idx]) >= clear_cd) {
                        const bool save = IsBallOnTarget(prev_ball_pos, prev_ball_vel, other_team);
                        const bool still_danger = !state.goalScored && IsBallOnTarget(bpos, bvel, other_team);
                        const bool cleared = after_attack >= 250.0f;
                        const bool blocked = save && incoming_after <= 0.0f;
                        if ((save || incoming >= 450.0f) && !still_danger && (cleared || blocked)
                            && (after_attack - before_attack) >= 600.0f) {
                            const float danger = std::clamp(incoming / 2500.0f, 0.0f, 1.0f);
                            const float value = save ? (0.85f + 0.40f * danger) : (0.45f + 0.40f * danger);
                            wt[(int)CoconutTerm::DefensiveClear] = value * w[(int)CoconutTerm::DefensiveClear];
                            last_clear_step[team_idx] = now;
                            defense_eligible[team_idx] = false;
                            cleared_this_step[team_idx] = true;
                            if (stats) stats->saves_clears.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }

                // 20. Empty wall jump penalty (individual penalty, NOT zero-summed so opponent doesn't farm it)
                bool jumped_off_wall = departed_wall && (car.hasJumped || car.isJumping) && (vel.Dot(s.wall_normal) > 80.0f);
                if (s.empty_wj_active) {
                    if (touched || surface) {
                        s.empty_wj_active = false;
                    } else if ((now - s.empty_wj_start) >= empty_grace) {
                        if (dist_ball > 800.0f && pos.z > 350.0f && (now - s.last_empty_wj_pen) >= empty_cd) {
                            wt[(int)CoconutTerm::EmptyWallJump] = 1.0f * w[(int)CoconutTerm::EmptyWallJump]; // negative weight
                            s.last_empty_wj_pen = now;
                            if (stats) stats->empty_wall_jump.fetch_add(1, std::memory_order_relaxed);
                        }
                        s.empty_wj_active = false;
                    }
                } else if (jumped_off_wall && !touched && dist_ball > 800.0f && s.last_wall_z >= 350.0f && vel.z > -250.0f) {
                    s.empty_wj_active = true;
                    s.empty_wj_start = now;
                }
            }

            // 22. Speed flip: a dodge that adds useful velocity toward the current target.
            // Target = ball when attacking/challenging; own goal side when recovering/shadowing.
            // Requires >800 uu from the ball and a jump that started from the floor. Pays on the
            // gain (>300 uu/s within ~0.6 s), scaled by the gain, max once per 1.5 s.
            // Small penalty if the dodge ends on the roof/side and the car is not back on its
            // wheels within 1 s.
            const bool sf_flip_triggered = (car.isFlipping && !s.prev_is_flipping)
                                        || (car.hasFlipped && !s.prev_has_flipped);
            if (!car.isDemoed) {
                const float sf_dir_sign = (car.team == Team::BLUE) ? 1.0f : -1.0f;
                if (s.prev_on_surface && !surface) {
                    s.left_ground_from_floor = !s.prev_on_wall && s.prev_z < 120.0f;
                }
                if (sf_flip_triggered && airborne && s.left_ground_from_floor && dist_ball > 800.0f
                    && !s.sf_active) {
                    const bool ball_toward_own = bvel.Dot(to_own) > 250.0f;
                    const bool ahead_of_ball = (pos.y - bpos.y) * sf_dir_sign > 150.0f;
                    const bool recovering = ball_toward_own || ahead_of_ball;
                    Vec target_dir;
                    if (recovering) {
                        Vec own = OwnGoalPos(car);
                        // Goal-side recovery point: toward own goal but not past it.
                        target_dir = SafeUnit(Vec(own.x * 0.5f, own.y, 0) - Vec(pos.x, pos.y, 0));
                    } else {
                        target_dir = SafeUnit(Vec(bpos.x - pos.x, bpos.y - pos.y, 0));
                    }
                    s.sf_active = true;
                    s.sf_start = now;
                    s.sf_dir = target_dir;
                    s.sf_base = Vec(vel.x, vel.y, 0).Dot(target_dir);
                    s.sf_watch_landing = true;
                    s.sf_dodge_step = now;
                    s.sf_bad_pending = false;
                }
                const int sf_win = std::max(3, (int)std::lround(0.60f / dt));
                if (s.sf_active) {
                    if ((now - s.sf_start) > sf_win || touched) {
                        s.sf_active = false;
                    } else {
                        float comp = Vec(vel.x, vel.y, 0).Dot(s.sf_dir);
                        float gain = comp - s.sf_base;
                        const int sf_cd = std::max(6, (int)std::lround(1.5f / dt));
                        if (gain > 300.0f && (now - s.last_sf_reward_step) >= sf_cd) {
                            float v = std::min(1.5f, gain / 500.0f);
                            wt[(int)CoconutTerm::SpeedFlip] += v * w[(int)CoconutTerm::SpeedFlip];
                            s.last_sf_reward_step = now;
                            s.sf_active = false;
                            if (stats) stats->speed_flips.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
                // Bad landing after any dodge that started from the floor
                if (sf_flip_triggered && airborne && s.left_ground_from_floor) {
                    s.sf_watch_landing = true;
                    s.sf_dodge_step = now;
                }
                const int one_sec = std::max(4, (int)std::lround(1.0f / dt));
                if (s.sf_watch_landing && surface && (now - s.sf_dodge_step) >= 2) {
                    s.sf_watch_landing = false;
                    if (up.z < 0.3f) {
                        s.sf_bad_pending = true;
                        s.sf_bad_land_step = now;
                    }
                } else if (s.sf_watch_landing && (now - s.sf_dodge_step) > std::max(8, (int)std::lround(2.5f / dt))) {
                    s.sf_watch_landing = false;
                }
                if (s.sf_bad_pending) {
                    if (up.z > 0.7f && surface) {
                        s.sf_bad_pending = false; // recovered
                    } else if ((now - s.sf_bad_land_step) >= one_sec) {
                        wt[(int)CoconutTerm::SpeedFlip] -= 0.35f * w[(int)CoconutTerm::SpeedFlip];
                        s.sf_bad_pending = false;
                    }
                }
            } else {
                s.sf_active = false;
                s.sf_watch_landing = false;
                s.sf_bad_pending = false;
            }

            // Freestyle ramp: aerial / air-dribble / wall / reset / musty terms start small and
            // ramp linearly to full weight over freestyle_ramp_steps, so fine-tuning keeps core play.
            if (cfg.freestyle_ramp_steps > 0 && stats) {
                const double ts = (double)stats->cumulative_timesteps.load(std::memory_order_relaxed);
                const float t = (float)std::clamp(ts / (double)cfg.freestyle_ramp_steps, 0.0, 1.0);
                const float fs = cfg.freestyle_start_scale + (1.0f - cfg.freestyle_start_scale) * t;
                for (int k : {(int)CoconutTerm::AerialTouch, (int)CoconutTerm::AirDribble, (int)CoconutTerm::FlipResetGated,
                              (int)CoconutTerm::MustyFlick, (int)CoconutTerm::WallPopSetup}) {
                    wt[k] *= fs;
                }
            }

            if (car.isDemoed) s.roof_steps = 0;

            // Sum competitive vs individual terms
            float csum = 0.0f;
            for (int k = 0; k < kNumCoconutTerms; ++k) {
                if (k == (int)CoconutTerm::EmptyWallJump) {
                    indiv_sum[i] += wt[k];
                } else {
                    csum += wt[k];
                }
            }
            comp_sum[i] = csum;
            out.weighted_terms[i] = wt;

            // Update per-car state
            s.air_steps = surface ? 0 : (s.air_steps + 1);
            s.prev_on_surface = surface;
            s.prev_on_wall = on_wall;
            s.prev_had_flip = has_flip;
            s.prev_is_flipping = car.isFlipping;
            s.prev_has_flipped = car.hasFlipped;
            s.prev_demoed = car.isDemoed;
            s.prev_boost = car.boost;
            s.prev_speed = speed;
            s.prev_horiz_speed = hspeed;
            s.prev_z = pos.z;
            s.prev_pos = pos;
        }

        // Track possession for shot deduplication and to prevent self-created defensive rewards.
        {
            bool team_touched[2] = {false, false};
            for (const auto& p : state.players) {
                if (p.ballTouchedStep && !p.isDemoed)
                    team_touched[(p.team == Team::BLUE) ? 0 : 1] = true;
            }
            for (int t = 0; t < 2; ++t) {
                const float dir = (t == 0) ? 1.0f : -1.0f;
                const int o = 1 - t;
                if (team_touched[o] && !team_touched[t]) {
                    shot_active[t] = false;
                    defense_eligible[t] = true;
                } else if (team_touched[t] && !team_touched[o]) {
                    const float before_in = -prev_ball_vel.y * dir;
                    const float after_in = -bvel.y * dir;
                    if (after_in > 250.0f && after_in > before_in + 150.0f)
                        defense_eligible[t] = false; // sent the ball toward own net
                } else if (team_touched[t] && team_touched[o]) {
                    defense_eligible[t] = true;
                }
                if (cleared_this_step[t])
                    defense_eligible[t] = false;
            }
        }

        // Kickoff: first contact and the outcome of the first contest are each paid only once.
        if (kickoff_active) {
            auto addKickoff = [&](size_t idx, float value) {
                const float r = value * w[(int)CoconutTerm::Kickoff];
                const int k = (int)CoconutTerm::Kickoff;
                raw_w[idx][k] += r;
                out.weighted_terms[idx][k] += r;
                comp_sum[idx] += r;
            };
            const float elapsed = now * dt;
            if (kickoff_first_step < 0) {
                bool touched_team[2] = {false, false};
                int touchers[2] = {0, 0};
                for (size_t i = 0; i < n; ++i) {
                    const auto& p = state.players[i];
                    if (p.ballTouchedStep && !p.isDemoed) {
                        const int t = (p.team == Team::BLUE) ? 0 : 1;
                        touched_team[t] = true;
                        touchers[t]++;
                    }
                }
                if (touchers[0] + touchers[1] > 0) {
                    if (elapsed <= 5.0f) {
                        kickoff_first_step = now;
                        if (stats) {
                            stats->kickoff_first_touch_count.fetch_add(1, std::memory_order_relaxed);
                            stats->AddAtomicDouble(stats->kickoff_first_touch_time_sum, (double)elapsed);
                        }
                        const bool contested = touched_team[0] && touched_team[1];
                        for (size_t i = 0; i < n; ++i) {
                            const auto& p = state.players[i];
                            if (!p.ballTouchedStep || p.isDemoed) continue;
                            const int t = (p.team == Team::BLUE) ? 0 : 1;
                            const float average_speed = kickoff_start_dist[p.carId] / std::max(elapsed, dt);
                            const float fast = std::clamp((average_speed - 900.0f) / 800.0f, 0.0f, 1.0f);
                            const float first = (contested ? 0.10f : 0.25f) + 0.35f * fast;
                            addKickoff(i, first / (float)touchers[t]);
                        }
                    } else {
                        kickoff_active = false;
                    }
                } else if (elapsed > 5.0f || isFinal || state.goalScored) {
                    kickoff_active = false;
                }
            }
            if (kickoff_active && kickoff_first_step > 0) {
                const int settle = std::max(1, (int)std::lround(0.50f / dt));
                if ((now - kickoff_first_step) >= settle || isFinal || state.goalScored) {
                    int winner = -1;
                    float strength = 0.0f;
                    if (state.goalScored) {
                        winner = (bpos.y > 0.0f) ? 0 : 1;
                        strength = 1.0f;
                    } else {
                        const float combined = 0.55f * std::clamp(bpos.y / 500.0f, -1.0f, 1.0f)
                                             + 0.45f * std::clamp(bvel.y / 1400.0f, -1.0f, 1.0f);
                        if (bpos.y > 30.0f && combined > 0.0f) {
                            winner = 0;
                            strength = combined;
                        } else if (bpos.y < -30.0f && combined < 0.0f) {
                            winner = 1;
                            strength = -combined;
                        }
                    }
                    if (winner >= 0) {
                        const Team win_team = (winner == 0) ? Team::BLUE : Team::ORANGE;
                        int count = 0;
                        for (const auto& p : state.players)
                            if (p.team == win_team) count++;
                        if (count > 0) {
                            for (size_t i = 0; i < n; ++i)
                                if (state.players[i].team == win_team)
                                    addKickoff(i, 0.60f * strength / (float)count);
                        }
                    }
                    kickoff_active = false;
                }
            }
        }

        // Kickoff approach (until first touch, first ~1.5 s): zero-sum via the kickoff term.
        // Rewards closing on the ball and holding boost, pays a dodge that raises forward speed,
        // with a bonus for a diagonal dodge plus a quick flip-cancel (pitch back to level within
        // ~0.35 s, car upright, speed > ~1700). Penalizes stopping or turning away.
        if (kickoff_active && kickoff_first_step < 0 && (now * dt) <= 1.5f) {
            auto addKO = [&](size_t idx, float value) {
                const float r = value * w[(int)CoconutTerm::Kickoff];
                const int k = (int)CoconutTerm::Kickoff;
                raw_w[idx][k] += r;
                out.weighted_terms[idx][k] += r;
                comp_sum[idx] += r;
            };
            const int cancel_win = std::max(2, (int)std::lround(0.35f / dt));
            for (size_t i = 0; i < n; ++i) {
                const auto& car = state.players[i];
                auto& s = cars[car.carId];
                if (car.isDemoed) continue;
                const Vec& pos = car.pos;
                const Vec& vel = car.vel;
                const Vec& fwd = car.rotMat.forward;
                float speed = SafeNorm(vel);
                float dist = SafeNorm2D(bpos - pos);
                Vec to_ball = SafeUnit(Vec(bpos.x - pos.x, bpos.y - pos.y, 0));
                float v_close = Vec(vel.x, vel.y, 0).Dot(to_ball);
                float facing = Vec(fwd.x, fwd.y, 0).Dot(to_ball);
                float val = 0.0f;
                // Closing: distance covered toward the ball this step, relative pace.
                if (s.ko_prev_dist >= 0.0f) {
                    float closed = s.ko_prev_dist - dist;
                    val += 0.010f * std::clamp(closed / 60.0f, -1.0f, 1.5f);
                }
                s.ko_prev_dist = dist;
                val += 0.020f * std::clamp(v_close / 2300.0f, -1.0f, 1.0f);
                // Boost held on approach
                if (car.lastControls.boost > 0.5f && car.boost > 0.0f && v_close > 300.0f) val += 0.012f;
                // Stopping or turning away
                if (speed < 400.0f && (now * dt) > 0.5f) val -= 0.030f;
                if (facing < 0.0f) val -= 0.030f;

                bool flip_now = (car.isFlipping && !s.prev_is_flipping) || (car.hasFlipped && !s.prev_has_flipped);
                if (flip_now && !s.ko_dodge && dist > 500.0f) {
                    s.ko_dodge = true;
                    s.ko_dodge_step = now;
                    s.ko_dodge_base_fwd = Vec(vel.x, vel.y, 0).Dot(to_ball);
                    const float tx = car.flipRelTorque.x, ty = car.flipRelTorque.y;
                    s.ko_dodge_diag = (std::fabs(tx) > 0.3f && ty > 0.3f);
                    s.ko_dodge_paid = false;
                    s.ko_cancel_paid = false;
                }
                if (s.ko_dodge) {
                    const int since = now - s.ko_dodge_step;
                    float fwd_comp = Vec(vel.x, vel.y, 0).Dot(to_ball);
                    float gain = fwd_comp - s.ko_dodge_base_fwd;
                    if (!s.ko_dodge_paid && since <= std::max(3, (int)std::lround(0.6f / dt)) && gain > 250.0f) {
                        val += 0.25f * std::min(1.5f, gain / 500.0f);
                        s.ko_dodge_paid = true;
                        if (stats) stats->kickoff_speedflips.fetch_add(1, std::memory_order_relaxed);
                    }
                    // Flip cancel: diagonal dodge, nose brought back to level quickly, upright, fast.
                    if (s.ko_dodge_paid && !s.ko_cancel_paid && s.ko_dodge_diag && since >= 1 && since <= cancel_win
                        && std::fabs(fwd.z) < 0.25f && car.rotMat.up.z > 0.7f && speed > 1700.0f) {
                        val += 0.20f;
                        s.ko_cancel_paid = true;
                    }
                    if (since > std::max(4, (int)std::lround(0.7f / dt))) s.ko_dodge = false;
                }
                if (val != 0.0f) addKO(i, val);
            }
        }

        // Full zero-sum across all competitive terms: r_i' = r_i - mean(r_opp) + individual_penalties
        for (size_t i = 0; i < n; ++i) {
            float opp_sum = 0.0f;
            int opp_cnt = 0;
            for (size_t j = 0; j < n; ++j) {
                if (i != j && state.players[j].team != state.players[i].team) {
                    opp_sum += comp_sum[j];
                    opp_cnt++;
                }
            }
            float opp_mean = (opp_cnt > 0) ? (opp_sum / (float)opp_cnt) : 0.0f;
            out.total[i] = (comp_sum[i] - opp_mean) + indiv_sum[i];

            if (stats) {
                for (int k = 0; k < kNumCoconutTerms; ++k) {
                    float a = std::fabs(raw_w[i][k]);
                    if (a > 0.0f) {
                        stats->AddRewardShareSample(k, (double)a);
                    }
                }
            }
        }

        if (stats) {
            if (state.goalScored)
                stats->goals.fetch_add(1, std::memory_order_relaxed);
            if (isFinal && !episode_counted) {
                episode_counted = true;
                ScenarioKind sc = arenaMeta ? arenaMeta->scenario : ScenarioKind::Kickoff;
                int stg = arenaMeta ? arenaMeta->stage : 1;
                stats->RecordGameEnd(sc, stg, state.goalScored);
            }
        }

        prev_blue_goal_pot = cur_blue_pot;
        prev_ball_pos = bpos;
        prev_ball_vel = bvel;
        return out;
    }

    std::vector<float> GetAllRewards(const RLGC::GameState& state, bool isFinal) override {
        return ComputeDetailed(state, isFinal).total;
    }

    std::string GetName() override { return "ZeroSumSoccerRewardSystem"; }
};

} // namespace Freestyle
