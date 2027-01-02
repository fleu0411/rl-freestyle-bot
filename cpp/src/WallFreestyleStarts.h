#pragma once
#include <array>

namespace Freestyle {

enum class WallDrillVariant : int {
    PoppedOffWall = 0,     // Ball just popped off wall, car on wall or just jumped
    RollingUpWall = 1,     // Ball rolling up side wall, car climbing right behind
    UnderBallAir = 2,      // Car airborne under/behind ball with boost (dribble/reset/musty)
    NearWallMidAir = 3,    // Ground-to-wall curve or mid-air approach near side wall
    BallOnCarWall = 4,     // Car climbing side wall with the ball on its roof or hood
    AirDribbleMid = 5,     // Car directly under the ball, moving together toward the net
    ResetReady = 6         // Car without a flip, wheels facing a high ball within reach
};

constexpr int START_VARIANT_COUNT = 7;
constexpr int START_VARIANT_BUCKETS = START_VARIANT_COUNT + 1; // Last bucket: unknown starts

// Per-wall statistics include only the four original start types, which count toward gates.
constexpr int WALL_START_COUNT = 6;
constexpr int ALL_GATE_BUCKETS = START_VARIANT_BUCKETS + WALL_START_COUNT;

inline const char* WallStartName(int w) {
    static const char* names[WALL_START_COUNT] = {
        "SideOwnHalf", "SideOpponentHalf", "BackOwnHalf",
        "BackOpponentHalf", "CornerOwnHalf", "CornerOpponentHalf"
    };
    return w >= 0 && w < WALL_START_COUNT ? names[w] : "Unknown";
}

inline const char* StartVariantName(int v) {
    static const char* names[START_VARIANT_COUNT] = {
        "PoppedOffWall", "RollingUpWall", "UnderBallAir", "NearWallMidAir",
        "BallOnCarWall", "AirDribbleMid", "ResetReady"
    };
    return v >= 0 && v < START_VARIANT_COUNT ? names[v] : "Unknown";
}

// Relative weights per curriculum stage A-D; normalized when sampling.
using StartWeights = std::array<std::array<double, START_VARIANT_COUNT>, 4>;
inline StartWeights DefaultStartWeights() {
    return {{
        // Popped  Rolling Under  Near   BallOnCar AirMid ResetReady
        {{ 0.40,   0.20,   0.12,  0.08,  0.10,     0.10,  0.00 }},
        {{ 0.27,   0.15,   0.12,  0.06,  0.18,     0.22,  0.00 }},
        {{ 0.28,   0.10,   0.20,  0.04,  0.05,     0.08,  0.25 }},
        {{ 0.28,   0.10,   0.20,  0.04,  0.05,     0.08,  0.25 }}
    }};
}

} // namespace Freestyle
