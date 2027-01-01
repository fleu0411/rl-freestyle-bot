cmake_minimum_required(VERSION 3.16)
project(FreestyleGigaLearn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(LIBRARY_OUTPUT_PATH "${CMAKE_BINARY_DIR}")
set(EXECUTABLE_OUTPUT_PATH "${CMAKE_BINARY_DIR}")

# Locate GigaLearnCPP-Leak (either bundled in third_party/ or passed via -DGIGALEARN_DIR=...)
if (NOT DEFINED GIGALEARN_DIR)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/GigaLearnCPP-Leak/GigaLearnCPP/CMakeLists.txt")
        set(GIGALEARN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/GigaLearnCPP-Leak")
    elseif (EXISTS "/workspace/gigalearn-ref/GigaLearnCPP-Leak/GigaLearnCPP/CMakeLists.txt")
        set(GIGALEARN_DIR "/workspace/gigalearn-ref/GigaLearnCPP-Leak")
    else()
        message(FATAL_ERROR "GigaLearnCPP-Leak not found. Run cpp/scripts/setup_linux.sh or pass -DGIGALEARN_DIR=/path/to/GigaLearnCPP-Leak")
    endif()
endif()

message(STATUS "Using GigaLearnCPP from: ${GIGALEARN_DIR}")
add_subdirectory("${GIGALEARN_DIR}/GigaLearnCPP" "${CMAKE_BINARY_DIR}/GigaLearnCPP")

# Main C++ trainer executable
add_executable(FreestyleTrainer
    src/Main.cpp
    src/ExternalOpponent.cpp
)
target_include_directories(FreestyleTrainer PRIVATE src "${GIGALEARN_DIR}/GigaLearnCPP/src" /root/rl-freestyle-bot/cpp/third_party/libtorch/include /root/rl-freestyle-bot/cpp/third_party/libtorch/include/torch/csrc/api/include)
target_link_libraries(FreestyleTrainer PRIVATE GigaLearnCPP /root/rl-freestyle-bot/cpp/third_party/libtorch/lib/libtorch.so /root/rl-freestyle-bot/cpp/third_party/libtorch/lib/libtorch_cpu.so /root/rl-freestyle-bot/cpp/third_party/libtorch/lib/libc10.so)

# C++ unit test suite (rewards, detectors, combos, curriculum, obs/action)
add_executable(test_freestyle_rewards
    tests/test_freestyle_rewards.cpp
)
target_include_directories(test_freestyle_rewards PRIVATE src)
target_link_libraries(test_freestyle_rewards PRIVATE GigaLearnCPP)

# Coconut-style zero-sum reward tests
add_executable(test_coconut_rewards
    tests/test_coconut_rewards.cpp
)
target_include_directories(test_coconut_rewards PRIVATE src)
target_link_libraries(test_coconut_rewards PRIVATE GigaLearnCPP)

# League & Nexto 1v1 sim evaluator
find_package(Torch REQUIRED)
add_executable(eval_league
    eval_league.cpp
)
target_include_directories(eval_league PRIVATE src "${GIGALEARN_DIR}/GigaLearnCPP/src" /root/rl-freestyle-bot/cpp/third_party/libtorch/include /root/rl-freestyle-bot/cpp/third_party/libtorch/include/torch/csrc/api/include)
target_link_libraries(eval_league PRIVATE GigaLearnCPP "${TORCH_LIBRARIES}")


add_executable(WallFreestyleTrainer
    src/WallFreestyleMain.cpp
)
target_include_directories(WallFreestyleTrainer PRIVATE src "${GIGALEARN_DIR}/GigaLearnCPP/src")
target_link_libraries(WallFreestyleTrainer PRIVATE GigaLearnCPP)
