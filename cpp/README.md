# FreestyleRL GigaLearnCPP Trainer (C++)

High-throughput C++20 port of the FreestyleRL training kit built on [ZealanL/GigaLearnCPP-Leak](https://github.com/ZealanL/GigaLearnCPP-Leak) + RocketSim + LibTorch.

## What Is Included
- **Full reward parity** (`cpp/src/GeneralRewards.h`, `MovementRewards.h`, `WallTakeoffDetector.h`, `FreestyleRewards.h`, `CombinedReward.h`): all weights loaded from `config.yaml` on startup/resume, including strict wall takeoff detection, empty wall jump penalty (`-0.25`), wave/zap/wall/chain dashes, half flip, flip reset, multi-reset, flip-after-reset, musty, maktuf, arsenal, all 3 freestyle combos (`combo_dribble_reset`, `combo_takeoff_dribble`, `combo_takeoff_chain`), space-awareness multiplier, dense-reward annealing (50M -> 500M), and zero-sum opponent blending (`0.35`).
- **4-stage curriculum & all 6 drills** (`cpp/src/CurriculumStateSetter.h`): `kickoff`, `ground_dribble_recovery`, `wall_roll_setup`, `wall_under_ball`, `air_dribble_setup`, `high_aerial_reset`.
- **Standard GigaLearn obs & actions**: `RLGC::DefaultObs` (89 dims for 1v1) + `RLGC::DefaultAction` (90-action lookup table with action masking), tick skip 8, gamma 0.992, 3x512 LayerNorm+ReLU policy/critic.
- **Remote-friendly JSON stats**: writes `data/training_stats.json` and `data/progress.json` every PPO iteration (steps, SPS, elapsed, stage, avg reward, and all mechanic/game counters) alongside clean console logs.
- **RLBot v5 play**: copy any saved checkpoint folder from `checkpoints_cpp/<timesteps>/` into the kit's `checkpoints_cpp/` folder on Windows and run `Play vs Bot.bat`. `rlbot_bot/bot.py` automatically detects `POLICY.lt` and runs exact 1:1 `RLGC::DefaultObs` + `DefaultAction` inference.

## Quick Start on a Rented Linux Server (Vast.ai / Ubuntu / Debian)

1. Clone the repo and switch to the branch:
   ```bash
   git clone -b gigalearn-port https://github.com/fleu0411/rl-freestyle-bot.git
   cd rl-freestyle-bot
   ```
2. Copy your dumped `collision_meshes/` folder into the repo root (`rl-freestyle-bot/collision_meshes/soccar/mesh_*.cmf`).
3. Run the one-command automatic setup & Release build (auto-detects CUDA GPU vs CPU):
   ```bash
   bash cpp/scripts/setup_linux.sh
   ```
4. Run the C++ unit tests:
   ```bash
   ./cpp/build/test_freestyle_rewards
   ```
5. Start training (example for a 192-core EPYC + GPU server):
   ```bash
   ./cpp/build/FreestyleTrainer \
     --config config.yaml \
     --meshes collision_meshes \
     --checkpoints checkpoints_cpp \
     --data data \
     --device cuda \
     --num-games 1024 \
     --threads 192 \
     --ts-per-itr 200000 \
     --batch-size 100000 \
     --minibatch-size 50000 \
     --save-every 5000000
   ```
   To tune reward weights or curriculum stages, edit `config.yaml`, stop with `Ctrl+C` (or `SIGTERM`), and re-run the same command — it automatically resumes from the latest checkpoint in `checkpoints_cpp/` and reloads `config.yaml`.
