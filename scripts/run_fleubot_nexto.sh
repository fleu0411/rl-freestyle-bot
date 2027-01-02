#!/usr/bin/env bash
# Fleu Bot: 1v1 competitive bot fine-tuned from Nexto brain.
# Phase 1 (0 -> 100M): critic warmup with Nexto policy frozen (policyLR=0).
# Phase 2 (100M+ / reset at 350M): gentle PPO fine-tuning (policyLR=5e-6, clip=0.10, targetKL=0.01, 50% frozen Nexto, 15% past versions, 35% latest).
set -euo pipefail
cd /root/rl-freestyle-bot-nexto
export LD_LIBRARY_PATH="/opt/conda/lib/python3.11/site-packages/torch/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export GGL_DEFER_PPO_METRICS=1
export GGL_KEEP_CUDA_CACHE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GGL_ALLOW_TF32=1
export GGL_NEXTO_TRAIN_BF16=1
export FROZEN_OPPONENT_DIR=/root/rl-freestyle-bot-nexto/frozen_nexto_original
export FROZEN_OPPONENT_CHANCE=0.50

exec stdbuf -oL ./cpp/build/FreestyleTrainer   --config /root/rl-freestyle-bot-nexto/config_fleubot_nexto.yaml   --meshes collision_meshes   --checkpoints /root/rl-freestyle-bot/checkpoints_fleubot_nexto   --data /root/rl-freestyle-bot/data_fleubot_nexto   --device cuda   --num-games 2048   --threads 96   --ts-per-itr 400000   --batch-size 400000   --minibatch-size 50000   --save-every 10000000   --ts-limit 0   --nexto   --nexto-weights models/nexto/nexto-model.pt   < /dev/null 2>&1 | tee -a /root/rl-freestyle-bot/train_fleubot_nexto.log
