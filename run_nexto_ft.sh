#!/usr/bin/env bash
# Nexto fine-tune (Fleu Bot) with coconut-style zero-sum rewards.
# Phase A: policy frozen (policyLR=0) for critic_warmup_steps, then phase B unfreezes at policy_lr.
set -euo pipefail
cd /root/rl-freestyle-bot-nexto
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
# Frozen original Nexto as opponent in ~28% of games (GigaLearn patch reads these).
export FROZEN_OPPONENT_DIR=/root/rl-freestyle-bot-nexto/frozen_nexto_original
export FROZEN_OPPONENT_CHANCE=0.28
exec stdbuf -oL ./cpp/build/FreestyleTrainer --config config.yaml --meshes collision_meshes \
  --checkpoints checkpoints_nexto_ft --data data_nexto_ft --device cuda --num-games 1024 --threads 64 \
  --ts-per-itr 200000 --batch-size 200000 --minibatch-size 50000 --save-every 10000000 --ts-limit 0 \
  --nexto --nexto-weights models/nexto/nexto-model.pt 2>&1 | tee -a train_nexto_ft.log
