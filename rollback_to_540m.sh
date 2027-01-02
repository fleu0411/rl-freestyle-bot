#!/usr/bin/env bash
# One command: /root/rl-freestyle-bot/rollback_to_540m.sh [--dry-run]
# Restores the pre-conditional trainer, its config and checkpoint 540037120.
# The freestyle trainer must already be stopped. This script does not start training.
set -euo pipefail
root=/root/rl-freestyle-bot
if [ -n "${RL_FREESTYLE_ROOT:-}" ]; then root=$RL_FREESTYLE_ROOT; fi
ckpt=540037120
dry=0
arg="${1:-}"
case "$arg" in
  "") ;;
  --dry-run|-n) dry=1 ;;
  --help|-h) echo "Usage: $0 [--dry-run]"; exit 0 ;;
  *) echo "Unknown argument: $arg" >&2; exit 2 ;;
esac
cd "$root"

binary=backups/WallFreestyleTrainer.before-conditional
config=backups/config_freestyle.before-conditional.yaml
source_ckpt="checkpoints_freestyle_keep/$ckpt"

fail() { echo "Rollback aborted: $*" >&2; exit 1; }
[[ -x "$binary" && -s "$binary" ]] || fail "missing $binary"
[[ -s "$config" ]] || fail "missing $config"
for f in CRITIC.lt CRITIC_OPTIM.lt POLICY.lt POLICY_OPTIM.lt RUNNING_STATS.json; do
  [[ -s "$source_ckpt/$f" ]] || fail "missing $source_ckpt/$f"
done
[[ -d data_freestyle ]] || fail "missing data_freestyle"

running=0
for comm in /proc/[0-9]*/comm; do
  name=""
  read -r name 2>/dev/null < "$comm" || true
  if [[ "$name" == "WallFreestyle"* ]]; then running=1; fi
done
if (( running )); then
  if (( dry )); then
    echo "Note: the freestyle trainer is running; an actual rollback requires it to be stopped."
  else
    fail "the freestyle trainer is still running. Stop it after a save first."
  fi
fi

saved="backups/pre-rollback-540m-$(date -u +%Y%m%dT%H%M%SZ)-$$"
if (( dry )); then
  echo "Dry run: all rollback sources are present. No files will be changed."
  echo "Would copy current binary, config and curriculum state to $root/$saved"
  echo "Would move current checkpoints_freestyle to $root/$saved/checkpoints_freestyle"
  echo "Would restore $binary -> cpp/build-freestyle/WallFreestyleTrainer"
  echo "Would restore $config -> config_freestyle.yaml"
  echo "Would restore $source_ckpt -> checkpoints_freestyle/$ckpt"
  echo "Would set data_freestyle/curriculum_state.txt to stage A at $ckpt (version 70)"
  echo "Training would remain stopped."
  exit 0
fi

mkdir -p "$saved/staging"
cp -p "$binary" "$saved/staging/WallFreestyleTrainer"
cp -p "$config" "$saved/staging/config_freestyle.yaml"
mkdir -p "$saved/staging/checkpoints_freestyle"
cp -a "$source_ckpt" "$saved/staging/checkpoints_freestyle/$ckpt"

cp -p cpp/build-freestyle/WallFreestyleTrainer "$saved/WallFreestyleTrainer"
cp -p config_freestyle.yaml "$saved/config_freestyle.yaml"
if [[ -e data_freestyle/curriculum_state.txt ]]; then
  cp -p data_freestyle/curriculum_state.txt "$saved/curriculum_state.txt"
fi

if [[ -e checkpoints_freestyle ]]; then
  mv checkpoints_freestyle "$saved/checkpoints_freestyle"
fi
mv "$saved/staging/checkpoints_freestyle" checkpoints_freestyle
mv -f "$saved/staging/WallFreestyleTrainer" cpp/build-freestyle/WallFreestyleTrainer
mv -f "$saved/staging/config_freestyle.yaml" config_freestyle.yaml
printf '0 %s 70\n' "$ckpt" > data_freestyle/curriculum_state.txt.tmp
mv -f data_freestyle/curriculum_state.txt.tmp data_freestyle/curriculum_state.txt
rmdir "$saved/staging"

echo "Restored $ckpt in stage A. Previous files are in $root/$saved."
echo "Training is still stopped. Start it with tmux when the GPU is free: tmux new-session -d -s rltrain $root/run_trainer.sh"
