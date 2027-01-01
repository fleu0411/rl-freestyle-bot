#!/usr/bin/env bash
set -euo pipefail
# Periodic head-to-head Nexto fine-tune evaluator & auto-revert guard + milestone archiver.
# Evaluates every ~100M steps vs read-only original Nexto baseline, maintains checkpoints_nexto/best/,
# archives every 200M milestone to checkpoints_milestones/, and reverts + halves policy_lr if regression occurs.

ROOT="${1:-/root/rl-freestyle-bot}"
cd "$ROOT"

CKPT_DIR="$ROOT/checkpoints_nexto"
BEST_DIR="$CKPT_DIR/best"
MILESTONE_DIR="$ROOT/checkpoints_milestones_nexto"
BASE_PT="$ROOT/models/nexto/nexto-model.pt"
EVAL_BIN="$ROOT/cpp/build/eval_nexto_vs_baseline"
CFG="$ROOT/config_nexto.yaml"
LOG="$ROOT/eval_guard.log"
HIST="$ROOT/data_nexto/eval_history.jsonl"

mkdir -p "$CKPT_DIR" "$BEST_DIR" "$MILESTONE_DIR" "$ROOT/data_nexto"

# Ensure baseline weights are read-only and best/ is initialized from original Nexto
chmod 444 "$BASE_PT" 2>/dev/null || true
if [ ! -f "$BEST_DIR/POLICY.lt" ]; then
    echo "[$(date '+%F %T')] Initializing $BEST_DIR from read-only Nexto baseline..." | tee -a "$LOG"
    "$EVAL_BIN" --export-baseline "$BASE_PT" "$BEST_DIR" | tee -a "$LOG"
    echo "0" > "$BEST_DIR/SOURCE_STEPS.txt"
    echo "0.5000" > "$BEST_DIR/GOAL_SHARE.txt"
fi

LAST_EVAL_BUCKET=0
LAST_MS_BUCKET=0

while true; do
    LATEST=$(ls -1 "$CKPT_DIR" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -n 1 || true)
    if [ -z "$LATEST" ] || [ ! -f "$CKPT_DIR/$LATEST/POLICY.lt" ]; then
        sleep 30
        continue
    fi

    # Archive every 200M milestone for PC sync
    MS_BUCKET=$((LATEST / 200000000))
    if [ "$MS_BUCKET" -gt "$LAST_MS_BUCKET" ]; then
        TARGET="$MILESTONE_DIR/$LATEST"
        if [ ! -d "$TARGET" ]; then
            cp -a "$CKPT_DIR/$LATEST" "$TARGET"
            echo "[$(date '+%F %T')] Archived 200M milestone: $LATEST -> $TARGET" | tee -a "$LOG"
        fi
        LAST_MS_BUCKET=$MS_BUCKET
    fi

    # Evaluate every 100M steps (starting after critic warmup > 100M)
    EVAL_BUCKET=$((LATEST / 100000000))
    if [ "$EVAL_BUCKET" -gt "$LAST_EVAL_BUCKET" ] && [ "$LATEST" -ge 100000000 ]; then
        echo "[$(date '+%F %T')] Evaluating checkpoint $LATEST vs original Nexto baseline (16x60s)..." | tee -a "$LOG"
        OUT=$("$EVAL_BIN" --cand "$CKPT_DIR/$LATEST" --base "$BASE_PT" --meshes "$ROOT/collision_meshes" --matches 16 --seconds 60 2>&1 || true)
        JSON=$(echo "$OUT" | grep '^EVAL_JSON:' | sed 's/^EVAL_JSON: //' || true)
        if [ -n "$JSON" ]; then
            echo "{"ts": $LATEST, "time": "$(date -Is)", "metrics": $JSON}" >> "$HIST"
            echo "[$(date '+%F %T')] Eval @ $LATEST: $JSON" | tee -a "$LOG"

            # Parse metrics with python3
            ACTION=$(python3 -c "
import json, sys
m = json.loads(sys.argv[1])
best_gs = float(open('$BEST_DIR/GOAL_SHARE.txt').read().strip()) if __import__('os').path.exists('$BEST_DIR/GOAL_SHARE.txt') else 0.50
gs = m['goal_share']
cg, bg = m['cand_goals'], m['base_goals']
ct, bt = m['cand_touches_per_min'], m['base_touches_per_min']
# Clear regression check (only after policy has unfrozen past 100M)
if $LATEST > 110000000 and ((gs < 0.36 and bg >= cg + 5) or (bt > 5 and ct < 0.55 * bt)):
    print('REVERT')
elif gs >= max(0.47, best_gs - 0.01) and (bt <= 5 or ct >= 0.70 * bt):
    print('UPDATE_BEST')
else:
    print('KEEP')
" "$JSON")

            if [ "$ACTION" = "UPDATE_BEST" ]; then
                cp -a "$CKPT_DIR/$LATEST/POLICY.lt" "$BEST_DIR/POLICY.lt"
                cp -a "$CKPT_DIR/$LATEST/NEXTO_META.json" "$BEST_DIR/NEXTO_META.json" 2>/dev/null || true
                echo "$LATEST" > "$BEST_DIR/SOURCE_STEPS.txt"
                python3 -c "import json,sys; print(f"{json.loads(sys.argv[1])['goal_share']:.4f}")" "$JSON" > "$BEST_DIR/GOAL_SHARE.txt"
                echo "[$(date '+%F %T')] Updated best/ checkpoint from $LATEST" | tee -a "$LOG"
            elif [ "$ACTION" = "REVERT" ]; then
                echo "[$(date '+%F %T')] REGRESSION DETECTED at $LATEST! Reverting policy to best/ and halving policy_lr..." | tee -a "$LOG"
                pkill -TERM FreestyleTraine 2>/dev/null || true
                sleep 3
                tmux kill-session -t rltrain 2>/dev/null || true
                sleep 2
                # Replace latest checkpoint's policy with best/ policy (keeps trained critic!)
                NEW_LATEST=$(ls -1 "$CKPT_DIR" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -n 1 || echo "$LATEST")
                cp -f "$BEST_DIR/POLICY.lt" "$CKPT_DIR/$NEW_LATEST/POLICY.lt"
                rm -f "$CKPT_DIR/$NEW_LATEST/POLICY_OPTIM.lt"
                # Halve policy_lr in config_nexto.yaml (floor 3e-6)
                python3 -c "
import re
p = '$CFG'
txt = open(p).read()
def halve(m):
    lr = max(3e-6, float(m.group(2)) * 0.5)
    return f'{m.group(1)}{lr:.8f}'
txt = re.sub(r'(policy_lr:\s*)([0-9.eE+-]+)', halve, txt, count=1)
open(p, 'w').write(txt)
"
                echo "[$(date '+%F %T')] Restarting rltrain with reverted policy and lowered policy_lr..." | tee -a "$LOG"
                tmux new-session -d -s rltrain "$ROOT/run_trainer.sh"
            fi
        fi
        LAST_EVAL_BUCKET=$EVAL_BUCKET
    fi
    sleep 45
done
