#!/usr/bin/env bash
set -u
cd /root/rl-freestyle-bot
STEP=50000000
NEXTO_STEP=100000000
NEXTO_GAMES=20
NEXTO_SECONDS=60
NEXTO_MODEL="models/nexto/nexto-model.pt"
NEXTO_LOG="/root/rl-freestyle-bot/nexto_evals.log"
mkdir -p checkpoints_best data

# Resume boundaries from existing logs so restarts never duplicate evals
LAST_EVAL=0
if [ -f data/eval_history.json ]; then
  LAST_EVAL=$(python3 -c 'import json; h=json.load(open("data/eval_history.json")); print((int(h[-1]["timesteps"])//50000000)*50000000 if h else 0)' 2>/dev/null || echo 0)
fi
LAST_NEXTO_EVAL=0
if [ -f "$NEXTO_LOG" ]; then
  LAST_NEXTO_EVAL=$(awk '{for(i=1;i<=NF;i++) if($i~/^ckpt=/){sub(/^ckpt=/,"",$i); v=$i}} END{print int(v/100000000)*100000000}' "$NEXTO_LOG" 2>/dev/null || echo 0)
fi

while true; do
  LATEST=$(ls -1 checkpoints_cpp 2>/dev/null | grep -E "^[0-9]+$" | sort -n | tail -n 1)
  if [ -n "$LATEST" ] && [ -s "checkpoints_cpp/$LATEST/POLICY.lt" ]; then
    # 1) Every 50M: eval vs chaser + old scratch baseline, promote keep-best
    BOUNDARY=$(( (LATEST / STEP) * STEP ))
    if [ "$BOUNDARY" -gt "$LAST_EVAL" ] && [ "$BOUNDARY" -ge "$STEP" ]; then
      LAST_EVAL=$BOUNDARY
      OLD_BASE=$(ls -1 checkpoints_cpp_old_scratch 2>/dev/null | grep -E "^[0-9]+$" | sort -n | tail -n 1)
      R_CHASER=$(./cpp/build/eval_league collision_meshes "checkpoints_cpp/$LATEST" chaser 12 45 2>/dev/null | tail -n 1)
      R_OLD="{}"
      if [ -n "$OLD_BASE" ] && [ -s "checkpoints_cpp_old_scratch/$OLD_BASE/POLICY.lt" ]; then
        R_OLD=$(./cpp/build/eval_league collision_meshes "checkpoints_cpp/$LATEST" "checkpoints_cpp_old_scratch/$OLD_BASE" 12 45 2>/dev/null | tail -n 1)
      fi
      python3 - "$LATEST" "$R_CHASER" "$R_OLD" << 'PY'
import json, sys, time
from pathlib import Path
ts = int(sys.argv[1])
r1 = json.loads(sys.argv[2]) if sys.argv[2].startswith("{") else {}
r2 = json.loads(sys.argv[3]) if sys.argv[3].startswith("{") else {}
score = float(r1.get("goal_diff_per_ep", 0.0)) + float(r2.get("goal_diff_per_ep", 0.0)) + 0.05 * float(r1.get("post_kickoff_touches_per_min", 0.0))
entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "timesteps": ts, "score": round(score, 3), "vs_chaser": r1, "vs_old_scratch": r2}
p = Path("data/eval_history.json")
hist = json.loads(p.read_text()) if p.exists() else []
hist.append(entry)
p.write_text(json.dumps(hist, indent=2))
best_p = Path("checkpoints_best/best.json")
prev_best = json.loads(best_p.read_text()).get("score", -999999.0) if best_p.exists() else -999999.0
if score > prev_best:
    best_p.write_text(json.dumps(entry, indent=2))
    print(f"NEW_BEST {ts} score={score:.3f}")
else:
    print(f"EVAL {ts} score={score:.3f} (best={prev_best:.3f})")
PY
      if [ -f "checkpoints_best/best.json" ] && grep -q ""timesteps": $LATEST" checkpoints_best/best.json; then
        rm -rf checkpoints_best/latest_best_tmp
        cp -a "checkpoints_cpp/$LATEST" checkpoints_best/latest_best_tmp && rm -rf checkpoints_best/latest_best && mv checkpoints_best/latest_best_tmp checkpoints_best/latest_best
      fi
    fi

    # 2) Every 100M: 1v1 sim eval vs frozen Nexto -> append to nexto_evals.log
    N_BOUNDARY=$(( (LATEST / NEXTO_STEP) * NEXTO_STEP ))
    if [ "$N_BOUNDARY" -gt "$LAST_NEXTO_EVAL" ] && [ "$N_BOUNDARY" -ge "$NEXTO_STEP" ]; then
      if [ ! -s "$NEXTO_MODEL" ] && [ -x scripts/download_nexto.sh ]; then
        ./scripts/download_nexto.sh "$NEXTO_MODEL" || true
      fi
      if [ -s "$NEXTO_MODEL" ]; then
        LAST_NEXTO_EVAL=$N_BOUNDARY
        R_NEXTO=$(./cpp/build/eval_league collision_meshes "checkpoints_cpp/$LATEST" "nexto:$NEXTO_MODEL" "$NEXTO_GAMES" "$NEXTO_SECONDS" 2>/dev/null | tail -n 1)
        python3 - "$LATEST" "$R_NEXTO" "$NEXTO_LOG" << 'PY'
import json, sys, time
from pathlib import Path
ckpt = int(sys.argv[1])
raw = sys.argv[2]
log_p = Path(sys.argv[3])
if not raw.startswith("{"):
    sys.exit(0)
r = json.loads(raw)
steps = ckpt
try:
    st = json.load(open("data/training_stats.json"))
    steps = max(ckpt, int(st.get("cumulative_timesteps", ckpt)))
except Exception:
    pass
ts_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
line = (
    f"{ts_iso} steps={steps} ckpt={ckpt} games={r.get('games', 0)} "
    f"goals_us={r.get('goals_for', 0)} goals_nexto={r.get('goals_against', 0)} "
    f"wins={r.get('wins', 0)} losses={r.get('losses', 0)} draws={r.get('draws', 0)}"
)
with open(log_p, "a") as f:
    f.write(line + "\n")
print("NEXTO_EVAL:", line)
PY
      fi
    fi
  fi
  sleep 30
done
