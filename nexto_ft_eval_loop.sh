#!/usr/bin/env bash
# Every ~5 minutes wall time: 10 x 60s RocketSim matches, latest fine-tune checkpoint vs frozen original Nexto.
# Appends to /root/rl-freestyle-bot/nexto_ft_evals.log and data_nexto_ft/nexto_ft_evals.jsonl
set -u
cd /root/rl-freestyle-bot-nexto
CKPT=checkpoints_nexto_ft
BASE=models/nexto/nexto-model.pt
LOG=/root/rl-freestyle-bot/nexto_ft_evals.log
JSONL=data_nexto_ft/nexto_ft_evals.jsonl
INTERVAL=${INTERVAL:-300}
mkdir -p data_nexto_ft
while true; do
  START=$(date +%s)
  LATEST=$(ls -1 $CKPT 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -n 1)
  if [ -n "$LATEST" ] && [ -s "$CKPT/$LATEST/POLICY.lt" ]; then
    # Evaluate a snapshot copy so a concurrent prune cannot remove files mid-eval.
    SNAP=$(mktemp -d /tmp/nexto_ft_eval.XXXXXX)
    cp -a "$CKPT/$LATEST/." "$SNAP/"
    OUT=$(nice -n 10 ./cpp/build/eval_nexto_vs_baseline --cand "$SNAP" --base "$BASE" --meshes collision_meshes --matches 10 --seconds 60 2>/dev/null | grep EVAL_JSON | sed 's/^EVAL_JSON: //')
    rm -rf "$SNAP"
    if [ -n "$OUT" ]; then
      python3 - "$LATEST" "$OUT" "$LOG" "$JSONL" <<'PY'
import json, sys, time
ckpt, out, log, jsonl = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], sys.argv[4]
t = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
steps = int(ckpt)
line = (f"{t} steps={steps} ckpt={ckpt} games=10 goals_us={out['cand_goals']} goals_nexto={out['base_goals']} "
        f"wins={out['cand_wins']} losses={out['base_wins']} draws={out['ties']} goal_share={out['goal_share']:.3f} "
        f"touches_us_pm={out['cand_touches_per_min']:.2f} touches_nexto_pm={out['base_touches_per_min']:.2f} "
        f"flips_us_pm={out['cand_flips_per_min']:.2f}")
open(log, "a").write(line + "\n")
rec = {"time": t, "steps": steps, "ckpt": ckpt, "games": 10, "goals_us": out["cand_goals"], "goals_nexto": out["base_goals"],
       "wins": out["cand_wins"], "losses": out["base_wins"], "draws": out["ties"], "goal_share": out["goal_share"],
       "touches_us_per_min": out["cand_touches_per_min"], "touches_nexto_per_min": out["base_touches_per_min"],
       "flips_us_per_min": out["cand_flips_per_min"]}
open(jsonl, "a").write(json.dumps(rec) + "\n")
print(line, flush=True)
PY
    else
      echo "$(date -u +%FT%TZ) eval failed for $LATEST"
    fi
  else
    echo "$(date -u +%FT%TZ) no checkpoint yet"
  fi
  NOW=$(date +%s)
  SLEEP=$(( INTERVAL - (NOW - START) ))
  [ $SLEEP -lt 5 ] && SLEEP=5
  sleep $SLEEP
done
