#!/usr/bin/env bash
# Evaluates latest Fleu Bot checkpoint vs frozen original Nexto (200 x 180s [3-minute] matches).
# Runs once on the first checkpoint at/after the 350M reset (baseline check) and then at every 50M boundary.
set -u
cd /root/rl-freestyle-bot-nexto
export LD_LIBRARY_PATH="/opt/conda/lib/python3.11/site-packages/torch/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}"
CKPT=/root/rl-freestyle-bot/checkpoints_fleubot_nexto
BASE=/root/rl-freestyle-bot-nexto/models/nexto/nexto-model.pt
LOG=/root/rl-freestyle-bot/fleubot_nexto_evals.log
JSONL=/root/rl-freestyle-bot/data_fleubot_nexto/nexto_evals.jsonl
STEP=50000000
MATCHES=200
MATCH_SECS=180
RESET_MIN_STEPS=350400512
mkdir -p /root/rl-freestyle-bot/data_fleubot_nexto

LAST_BOUNDARY=-1
if [ -s "$JSONL" ]; then
  LAST_BOUNDARY=$(python3 -c '
import json
lines = [l for l in open("/root/rl-freestyle-bot/data_fleubot_nexto/nexto_evals.jsonl") if l.strip()]
if not lines:
    print(-1)
else:
    r = json.loads(lines[-1])
    s = int(r.get("steps", 0))
    secs = int(r.get("seconds_per_game", 0))
    if s >= 350400512 and secs == 180:
        print((s // 50000000) * 50000000)
    else:
        print(-1)
' 2>/dev/null || echo -1)
fi

while true; do
  LATEST=$(ls -1 "$CKPT" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -n 1)
  if [ -n "$LATEST" ] && [ -s "$CKPT/$LATEST/POLICY.lt" ]; then
    BOUNDARY=$(( (LATEST / STEP) * STEP ))
    SHOULD_RUN=0
    if [ "$LAST_BOUNDARY" -lt 0 ]; then
      SHOULD_RUN=1
    elif [ "$BOUNDARY" -gt "$LAST_BOUNDARY" ] && [ "$BOUNDARY" -ge "$STEP" ]; then
      SHOULD_RUN=1
    fi
    if [ "$SHOULD_RUN" -eq 1 ]; then
      SNAP=$(mktemp -d /tmp/fleubot_nexto_eval.XXXXXX)
      cp -a "$CKPT/$LATEST/." "$SNAP/"
      OUT=$(nice -n 10 ./cpp/build/eval_nexto_vs_baseline --cand "$SNAP" --base "$BASE" --meshes collision_meshes --matches "$MATCHES" --seconds "$MATCH_SECS" 2>/dev/null | grep EVAL_JSON | sed 's/^EVAL_JSON: //')
      rm -rf "$SNAP"
      if [ -n "$OUT" ]; then
        LAST_BOUNDARY=$BOUNDARY
        python3 - "$LATEST" "$OUT" "$LOG" "$JSONL" "$MATCHES" "$MATCH_SECS" <<'PY'
import json, math, sys, time
ckpt, out, log_p, jsonl_p, matches, secs = int(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
t = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
wins = int(out["cand_wins"])
losses = int(out["base_wins"])
draws = int(out["ties"])
n = wins + losses + draws
win_rate = (wins / n) if n > 0 else 0.0
decisive = wins + losses
decisive_wr = (wins / decisive) if decisive > 0 else 0.5
z = 1.96
def wilson(k, tot):
    if tot <= 0: return (0.0, 1.0)
    p = k / tot
    denom = 1.0 + z*z/tot
    center = (p + z*z/(2*tot)) / denom
    half = (z * math.sqrt((p*(1-p) + z*z/(4*tot))/tot)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
ci_lo, ci_hi = wilson(wins, n)
gd = int(out["cand_goals"]) - int(out["base_goals"])
line = (
    f"{t} steps={ckpt} ckpt={ckpt} games={n} goals_us={out['cand_goals']} goals_nexto={out['base_goals']} "
    f"goal_diff={gd:+d} wins={wins} losses={losses} draws={draws} "
    f"win_rate={win_rate:.3f} ci95=[{ci_lo:.3f},{ci_hi:.3f}] goal_share={out['goal_share']:.3f} "
    f"touches_us_pm={out['cand_touches_per_min']:.2f} touches_nexto_pm={out['base_touches_per_min']:.2f}"
)
with open(log_p, "a") as f:
    f.write(line + "
")
rec = {
    "time": t,
    "steps": ckpt,
    "ckpt": str(ckpt),
    "games": n,
    "seconds_per_game": secs,
    "goals_us": int(out["cand_goals"]),
    "goals_nexto": int(out["base_goals"]),
    "goal_diff": gd,
    "wins": wins,
    "losses": losses,
    "draws": draws,
    "win_rate": round(win_rate, 4),
    "decisive_win_rate": round(decisive_wr, 4),
    "ci95_low": round(ci_lo, 4),
    "ci95_high": round(ci_hi, 4),
    "goal_share": round(float(out["goal_share"]), 4),
    "touches_us_per_min": round(float(out["cand_touches_per_min"]), 2),
    "touches_nexto_per_min": round(float(out["base_touches_per_min"]), 2),
    "flips_us_per_min": round(float(out["cand_flips_per_min"]), 2),
}
with open(jsonl_p, "a") as f:
    f.write(json.dumps(rec) + "
")
print(line, flush=True)
PY
      else
        echo "$(date -u +%FT%TZ) eval failed for $LATEST" | tee -a "$LOG"
      fi
    fi
  fi
  sleep 20
done
