#!/usr/bin/env bash
# Copies the first fine-tune checkpoint at/after each 200M boundary into checkpoints_milestones_nexto_ft/.
set -u
cd /root/rl-freestyle-bot-nexto
SRC=checkpoints_nexto_ft
DST=checkpoints_milestones_nexto_ft
STEP=200000000
while true; do
  mkdir -p $DST
  mapfile -t dirs < <(ls -1 $SRC 2>/dev/null | grep -E "^[0-9]+$" | sort -n)
  mapfile -t kept < <(ls -1 $DST 2>/dev/null | grep -E "^[0-9]+$" | sort -n)
  if [ ${#dirs[@]} -gt 0 ]; then
    max=${dirs[-1]}
    b=$STEP
    while [ "$b" -le "$max" ]; do
      done_b=0
      for k in "${kept[@]}"; do
        if [ "$k" -ge "$b" ] && [ "$k" -lt "$((b+STEP))" ] && [ -f "$DST/$k/.complete" ]; then done_b=1; break; fi
      done
      if [ "$done_b" -eq 0 ]; then
        pick=""
        for d in "${dirs[@]}"; do if [ "$d" -ge "$b" ]; then pick=$d; break; fi; done
        if [ -n "$pick" ] && [ -s "$SRC/$pick/POLICY.lt" ]; then
          rm -rf "$DST/.tmp_$pick"
          cp -a "$SRC/$pick" "$DST/.tmp_$pick" && touch "$DST/.tmp_$pick/.complete" && mv "$DST/.tmp_$pick" "$DST/$pick" && echo "$(date -u +%FT%TZ) archived $pick (boundary $b)"
        fi
      fi
      b=$((b+STEP))
    done
  fi
  sleep 60
done
