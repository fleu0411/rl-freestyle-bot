#!/usr/bin/env bash
# Copies the first checkpoint at/after each 200M boundary into checkpoints_fleubot_nexto_milestones/.
set -u
exec python3 -u - <<'PY'
import os, shutil, time
from pathlib import Path

SRC = Path("/root/rl-freestyle-bot/checkpoints_fleubot_nexto")
DST = Path("/root/rl-freestyle-bot/checkpoints_fleubot_nexto_milestones")
LOG = Path("/root/rl-freestyle-bot/milestones_fleubot_nexto.log")
STEP = 200_000_000
DST.mkdir(parents=True, exist_ok=True)

while True:
    try:
        dirs = sorted([int(p.name) for p in SRC.iterdir() if p.is_dir() and p.name.isdigit()]) if SRC.exists() else []
        kept = sorted([int(p.name) for p in DST.iterdir() if p.is_dir() and p.name.isdigit()]) if DST.exists() else []
        if dirs:
            mx = dirs[-1]
            b = STEP
            while b <= mx:
                if not any(b <= k < b + STEP for k in kept):
                    for d in dirs:
                        src_d = SRC / str(d)
                        if d >= b and (src_d / "POLICY.lt").is_file() and (src_d / "POLICY.lt").stat().st_size > 0:
                            tmp = DST / f"{d}.tmp"
                            if tmp.exists():
                                shutil.rmtree(tmp)
                            shutil.copytree(src_d, tmp)
                            tmp.rename(DST / str(d))
                            msg = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} archived milestone {d} (boundary {b})\n"
                            with open(LOG, "a") as f:
                                f.write(msg)
                            print(msg, end="", flush=True)
                            kept.append(d)
                            break
                b += STEP
    except Exception as e:
        print(f"archiver error: {e}", flush=True)
    time.sleep(30)
PY
