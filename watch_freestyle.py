"""Launch a solo RLBot v5 showcase match on DFH Stadium with the newest
freestyle checkpoint from checkpoints_freestyle/."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpoint_utils import find_latest_checkpoint
from play_match import run_match


def main() -> int:
    ckpt_dir = PROJECT_ROOT / "checkpoints_freestyle"
    latest = find_latest_checkpoint(ckpt_dir)
    if latest is not None:
        os.environ["FLEU_FREESTYLE_CHECKPOINT"] = str(latest.path)
        print(f"[WatchFreestyle] Using newest freestyle checkpoint: {latest.path.name} ({latest.timesteps:,} steps)")
    else:
        print(f"[WatchFreestyle] Warning: no checkpoints found in {ckpt_dir} yet.")
    match_toml = PROJECT_ROOT / "watch_freestyle_match.toml"
    return run_match(match_toml)


if __name__ == "__main__":
    raise SystemExit(main())
