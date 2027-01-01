# Scripted Wall Setup (Wall Freestyle Bot)

A hard-coded wall-roll setup that drives behind a ground ball, rolls it up the
nearest side wall so it pops off into a reachable mid-air spot, jumps off the
wall after it, and hands control to the learned RL freestyle policy.

## Files

- `cpp/src/ScriptedWallSetup.h`: Header-only C++ controller for RocketSim / trainer.
- `cpp/tests/test_scripted_wall_setup.cpp`: RocketSim validation harness (40 randomized ground setups).
- `rlbot_bot/scripted_wall_setup.py`: Python twin (standard library only).
- `rlbot_bot/wall_setup.ini`: `scripted_wall_setup = true|false` toggle.
- `rlbot_bot/freestyle_bot.py` / `rlbot_bot/freestyle_bot.toml`: RLBot v5 agent loading newest `checkpoints_freestyle/` checkpoint and hooking the wall setup.
- `Watch Freestyle Bot.bat` / `watch_freestyle.py` / `watch_freestyle_match.toml`: Solo DFH Stadium launcher (Steam, RLBot v5 at `%LOCALAPPDATA%\RLBot5`, Unlimited boost & match time).

## Toggle

- Edit `rlbot_bot/wall_setup.ini` and set `scripted_wall_setup = false` to disable.
- Or set environment variable `FLEU_SCRIPTED_WALL_SETUP=0` (overrides the file).
