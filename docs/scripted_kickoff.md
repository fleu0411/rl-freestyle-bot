# Scripted speed flip kickoff (Fleu Bot)

A hard-coded speed flip kickoff. The script drives the car from the kickoff
until the ball is touched, then the learned policy takes over.

## Files

- `rlbot_bot/scripted_kickoff.py`: Python kickoff module (standard library only).
- `rlbot_bot/kickoff.ini`: `scripted_kickoff = true|false` toggle.
- `rlbot_bot/bot.py`: minimal hook that asks the script for controls every physics
  tick before the policy runs. `watch_bot.py` subclasses `FreestyleRLBot`, so it
  inherits the hook.
- `scripts/kickoff_sim.py`: RocketSim timing harness (scripted vs plain kickoff).
- `cpp/src/ScriptedKickoff.h`: C++ twin for the trainer. Header-only, not wired in.
- `cpp/tests/test_scripted_kickoff.cpp`: standalone RocketSim check of the C++ twin.

## Toggle (RLBot)

- Edit `rlbot_bot/kickoff.ini` and set `scripted_kickoff = false` to disable.
- Or set the environment variable `FLEU_SCRIPTED_KICKOFF=0` (it overrides the file).
- The bot prints `Scripted speed flip kickoff: ON` or `OFF` when it starts.
- If the script throws, the bot logs it once and falls back to the policy.

## Behaviour

1. Armed during the kickoff countdown (ball at center, still). Time starts on the
   first tick the game is in the kickoff phase, so the countdown is not counted.
2. Spawn is classified in the blue frame: diagonal left/right, off-center
   left/right, straight back. Orange is mirrored by rotating the field 180 degrees.
3. Boost the whole way. A short steer sets the angle, then steer toward the ball.
4. First jump at about 0.35 s, short release, diagonal dodge (pitch forward + yaw),
   then pitch back immediately to cancel the flip, and air roll in the dodge
   direction so the car rolls all the way around and lands on its wheels.
5. After landing, boost and steer into the ball. On the diagonal spawns the target
   is offset 40 uu sideways so the ball leaves toward the opponent's side.
6. Control goes back to the policy when the ball is touched or moves (including an
   opponent fake that moves the ball), after 2.5 s, or if the phase ends.

## RocketSim results (no opponent, time from first movement to first touch)

| Spawn | Scripted speed flip | Plain boost + front flip | Car upright on landing |
|---|---|---|---|
| Diagonal left | 1.917 s | 2.025 s | yes (up.z 0.99) |
| Diagonal right | 1.917 s | 2.025 s | yes (up.z 0.99) |
| Off-center left | 2.167 s | 2.342 s | yes (up.z 0.99) |
| Off-center right | 2.167 s | 2.342 s | yes (up.z 0.99) |
| Straight back | 2.483 s | 2.942 s | yes (up.z 0.99) |

Orange-side results are identical. The C++ twin gives the same times (straight
back 2.475 s, one tick apart because touch is detected from ball velocity).
The plain baseline steers at the ball and front flips at the best flip time found
by sweeping (0.9 s diagonal, 1.1 s off-center, 0.5 s back).

Reproduce:

```
python scripts/kickoff_sim.py /path/to/collision_meshes
```

Collision meshes are read locally and must never be committed.

## Trainer integration (not enabled)

The trainer does not use this yet. To enable it, the other worker needs to:

1. Include `cpp/src/ScriptedKickoff.h`. Keep one `ScriptedKickoff::SpeedflipKickoff`
   per car (for example keyed by arena index and car index).
2. Problem: GigaLearn applies one action per `tickSkip` (8 ticks), with
   `actionDelay` ticks of the previous action first (`EnvSet::StepSecondHalf`).
   The speed flip needs tick-level timing (the dodge is held 1 tick, the cancel
   starts on the next tick), so overriding the chosen action index once per step
   is not accurate enough.
3. So the override has to happen per physics tick. Options:
   - Patch GigaLearn/RLGymCPP `EnvSet` so that, inside the step, the arena is
     advanced one tick at a time, and before each tick each car's `controls` are
     replaced by the script output when `SpeedflipKickoff::Step` returns true.
     Keep the policy action for the trajectory only when the script did not
     control that tick, or mask those ticks out of the policy loss.
   - Or, simpler and approximate: only use the script when `tickSkip == 1`.
4. Build the observation each tick from the car and ball:
   `ballPos/ballVel`, `carPos/carVel`, `rotMat.forward/up/right`, `isOnGround`,
   `team` (0 blue, 1 orange). Set `phase` to 1 during kickoff. If the trainer has
   no countdown, leave phase at 1; the script starts when the ball is at center,
   still, and the car is at a kickoff spawn and nearly still.
5. Reset each car's `SpeedflipKickoff` whenever the arena resets to a kickoff.
6. External opponents (frozen Nexto) should not be overridden unless intended;
   only override the learning car.
7. Reward: once the script owns the approach, change the kickoff reward so it
   pays for the outcome after the kickoff (possession, or ball moving toward the
   opponent half) instead of the approach speed or flip itself. Otherwise the
   policy gets credit or blame for a kickoff it did not drive.
8. Keep a config flag (for example `scripted_kickoff = true`) so it can be turned
   off without code changes.

Standalone C++ check:

```
g++ -std=c++20 -O2 -I cpp/src -I <RocketSim>/src -I <RocketSim>/libsrc/bullet3-3.24 \
    cpp/tests/test_scripted_kickoff.cpp <build>/libRocketSim.a -o test_scripted_kickoff
./test_scripted_kickoff <collision_meshes dir>
```
