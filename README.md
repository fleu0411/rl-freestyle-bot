# RL Freestyle Bot Training Kit

**Open the app:** Download and extract the Windows release zip, then double-click **`FreestyleBot.exe`** (or **`Open App.bat`**) in the kit folder. A desktop window opens with large buttons. On your first run, click **Setup**, then **Start Training**. Next time, click **Resume** to continue your saved bot.

A one-click Windows training kit for training your own **freestyle + SSL-style Rocket League bot** with **RLGym v2**, **RocketSim**, and **rlgym-ppo**, then playing against or watching it offline in **RLBot v5**.

> **Offline Use Only:** RLBot bots are strictly for **offline / local matches**. Never use bots in online Rocket League matches.
> **No Game Files Bundled:** This repo contains zero Rocket League assets. During setup, it downloads ZealanL's official `RLArenaCollisionDumper.exe` and dumps RocketSim's `collision_meshes/` from **your own** Rocket League installation.

---

## Features

- **Freestyle Mechanics (Space-Aware):** Wall takeoffs, controlled air touches, sustained air dribbles, 4-wheel airborne **flip resets**, escalating **multi-reset** bonuses (2x, 3x, 4x+), flip-after-reset follow-ups, **musty flicks**, **maktuf-style** underside scoop resets, **arsenal-style** nose-down resets, and big freestyle-goal bonuses.
- **High-Level Movement & Recoveries:** Wave dashes, zap dashes, wall dashes, chain dashes, half-flips, fast wheels-down recoveries, and supersonic play speed.
- **Space Awareness:** Automatically scales freestyle rewards up when opponents are far away (giving you time & space) and scales safe clears, quick shots, and shadow defense up when opponents are pressuring you.
- **SSL Competitive Foundation:** Goal zero-sum rewards, velocity ball-to-goal, touch quality (height + impulse with anti-farming cooldown), boost pickup & discipline, demos/bumps, kickoff speedflip approach, shadow positioning, and idle penalty.
- **4-Stage Curriculum + Reward Annealing:** Automatically progresses from ground play/recoveries -> aerials & wall takeoffs -> freestyle & multi-resets -> SSL 1v1 with space-aware freestyle drills, while gently annealing dense shaping rewards so clean goals dominate late.
- **Live Local Dashboard:** Zero-dependency dark-mode dashboard at `http://127.0.0.1:8765` showing total steps, steps/sec (SPS), equivalent in-game hours simulated, wall time, curriculum stage, average reward, games played (completed episodes, split into drills and 1v1 kickoff games), goals per game, mechanic counters (flip resets, air touches, wall takeoffs, dashes, goals), latest checkpoint, and self-play ELO standings.
- **RLBot v5 Ready:** Includes `rlbot_bot/bot.toml` and `rlbot_bot/bot.py` that automatically load your latest trained checkpoint.
- **One-Click GUI & Non-Interactive Setup:** Double-click `FreestyleBot.exe`, `Open App.bat`, or `Start.bat` to open the dark desktop app without a console window. If the desktop window cannot open, a fallback menu is available. Run `setup.bat --yes` for a single-command unattended install.

---

## Quick Start (Windows)

### Prerequisites
1. **Windows 10/11** with an NVIDIA GPU (configured out-of-the-box for an **i7-14700K + RTX 4070 + 32 GB RAM**).
2. **Rocket League installed** (Steam or Epic Games) and **closed** during the one-time collision mesh dump.
3. **RLBotGUI (RLBot v5)** installed to watch/play against your bot in offline matches: [rlbot.org](https://rlbot.org).

### Option A — One-Click GUI
1. Download and unzip the latest release (or clone this repo).
2. Double-click **`FreestyleBot.exe`** or **`Open App.bat`**. Keep the executable inside the extracted kit folder.
3. Click **Setup** (takes ~3–5 minutes the first time).
4. Click **Start Training**, or **Resume** if you already have a checkpoint. The live dashboard opens automatically at `http://127.0.0.1:8765`.

Training runs in the background, and the app shows steps, speed, curriculum stage, and games played. Click **Stop** to save a checkpoint and stop. **Start Training** begins a new bot; if you confirm this when checkpoints already exist, the previous checkpoints are moved to a separate archive folder. Logs are available under **Open logs** (`data/logs/`).

### Option B — Single-Command Non-Interactive Setup (PowerShell / CMD)
```bat
setup.bat --yes
```
Or directly via PowerShell (with optional custom Rocket League path):
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 -Silent
# If Rocket League is in a custom folder:
powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 -Silent -RlPath "D:\Games\rocketleague"
```

### Watching Your Bot in RLBot v5

The quickest way to play is to double-click **Play vs Bot.bat**. It starts Steam if needed, downloads the official RLBot v5 server if missing, and starts the offline 1v1 defined in **match.toml** using Steam Rocket League. Training keeps running at Normal priority during the match. To play using the RLBot GUI instead:

1. Open **RLBotGUI (RLBot v5)**.
2. Click **Add Bot Folder** and select the `rlbot_bot/` folder inside this project.
3. Add **FreestyleRL** to an offline 1v1 match and click **Start Match**.
4. The bot automatically reloads your newest saved checkpoint every 60 seconds!

---

## Updating

Click **Update** in the app, or double-click **`Update.bat`**.

For a completely unattended update that resumes training:

```bat
Update.bat --yes --resume
```

or in PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\update.ps1 -Silent -Resume
```

Omit `--resume` / `-Resume` if you only want to update. The updater downloads the latest GitHub release, stops this kit's training, and installs the new files. It keeps `checkpoints/`, `collision_meshes/`, `.venv/`, `data/`, and `logs/`. Your `config.yaml` values are preserved and new settings are added. Dependencies are reinstalled only when `requirements.txt` changes. Previous code and configuration are backed up in `data/update_backups/`.

v1.0.0 does not include the updater. To upgrade v1.0.0, run this in PowerShell, replacing the first line with your kit folder:

```powershell
$Kit = "C:\Path\To\rl-freestyle-bot"
$Updater = Join-Path $env:TEMP "freestyle-update.ps1"
Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/fleu0411/rl-freestyle-bot/main/update.ps1" -OutFile $Updater
powershell -NoProfile -ExecutionPolicy Bypass -File $Updater -Silent -Resume -InstallDir $Kit
```

If you need to update manually, stop training, download the latest release zip, extract it into a **separate** folder, and run the updater from that new folder against your existing kit:

```powershell
& "$Kit\.venv\Scripts\python.exe" "C:\Path\To\New\rl-freestyle-bot\scripts\update.py" --yes --root $Kit
```

Your existing checkpoints remain compatible with v1.0.2: observations, actions, and the neural network have not changed.

When upgrading from v1.0.0, an unchanged `wall_takeoff` value of `1.60` is migrated to the new default of `0.60`. A customized value is kept. Detection thresholds are editable under `wall_takeoff_detection` in `config.yaml`.

The updater never installs an older version over a newer one. If everything is already up to date, it leaves running training untouched. It also keeps code files you have modified locally and saves the corresponding new release files in the update_conflicts folder inside data/ for review.

### Game and mechanic statistics

**Games played** counts completed training episodes across all parallel workers, starting with v1.0.1. An episode ends after a goal or a timeout. Kickoff episodes are listed as 1v1 games; episodes starting from curriculum setups are drills. Games played and mechanic counters are saved in `data/training_stats.json` and continue when you resume. The dashboard and the rewards now use the same mechanic detectors. The old v1.0.0 counters used looser estimates, so the new counters begin fresh when upgrading from v1.0.0.

---

## Editing Rewards & Hyperparameters

Every weight, curriculum threshold, space-awareness distance, and PPO setting lives in **`config.yaml`**.
You can edit it directly from the GUI (**Edit Rewards**) or in any text editor. Changes take effect the next time you start or resume training.

### Plain-English Reward Breakdown

#### General SSL Foundation
| Term | Default Weight | What behavior it pushes |
|---|---:|---|
| `goal_scored` | `12.0` | +12 for scoring, -12 for conceding (zero-sum). Keeps winning as the ultimate objective. |
| `velocity_ball_to_goal` | `0.35` | Rewards moving the ball toward the opponent's net (anneals down over time). |
| `touch_quality` | `0.45` | Rewards purposeful, high-impulse and elevated touches with a 4-step cooldown to discourage ground tapping. |
| `boost_pickup` | `0.25` | Rewards collecting boost pads using sqrt scaling (values boost more when low). |
| `boost_discipline` | `0.04` | Mild bonus for holding a boost reserve; penalizes wasting boost while already supersonic on the ground. |
| `demo_opponent` | `2.50` | +2.5 for demoing an opponent, -2.5 for getting demoed. |
| `bump_opponent` | `0.30` | Rewards disruptive physical bumps on opponents. |
| `kickoff_speedflip` | `0.40` | Rewards fast, supersonic/flipping kickoff approaches and winning first touch. |
| `shadow_positioning` | `0.06` | Rewards staying goal-side between the ball and your own net when the opponent has possession. |
| `safe_clear_under_pressure` | `0.65` | Rewards hard clears/shots away from your net when an opponent is close (boosted by Space Awareness). |
| `idle_penalty` | `-0.05` | Per-step penalty for standing still (< 120 uu/s). |

#### Movement Mechanics & Fast Recoveries
| Term | Default Weight | What behavior it pushes |
|---|---:|---|
| `wave_dash` | `1.50` | Rewards flipping into a floor landing with an instant horizontal speed burst (> 260 uu/s). |
| `zap_dash` | `1.50` | Rewards nose-down / partial-wheel landings followed immediately by a fast ground dash. |
| `wall_dash` | `1.40` | Rewards rapid speed-gaining flips while staying attached to the side/back wall. |
| `chain_dash` | `1.80` | Escalating bonus for chaining 2+ dashes within 1.25 seconds. |
| `half_flip` | `0.90` | Rewards reversing -> backflipping -> landing facing forward within ~1.2s. |
| `fast_recovery` | `0.35` | Rewards landing wheels-down aligned with velocity after air time; slight penalty for awkward flops. |
| `supersonic_speed` | `0.04` | Small bonus for maintaining fast play speed toward the ball (anneals over time). |

#### Space-Aware Freestyle Mechanics
*All freestyle rewards are multiplied by Space Awareness (`0.25x` when an opponent is within `1100 uu`, scaling smoothly up to `1.50x` when opponents are `> 2600 uu` away).*

| Term | Default Weight | What behavior it pushes |
|---|---:|---|
| `wall_takeoff` | `0.60` | The car touches the ball while on the wall, the ball leaves the wall, and the car jumps off within 0.5 seconds and stays within 400 uu of the ball for at least 0.4 seconds in the air. The whole sequence must finish within 1 second; a cooldown prevents repeated rewards. |
| `wall_takeoff_air_touch` | `1.20` | Extra one-time bonus for a follow-up air touch after a confirmed wall takeoff. |
| `empty_wall_jump` | `-0.25` | Jumping off a high wall while the ball is more than 800 uu away and not touching it afterward. Driving down the wall, landing, and recoveries are not penalized. Set to `0` to disable. |
| `air_touch` | `0.70` | Distinct controlled touches while both car and ball are well airborne, after the car has been in the air for several steps. |
| `air_dribble` | `0.30` | Sustained airborne proximity under/behind the ball while carrying it upward/toward net. |
| `flip_reset` | `6.00` | Regaining your flip mid-air via 4-wheel ball contact while airborne. |
| `multi_reset_bonus` | `5.00` | Escalating bonus for 2nd, 3rd, 4th+ flip resets in the same airborne play. |
| `flip_after_reset` | `2.20` | Actually using the reset flip to hit/scoop the ball with power (prevents useless resets). |
| `musty_flick` | `3.50` | Airborne backflip scoop from below/behind the ball generating a strong forward/upward pop toward net. |
| `maktuf_reset` | `4.00` | Inverted/side-rolled underside scoop reset producing strong upward ball lift. |
| `arsenal_reset` | `3.20` | Nose-down underside reset under the ball popping it upward/forward. |
| `combo_dribble_reset` | `3.00` | Flip reset during, or within 1 second after, at least 6 steps of air dribbling following your own air touch. |
| `combo_takeoff_dribble` | `0.80` | Strict wall takeoff followed by a new air touch and a sustained air dribble (annealed). |
| `combo_takeoff_chain` | `4.00` | Strict wall takeoff, then air dribble, then flip reset without an opponent touch or landing. |
| `freestyle_goal_bonus` | `8.00` | Big bonus (extra for multi-resets) for scoring within 4.5s of a freestyle mechanic. |

Each combo pays once per airborne possession, with a 3-second cooldown. Landing on the arena, an opponent touch, or a demolition ends the possession. Combo rewards use the same space-awareness multiplier as other freestyle rewards.

---

## Realistic Training Timeline (i7-14700K + RTX 4070)

With `n_proc: 20` and RocketSim on an i7-14700K + RTX 4070, expect roughly **15,000–35,000 steps/sec** (~1,000–2,300 in-game hours simulated per real day):

- **First 1–3 hours (~50M–200M steps):** Drives reliably, hits the ball toward net, basic kickoffs, starts picking up boost and landing on its wheels.
- **~1 day (24h, ~1.5B–2.5B steps):** Fast ground play, wave dashes, half-flips, consistent wall takeoffs, short air dribbles, and occasional single flip resets in open space. Plays around high Diamond / Champ level in 1v1.
- **3–7 days (5B–15B+ steps):** Sustained air dribbles, deliberate flip resets with flip follow-ups, occasional double resets / musty flicks when given space, solid shadow defense and clears under pressure. Approaches GC+ mechanics.
- **True SSL + consistent triple resets / maktufs:** Community SSL bots (like Nexto/Seer/Ripple) typically take **weeks of continuous GPU training** plus manual reward tuning as the bot develops new habits. Use the live dashboard and `eval_league.py` to track real progress and tweak `config.yaml` if it starts over-focusing on one habit.

---

## Honest Weak Spots & Things to Watch For

1. **Touch/air-dribble farming:** Cooldowns and annealing strongly curb this, but if the bot starts stalling in the air instead of shooting, lower `air_dribble` / `air_touch` slightly or raise `goal_scored` / `freestyle_goal_bonus`.
2. **Heuristic mechanic detectors:** Flip resets are detected cleanly from RocketSim's exact `wheels_with_contact` + `has_flip` physics, whereas musty/maktuf/arsenal/zap-dash detectors are physics heuristics (orientation + flip + ball impulse). They reward the right family of moves, though an RL policy can sometimes find quirky angles that trigger them.
3. **Self-play vs. past checkpoints:** `rlgym-ppo` trains via live self-play (both cars use the latest policy). `eval_league.py` evaluates your latest checkpoint against past checkpoints for true ELO tracking so you can verify it's genuinely getting stronger and not just overfitting to itself.
4. **Windows training heat/load:** Running 20 RocketSim workers + RTX 4070 PPO updates will work your CPU and GPU hard. Lower `n_proc` in `config.yaml` (e.g., to `10` or `12`) if you want your PC quiet or plan to game while training.

---

## Running Tests & Smoke Test

```bash
.venv/bin/python -m pytest tests/ -v
.venv/bin/python train.py --smoke-test
```
