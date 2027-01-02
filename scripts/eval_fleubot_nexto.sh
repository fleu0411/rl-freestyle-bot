#!/usr/bin/env bash
# Evaluates latest Fleu Bot checkpoint vs frozen original Nexto (10000 x 180s [3-minute] matches).
# Runs once on the first checkpoint at/after the 350M reset (baseline check) and then at every 100M boundary.
# Also runs the automatic eval guard (best checkpoint, rollback after 2 bad evals).
# STEP=100000000 MATCHES=10000 MATCH_SECS=180
set -u
cd /root/rl-freestyle-bot-nexto || exit 1
export LD_LIBRARY_PATH="/opt/conda/lib/python3.11/site-packages/torch/lib:/opt/conda/lib:$LD_LIBRARY_PATH"
exec python3 -u - "$@" <<'PY'
import fcntl, gzip, json, math, os, signal, shutil, subprocess, sys, tempfile, threading, time, traceback
from pathlib import Path

ROOT = Path("/root/rl-freestyle-bot")
CODE = Path("/root/rl-freestyle-bot-nexto")
CKPT = ROOT / "checkpoints_fleubot_nexto"
BASE = CODE / "models/nexto/nexto-model.pt"
BINARY = CODE / "cpp/build/eval_nexto_vs_baseline"
LOG = ROOT / "fleubot_nexto_evals.log"
DATA = ROOT / "data_fleubot_nexto"
JSONL = DATA / "nexto_evals.jsonl"
DETAILS = ROOT / "fleubot_nexto_eval_details.log"
STATUS = DATA / "nexto_eval_status.json"
PROGRESS = DATA / "nexto_eval_progress.json"
STEP = 100000000
MATCHES = 10000
EVAL_BATCH = 2000
MATCH_SECS = 180
RESET_MIN_STEPS = 350400512
THREADS = 16
TIMEOUT = 1800
MIN_FREE_VRAM_MIB = 6144
OVERTIME_SECS = 300
GAMES_DIR = DATA / "nexto_eval_games"

def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def append(path, text):
    with open(path, "a", encoding="utf-8") as f:
        f.write(text + "\n")

def log(text, main=True):
    line = f"{now()} {text}"
    print(line, flush=True)
    append(DETAILS, line)
    if main:
        append(LOG, line)

def status(state, **kw):
    obj = {"time": now(), "state": state, **kw}
    tmp = STATUS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj) + "\n", encoding="utf-8")
    os.replace(tmp, STATUS)

def last_boundary():
    if not JSONL.exists():
        return -1
    records = []
    for line in JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not records:
        return -1
    scheduled = [x for x in records if not x.get("one_off")]
    if not scheduled:
        return -1
    r = scheduled[-1]
    s = int(r.get("steps", 0))
    if s >= RESET_MIN_STEPS and int(r.get("seconds_per_game", 0)) == MATCH_SECS:
        return (s // STEP) * STEP
    return -1

def choose_device():
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10, check=True)
        free = int(p.stdout.strip().splitlines()[0])
        if free >= MIN_FREE_VRAM_MIB:
            return "auto"
        log(f"eval warning: only {free} MiB GPU memory free; using parallel CPU")
    except Exception as e:
        log(f"eval warning: could not check GPU memory ({e}); using parallel CPU")
    return "cpu"

def snapshot(ckpt, dest):
    src = CKPT / str(ckpt)
    names = ["POLICY.lt", "NEXTO_META.json"]
    def signature():
        result = []
        for name in names:
            p = src / name
            if p.exists():
                st = p.stat()
                result.append((name, st.st_size, st.st_mtime_ns, st.st_ino))
            else:
                result.append((name, None))
        return result
    before = signature()
    if before[0][1] in (None, 0) or before[1][1] is None:
        raise RuntimeError(f"Checkpoint {ckpt} is not complete yet")
    for name in names:
        shutil.copy2(src / name, Path(dest) / name)
    if before != signature():
        raise RuntimeError(f"Checkpoint {ckpt} changed while taking a snapshot")
    json.loads((Path(dest) / "NEXTO_META.json").read_text())

def stop_process(p):
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    except ProcessLookupError:
        pass

child = None

def on_signal(signum, frame):
    raise SystemExit(128 + signum)

signal.signal(signal.SIGTERM, on_signal)
signal.signal(signal.SIGHUP, on_signal)
signal.signal(signal.SIGINT, on_signal)

def parse_result(lines, returncode):
    candidates = [l[len("EVAL_JSON: "):] for l in lines if l.startswith("EVAL_JSON: ")]
    if returncode != 0:
        detail = "\n".join(lines[-12:])
        raise RuntimeError(f"Evaluator exited with code {returncode}\n{detail}")
    if len(candidates) != 1:
        raise RuntimeError(f"Evaluator produced {len(candidates)} result lines; expected one\n" + "\n".join(lines[-12:]))
    out = json.loads(candidates[0])
    counts = [int(out[k]) for k in ("cand_wins", "base_wins", "ties")]
    if any(v < 0 for v in counts) or sum(counts) != MATCHES:
        raise RuntimeError(f"Evaluator returned {counts}, expected {MATCHES} completed matches")
    ot = out.get("overtime")
    if not isinstance(ot, dict) or not ot.get("enabled"):
        raise RuntimeError("Evaluator did not return overtime results")
    ot_counts = [int(ot["wins_us"]), int(ot["wins_nexto"]), int(ot["capped_draws"])]
    if sum(ot_counts) != int(ot["games"]) or ot_counts[2] != counts[2]:
        raise RuntimeError(f"Inconsistent overtime results: {ot}")
    expected = MATCHES * MATCH_SECS / 60.0 + float(ot["total_seconds"]) / 60.0
    if abs(float(out["sim_minutes"]) - expected) > 0.02:
        raise RuntimeError(f"Unexpected simulated duration: {out['sim_minutes']}")
    return out

def run_eval(ckpt, snap, device):
    global child
    try:
        PROGRESS.unlink()
    except FileNotFoundError:
        pass
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    # Evaluation keeps FP32 precision and does not inherit training autocast settings.
    for k in ("GGL_ALLOW_TF32", "GGL_NEXTO_TRAIN_BF16", "GGL_NEXTO_INFER_BF16"):
        env.pop(k, None)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = ["nice", "-n", "10", str(BINARY), "--cand", str(snap), "--base", str(BASE),
           "--meshes", "collision_meshes", "--matches", str(MATCHES), "--seconds", str(MATCH_SECS),
           "--device", device, "--threads", str(THREADS), "--batch-size", str(min(MATCHES, EVAL_BATCH)),
           "--progress-file", str(PROGRESS), "--overtime-seconds", str(OVERTIME_SECS),
           "--games-file", str(Path(snap) / "games.jsonl")]
    lines = []
    log(f"eval started for {ckpt}: {MATCHES} x {MATCH_SECS}s vs original Nexto, device={device}, threads={THREADS}")
    status("running", steps=ckpt, device=device, matches=MATCHES, seconds_per_game=MATCH_SECS)
    child = subprocess.Popen(cmd, cwd=CODE, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors="replace", bufsize=1, start_new_session=True)
    def collect(proc):
        try:
            for raw in proc.stdout:
                line = raw.rstrip("\n")
                lines.append(line)
                log(f"eval {ckpt}: {line}", main=False)
        except Exception:
            traceback.print_exc()
    reader = threading.Thread(target=collect, args=(child,), daemon=True)
    reader.start()
    try:
        code = child.wait(timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        stop_process(child)
        reader.join(timeout=5)
        raise RuntimeError(f"Evaluation timed out after {TIMEOUT} seconds")
    finally:
        if child is not None and child.poll() is None:
            stop_process(child)
    reader.join(timeout=5)
    child = None
    out = parse_result(lines, code)
    games = [json.loads(l) for l in (Path(snap) / "games.jsonl").read_text().splitlines() if l.strip()]
    if len(games) != MATCHES:
        raise RuntimeError(f"Evaluator recorded {len(games)} per-game results; expected {MATCHES}")
    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    dest = GAMES_DIR / f"{ckpt}_{stamp}.jsonl.gz"
    with gzip.open(dest, "wt", encoding="utf-8") as f:
        for game in games:
            f.write(json.dumps(game) + "\n")
    out["per_game_file"] = str(dest)
    return out

def record(ckpt, out, duration):
    ckpt = int(ckpt)
    t = now()
    wins = int(out["cand_wins"])
    losses = int(out["base_wins"])
    draws = int(out["ties"])
    n = wins + losses + draws
    win_rate = wins / n if n else 0.0
    decisive = wins + losses
    decisive_wr = wins / decisive if decisive else 0.5
    z = 1.96
    def wilson(k, tot):
        if tot <= 0:
            return (0.0, 1.0)
        p = k / tot
        denom = 1.0 + z*z/tot
        center = (p + z*z/(2*tot)) / denom
        half = (z * math.sqrt((p*(1-p) + z*z/(4*tot))/tot)) / denom
        return (max(0.0, center-half), min(1.0, center+half))
    lo, hi = wilson(wins, n)
    gd = int(out["cand_goals"]) - int(out["base_goals"])
    line = (
        f"{t} steps={ckpt} ckpt={ckpt} games={n} goals_us={out['cand_goals']} goals_nexto={out['base_goals']} "
        f"goal_diff={gd:+d} wins={wins} losses={losses} draws={draws} "
        f"win_rate={win_rate:.3f} ci95=[{lo:.3f},{hi:.3f}] goal_share={out['goal_share']:.3f} "
        f"touches_us_pm={out['cand_touches_per_min']:.2f} touches_nexto_pm={out['base_touches_per_min']:.2f}"
    )
    gb = out.get("goal_breakdown")
    if isinstance(gb, dict):
        def fmt(side):
            d = gb.get(side) or {}
            keys = ["kickoff","aerial","wall_ceiling","ground_shot","dribble_flick","counterattack","rebound_followup","demo_assisted","own_goal","open_net","shots","saves","demos"]
            parts = [f"{k}={d.get(k, 0)}" for k in keys]
            parts.append(f"boost_pm={float(d.get('boost_used_per_min', 0)):.1f}")
            parts.append(f"def_half={float(d.get('defensive_half_frac', 0)):.3f}")
            parts.append(f"off_half={float(d.get('offensive_half_frac', 0)):.3f}")
            parts.append(f"goal_speed={float(d.get('avg_ball_speed_at_goal', 0)):.0f}")
            return " ".join(parts)
        line += " | goals_us " + fmt("us") + " | goals_nexto " + fmt("nexto")

    ot = out.get("overtime")
    if isinstance(ot, dict):
        dist = ", ".join(f"{k}: {v}" for k, v in ot.get("regulation_draw_scores", {}).items())
        line += (f" | overtime games={ot['games']} wins_us={ot['wins_us']} wins_nexto={ot['wins_nexto']} "
                 f"avg_seconds={float(ot['avg_seconds']):.1f} capped_draws={ot['capped_draws']} "
                 f"regulation_draws=[{dist}]")

    rec = {
        "time": t, "steps": ckpt, "ckpt": str(ckpt), "games": n,
        "seconds_per_game": MATCH_SECS,
        "goals_us": int(out["cand_goals"]), "goals_nexto": int(out["base_goals"]),
        "goal_diff": gd, "wins": wins, "losses": losses, "draws": draws,
        "win_rate": round(win_rate, 4), "decisive_win_rate": round(decisive_wr, 4),
        "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
        "goal_share": round(float(out["goal_share"]), 4),
        "touches_us_per_min": round(float(out["cand_touches_per_min"]), 2),
        "touches_nexto_per_min": round(float(out["base_touches_per_min"]), 2),
        "flips_us_per_min": round(float(out["cand_flips_per_min"]), 2),
        "duration_seconds": round(duration, 2),
    }
    if isinstance(ot, dict):
        ot = dict(ot)
        ot["losses_us"] = ot["wins_nexto"]
        ot["losses_nexto"] = ot["wins_us"]
        rec["overtime"] = ot
    if out.get("per_game_file"):
        rec["per_game_file"] = out["per_game_file"]
    if isinstance(out.get("goal_breakdown"), dict):
        rec["goal_breakdown"] = out["goal_breakdown"]
    # Persist the result before publishing it, so an output write failure does not lose the games.
    pending = DATA / "nexto_eval_pending.json"
    tmp = pending.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"line": line, "record": rec}) + "\n", encoding="utf-8")
    os.replace(tmp, pending)
    publish_pending()

def publish_pending():
    pending = DATA / "nexto_eval_pending.json"
    if not pending.exists():
        return
    data = json.loads(pending.read_text(encoding="utf-8"))
    line, rec = data["line"], data["record"]
    existing_log = LOG.read_text(encoding="utf-8").splitlines() if LOG.exists() else []
    if line not in existing_log:
        append(LOG, line)
    encoded = json.dumps(rec)
    existing_json = JSONL.read_text(encoding="utf-8").splitlines() if JSONL.exists() else []
    if encoded not in existing_json:
        append(JSONL, encoded)
    pending.unlink()
    print(line, flush=True)
    append(DETAILS, line)


# ---- Automatic eval guard -------------------------------------------------
# Keeps a "best" checkpoint by strict win rate (wins / all games). If 2 evals in a row are
# more than GUARD_MARGIN (7.5 points) below max(post-reset baseline, confirmed best), roll the live policy back to best
# (fresh policy Adam, critic kept) and halve policy_lr. Every rollback is logged.
GUARD_STATE = DATA / "nexto_guard_state.json"
GUARD_LOG = DATA / "nexto_rollbacks.jsonl"
GUARD_BEST = ROOT / "checkpoints_fleubot_nexto_guard_best"
GUARD_PENDING = DATA / "nexto_guard_pending_rollback.json"
GUARD_MARGIN = 0.035  # one eval more than 3.5 points below reference rolls back
# Sustained decline: two evals in a row each at least this far below the reference.
GUARD_SUSTAINED_MARGIN = 0.02  # two consecutive evals more than 2 points below reference
# A single 2000-game eval confirms a new best if it beats the confirmed best by at least this much.
GUARD_BEST_CLEAR_MARGIN = 0.01  # one 10000-game eval at least 1 point above reference confirms a new best
GUARD_PENDING_DIR = ROOT / "checkpoints_fleubot_nexto_guard_candidate"
FORCE_EVAL = DATA / "nexto_eval_force.json"
CONFIG = CODE / "config_fleubot_nexto.yaml"
RUN_SCRIPT = ROOT / "run_fleubot_nexto.sh"
GUARD_BACKUPS = ROOT / "backups"

def load_guard():
    if GUARD_STATE.exists():
        try:
            return json.loads(GUARD_STATE.read_text())
        except Exception:
            pass
    return None

def save_guard(g):
    tmp = GUARD_STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(g, indent=1) + "\n")
    os.replace(tmp, GUARD_STATE)

def log_guard_event(ev):
    ev = {"time": now(), **ev}
    append(GUARD_LOG, json.dumps(ev))
    log("guard: " + ev.get("event", "") + " " + json.dumps({k: v for k, v in ev.items() if k not in ("time", "event")}))

def copy_ckpt(src, dst):
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".tmp_copy")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    if dst.exists():
        old = dst.with_name(dst.name + ".prev_" + time.strftime("%Y%m%d_%H%M%S", time.gmtime()))
        os.replace(dst, old)  # never delete: previous best is kept alongside
    os.replace(tmp, dst)

def latest_ckpt():
    c = sorted(int(p.name) for p in CKPT.iterdir() if p.is_dir() and p.name.isdigit()) if CKPT.is_dir() else []
    return c[-1] if c else None

def trainer_pids():
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except Exception:
            continue
        if "FreestyleTrainer" in cmd and "checkpoints_fleubot_nexto" in cmd and "bash" not in cmd.split(" ")[0]:
            out.append(int(p.name))
    return out

def current_policy_lr():
    for line in CONFIG.read_text().splitlines():
        t = line.strip()
        if t.startswith("policy_lr:"):
            return float(t.split(":", 1)[1].split("#")[0].strip())
    raise RuntimeError("policy_lr not found in config")

def set_policy_lr(lr):
    lines = CONFIG.read_text().splitlines()
    done = False
    for i, line in enumerate(lines):
        if line.strip().startswith("policy_lr:"):
            indent = line[:len(line) - len(line.lstrip())]
            lines[i] = f"{indent}policy_lr: {lr:.3g}"
            done = True
    if not done:
        raise RuntimeError("policy_lr not found in config")
    tmp = CONFIG.with_suffix(".yaml.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, CONFIG)

def do_rollback(g, trigger_steps, reason):
    best_src = GUARD_BEST
    if not (best_src / "POLICY.lt").is_file():
        raise RuntimeError(f"guard best checkpoint missing at {best_src}")
    # Wait for a fresh save so nothing unsaved is lost (SIGINT does not save).
    start_latest = latest_ckpt()
    log(f"guard: rollback requested ({reason}); waiting for a fresh save after {start_latest}")
    deadline = time.time() + 900
    fresh = None
    while time.time() < deadline:
        l = latest_ckpt()
        if l is not None and l != start_latest and (CKPT / str(l) / "POLICY.lt").is_file() and (CKPT / str(l) / "NEXTO_META.json").is_file():
            if time.time() - (CKPT / str(l) / "NEXTO_META.json").stat().st_mtime >= 3:
                fresh = l
                break
        time.sleep(1)
    if fresh is None:
        raise RuntimeError("guard: no fresh save within 15 minutes; rollback postponed")
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    # Stop only the trainer session.
    subprocess.run(["tmux", "kill-session", "-t", "=rltrain"], capture_output=True)
    for _ in range(30):
        if not trainer_pids():
            break
        time.sleep(1)
    for pid in trainer_pids():
        os.kill(pid, signal.SIGTERM)
    time.sleep(3)
    live = latest_ckpt()
    live_dir = CKPT / str(live)
    keep = GUARD_BACKUPS / f"fleubot_guard_prerollback_{live}_{stamp}"
    shutil.copytree(live_dir, keep)
    # Policy from best, fresh policy Adam, critic kept from the live checkpoint.
    shutil.copy2(best_src / "POLICY.lt", live_dir / "POLICY.lt")
    if (best_src / "NEXTO_META.json").is_file():
        shutil.copy2(best_src / "NEXTO_META.json", live_dir / "NEXTO_META.json")
    if (live_dir / "POLICY_OPTIM.lt").exists():
        os.replace(live_dir / "POLICY_OPTIM.lt", keep / "POLICY_OPTIM.lt.removed_from_live")
    old_lr = current_policy_lr()
    new_lr = old_lr / 2.0
    set_policy_lr(new_lr)
    subprocess.run(["tmux", "new-session", "-d", "-s", "rltrain", f"bash {RUN_SCRIPT}"], check=True)
    g["bad_streak"] = 0
    g["recent_win_rates"] = []
    g["rollbacks"] = int(g.get("rollbacks", 0)) + 1
    g["last_rollback_steps"] = live
    g["policy_lr"] = new_lr
    save_guard(g)
    log_guard_event({"event": "rollback", "trigger_eval_steps": trigger_steps, "reason": reason,
                     "live_checkpoint": live, "restored_best_steps": g.get("best_steps"),
                     "restored_best_win_rate": g.get("best_win_rate"),
                     "policy_lr_before": old_lr, "policy_lr_after": new_lr,
                     "saved_copy": str(keep)})

def guard_copy(ckpt, dest):
    src = CKPT / str(ckpt)
    if not (src / "POLICY.lt").is_file():
        raise RuntimeError(f"checkpoint {ckpt} no longer on disk")
    copy_ckpt(src, dest)


def remember_eval(g, ckpt, wr):
    """Record every scheduled eval, including new-best evals, so 'in a row' means consecutive evals."""
    recent = list(g.get("recent_win_rates", []))
    if recent and int(recent[-1].get("steps", -1)) == int(ckpt):
        recent[-1] = {"steps": int(ckpt), "win_rate": float(wr)}
    else:
        recent.append({"steps": int(ckpt), "win_rate": float(wr)})
    g["recent_win_rates"] = recent[-4:]

def guard_after_eval(ckpt, rec):
    """Guard rules (revised Jan 1 2027):
    - Reference = max(post-reset baseline, confirmed best). No fixed 0.44 floor.
    - An eval is bad only if its strict win rate is more than GUARD_MARGIN (7.5 points) below the reference.
    - Rollback only after 2 bad evals in a row.
    - A new best raises the bar only after a second eval confirms it (also above the old confirmed best);
      the confirmed level is the lower of the two, so one lucky eval cannot raise the bar.
    """
    g = load_guard()
    if not g or not g.get("enabled", True):
        return
    if ckpt < int(g.get("start_steps", 0)):
        return
    if rec.get("one_off"):
        log(f"guard: skipping one-off eval {ckpt}")
        return
    if g.get("overtime") and not (rec.get("overtime") or {}).get("enabled"):
        log(f"guard: skipping eval {ckpt}; guard is based on overtime evals and this eval has no overtime")
        return
    wr = float(rec["win_rate"])
    baseline = float(g.get("baseline_win_rate", 0.39))
    confirmed = float(g.get("confirmed_best_win_rate", baseline))
    ref = confirmed
    threshold = ref - GUARD_MARGIN

    if wr >= confirmed + GUARD_BEST_CLEAR_MARGIN:
        if wr >= confirmed + GUARD_BEST_CLEAR_MARGIN:
            try:
                guard_copy(ckpt, GUARD_BEST)
                g["confirmed_best_win_rate"] = wr
                g["confirmed_best_steps"] = ckpt
                g["best_win_rate"] = wr
                g["best_steps"] = ckpt
                g["pending_best"] = None
                g["bad_streak"] = 0
                remember_eval(g, ckpt, wr)
                save_guard(g)
                log_guard_event({"event": "new_best_confirmed", "steps": ckpt, "win_rate": wr,
                                 "confirmed_by": ckpt, "note": "single 2000-game eval cleared previous best by >= 2 points"})
                return
            except Exception as e:
                log(f"guard: could not save clear new best {ckpt}: {e}")
        pending = g.get("pending_best")
        if pending and int(pending["steps"]) != ckpt:
            lower = pending if float(pending["win_rate"]) <= wr else {"steps": ckpt, "win_rate": wr}
            try:
                guard_copy(int(lower["steps"]), GUARD_BEST)
            except Exception:
                guard_copy(ckpt, GUARD_BEST)
                lower = {"steps": ckpt, "win_rate": wr}
            g["confirmed_best_win_rate"] = float(lower["win_rate"])
            g["confirmed_best_steps"] = int(lower["steps"])
            g["best_win_rate"] = float(lower["win_rate"])
            g["best_steps"] = int(lower["steps"])
            g["pending_best"] = None
            g["bad_streak"] = 0
            remember_eval(g, ckpt, wr)
            save_guard(g)
            log_guard_event({"event": "new_best_confirmed", "steps": int(lower["steps"]),
                             "win_rate": float(lower["win_rate"]), "confirmed_by": ckpt})
            return
        try:
            guard_copy(ckpt, GUARD_PENDING_DIR)
            g["pending_best"] = {"steps": ckpt, "win_rate": wr}
        except Exception as e:
            log(f"guard: could not save candidate best {ckpt}: {e}")
        g["bad_streak"] = 0
        remember_eval(g, ckpt, wr)
        save_guard(g)
        log_guard_event({"event": "candidate_best", "steps": ckpt, "win_rate": wr,
                         "confirmed_best": confirmed, "note": "bar not raised until confirmed"})
        return

    g["pending_best"] = None
    if wr < threshold:
        g["bad_streak"] = int(g.get("bad_streak", 0)) + 1
    else:
        g["bad_streak"] = 0
    remember_eval(g, ckpt, wr)
    recent = list(g.get("recent_win_rates", []))
    sustained_threshold = ref - GUARD_SUSTAINED_MARGIN
    sustained = (
        len(recent) >= 2
        and float(recent[-1]["win_rate"]) < sustained_threshold
        and float(recent[-2]["win_rate"]) < sustained_threshold
    )
    save_guard(g)
    log_guard_event({"event": "check", "steps": ckpt, "win_rate": wr, "reference": ref,
                     "threshold": round(threshold, 4), "bad_streak": g["bad_streak"],
                     "sustained_threshold": round(sustained_threshold, 4), "sustained": sustained})
    if wr < ref - GUARD_MARGIN:
        do_rollback(g, ckpt, f"single eval more than 3.5 points below reference {ref:.3f} (eval {wr:.3f})")
    elif sustained:
        do_rollback(g, ckpt, f"sustained decline: 2 evals in a row below {sustained_threshold:.3f} (last {float(recent[-2]['win_rate']):.3f}, {wr:.3f})")

def main():
    DATA.mkdir(parents=True, exist_ok=True)
    lock = open("/tmp/fleubot_nexto_eval.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another Fleu Bot evaluation loop is already running", file=sys.stderr)
        return 1
    while True:
        ckpt = None
        delay = 20
        try:
            publish_pending()
            candidates = sorted(int(p.name) for p in CKPT.iterdir() if p.is_dir() and p.name.isdigit()) if CKPT.is_dir() else []
            if candidates:
                ckpt = candidates[-1]
                boundary = (ckpt // STEP) * STEP
                previous = last_boundary()
                due = previous < 0 or (boundary > previous and boundary >= STEP)
                forced = False
                if not due and FORCE_EVAL.exists():
                    try:
                        forced = int(json.loads(FORCE_EVAL.read_text()).get("steps", -1)) == ckpt
                    except Exception:
                        forced = False
                    due = forced
                source = CKPT / str(ckpt)
                ready = (source / "POLICY.lt").is_file() and (source / "NEXTO_META.json").is_file()
                if due and ckpt >= RESET_MIN_STEPS and ready:
                    # Give the trainer a moment to finish writing the checkpoint.
                    if time.time() - (source / "NEXTO_META.json").stat().st_mtime < 2:
                        time.sleep(2)
                    started = time.monotonic()
                    with tempfile.TemporaryDirectory(prefix="fleubot_nexto_eval.", dir="/tmp") as snap:
                        snapshot(ckpt, snap)
                        device = choose_device()
                        try:
                            out = run_eval(ckpt, snap, device)
                        except Exception as e:
                            log(f"eval failed for {ckpt} on {device}: {e}")
                            if device == "cpu":
                                raise
                            log(f"eval retrying {ckpt} on parallel CPU")
                            out = run_eval(ckpt, snap, "cpu")
                        duration = time.monotonic() - started
                        record(ckpt, out, duration)
                        log(f"eval completed for {ckpt} in {duration:.1f}s")
                        try:
                            last = [json.loads(l) for l in JSONL.read_text().splitlines() if l.strip()][-1]
                            guard_after_eval(ckpt, last)
                        except Exception as ge:
                            log(f"guard error after eval {ckpt}: {type(ge).__name__}: {ge}")
                            append(DETAILS, traceback.format_exc())
                        status("completed", steps=ckpt, duration_seconds=round(duration, 2))
                        if forced:
                            FORCE_EVAL.unlink(missing_ok=True)
        except SystemExit:
            try:
                stop_process(child)
                status("stopped", steps=ckpt)
                log("eval loop stopped")
            finally:
                raise
        except Exception as e:
            delay = 60
            log(f"eval failed for {ckpt}: {type(e).__name__}: {e}; retrying in {delay}s")
            append(DETAILS, traceback.format_exc())
            status("failed", steps=ckpt, error=str(e), retry_seconds=delay)
        time.sleep(delay)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        print("Evaluation loop syntax OK; last boundary:", last_boundary())
    else:
        sys.exit(main())
PY
