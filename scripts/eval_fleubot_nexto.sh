#!/usr/bin/env bash
# Evaluates latest Fleu Bot checkpoint vs frozen original Nexto (200 x 180s [3-minute] matches).
# Runs once on the first checkpoint at/after the 350M reset (baseline check) and then at every 50M boundary.
# STEP=50000000 MATCHES=200 MATCH_SECS=180
set -u
cd /root/rl-freestyle-bot-nexto || exit 1
export LD_LIBRARY_PATH="/opt/conda/lib/python3.11/site-packages/torch/lib:/opt/conda/lib:$LD_LIBRARY_PATH"
exec python3 -u - "$@" <<'PY'
import fcntl, json, math, os, signal, shutil, subprocess, sys, tempfile, threading, time, traceback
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
STEP = 50000000
MATCHES = 200
MATCH_SECS = 180
RESET_MIN_STEPS = 350400512
THREADS = 16
TIMEOUT = 1800
MIN_FREE_VRAM_MIB = 6144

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
    r = records[-1]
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
    if abs(float(out["sim_minutes"]) - MATCHES * MATCH_SECS / 60.0) > 0.01:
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
           "--device", device, "--threads", str(THREADS), "--batch-size", str(MATCHES),
           "--progress-file", str(PROGRESS)]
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
    return parse_result(lines, code)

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
                        status("completed", steps=ckpt, duration_seconds=round(duration, 2))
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
