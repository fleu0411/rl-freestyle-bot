#!/usr/bin/env python3
"""Live status server for Fleu Bot (Nexto fine-tune) + paused Wall Freestyle snapshot."""
import os, sys, json, time, re, gzip, math, threading, subprocess, traceback
from pathlib import Path
from datetime import datetime, timezone, timedelta
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ROOT = Path(os.environ.get("STATUS_ROOT", Path(__file__).resolve().parent.parent))
HERE = Path(__file__).resolve().parent
PORT = int(os.environ.get("STATUS_PORT", "8765"))

FLEUBOT_DATA = ROOT / "data_fleubot_nexto"
FLEUBOT_CKPTS = ROOT / "checkpoints_fleubot_nexto"
FLEUBOT_MILESTONES = ROOT / "checkpoints_fleubot_nexto_milestones"
FLEUBOT_LOG = ROOT / "train_fleubot_nexto.log"
FLEUBOT_EVALS = FLEUBOT_DATA / "nexto_evals.jsonl"

FREESTYLE_DATA = ROOT / "data_freestyle"
FREESTYLE_CKPTS = ROOT / "checkpoints_freestyle"

# Rental billing start (Jan 1, 2027 08:08 AM EST = 13:08 UTC) and Fleu Bot run start
RENTAL_RATE_HR = 0.878
RENTAL_START_UTC = datetime(2027, 1, 1, 13, 8, tzinfo=timezone.utc).timestamp()
RUN_START_UTC = datetime(2027, 1, 2, 1, 12, 59, tzinfo=timezone.utc).timestamp()
CRITIC_WARMUP_STEPS = 100_000_000
TICK_SKIP = 8

def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def safe_json(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}

def eastern_str(ts_val):
    d = datetime.fromtimestamp(ts_val, timezone.utc)
    y = d.year
    mar = datetime(y, 3, 1, tzinfo=timezone.utc)
    nov = datetime(y, 11, 1, tzinfo=timezone.utc)
    begin = mar + timedelta(days=(6 - mar.weekday()) % 7 + 7, hours=7)
    end = nov + timedelta(days=(6 - nov.weekday()) % 7, hours=6)
    delta = -4 if begin <= d < end else -5
    return d.astimezone(timezone(timedelta(hours=delta))).strftime("%b %-d, %-I:%M:%S %p") + " ET"

def read_tail_text(path, max_bytes=32768):
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - max_bytes))
            return f.read().decode("utf-8", errors="replace")
    except Exception:
        return ""

def parse_train_log(path):
    text = read_tail_text(path, 32768)
    out = {
        "overall_sps": None,
        "collection_sps": None,
        "consumption_sps": None,
        "avg_step_reward": None,
        "policy_entropy": None,
        "policy_update_mag": None,
        "critic_update_mag": None,
        "kl_divergence": None,
        "clip_fraction": None,
        "ppo_learn_time": None,
        "collection_time": None,
        "inference_time": None,
        "env_step_time": None,
        "iterations": None,
        "total_timesteps_log": None,
        "nan_detected": False,
        "sps_history": [],
    }
    if not text:
        return out
    def last_float(pattern):
        ms = re.findall(pattern, text)
        if not ms:
            return None
        try:
            v = float(ms[-1].replace(",", ""))
            return v if math.isfinite(v) else None
        except Exception:
            return None

    out["overall_sps"] = last_float(r"Overall Steps/Second:\s*([0-9,\.eE+-]+)")
    out["collection_sps"] = last_float(r"Collection Steps/Second:\s*([0-9,\.eE+-]+)")
    out["consumption_sps"] = last_float(r"Consumption Steps/Second:\s*([0-9,\.eE+-]+)")
    out["avg_step_reward"] = last_float(r"Average Step Reward:\s*([0-9,\.eE+-]+)")
    out["policy_entropy"] = last_float(r"Policy Entropy:\s*([0-9,\.eE+-]+)")
    out["policy_update_mag"] = last_float(r"Policy Update Magnitude:\s*([0-9,\.eE+-]+)")
    out["critic_update_mag"] = last_float(r"Critic Update Magnitude:\s*([0-9,\.eE+-]+)")
    out["kl_divergence"] = last_float(r"Mean KL Divergence:\s*([0-9,\.eE+-]+)")
    out["clip_fraction"] = last_float(r"Clip Fraction:\s*([0-9,\.eE+-]+)")
    out["ppo_learn_time"] = last_float(r"PPO Learn Time:\s*([0-9,\.eE+-]+)")
    out["collection_time"] = last_float(r"Collection Time:\s*([0-9,\.eE+-]+)")
    out["inference_time"] = last_float(r"Inference Time:\s*([0-9,\.eE+-]+)")
    out["env_step_time"] = last_float(r"Env Step Time:\s*([0-9,\.eE+-]+)")
    it = last_float(r"Total Iterations:\s*([0-9,]+)")
    out["iterations"] = int(it) if it is not None else None
    ts_l = last_float(r"Total Timesteps:\s*([0-9,]+)")
    out["total_timesteps_log"] = int(ts_l) if ts_l is not None else None

    if re.search(r"\b(nan|inf|-inf)\b", text[-4000:], re.IGNORECASE):
        # Ignore benign words containing inf/nan by checking metric lines only
        for ln in text[-4000:].splitlines():
            if any(k in ln for k in ("Reward:", "Entropy:", "Loss:", "Magnitude:", "Divergence:")) and re.search(r"\b(nan|inf)\b", ln, re.I):
                out["nan_detected"] = True
                break

    # Recent SPS series for sparkline
    sps_matches = re.findall(r"Overall Steps/Second:\s*([0-9,\.]+)", text)
    vals = []
    for m in sps_matches[-40:]:
        try:
            vals.append(round(float(m.replace(",", "")), 1))
        except Exception:
            pass
    out["sps_history"] = vals
    return out

def read_evals(path):
    evals = []
    if not path.is_file():
        return evals
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                evals.append(json.loads(line))
            except Exception:
                pass
    except Exception:
        pass
    return evals

def list_ckpts(folder):
    if not folder.is_dir():
        return []
    out = []
    try:
        for p in folder.iterdir():
            if p.is_dir() and p.name.isdigit() and (p / "POLICY.lt").is_file():
                out.append(int(p.name))
    except Exception:
        pass
    return sorted(out)

def tmux_sessions():
    try:
        r = subprocess.run(["tmux", "ls", "-F", "#{session_name}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3)
        if r.returncode == 0:
            return set(r.stdout.strip().splitlines())
    except Exception:
        pass
    return set()

def sys_health():
    info = {"gpu_util": None, "vram_used_mb": None, "vram_total_mb": None, "gpu_temp_c": None,
            "disk_used_gb": None, "disk_total_gb": None, "disk_free_gb": None, "disk_pct": None,
            "ram_used_gb": None, "ram_total_gb": None}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3
        )
        if r.returncode == 0:
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                info["gpu_util"] = int(float(parts[0]))
                info["vram_used_mb"] = int(float(parts[1]))
                info["vram_total_mb"] = int(float(parts[2]))
                info["gpu_temp_c"] = int(float(parts[3]))
    except Exception:
        pass
    try:
        st = os.statvfs("/")
        total = st.f_blocks * st.f_frsize
        free = st.f_bavail * st.f_frsize
        used = total - free
        info["disk_total_gb"] = round(total / (1024**3), 1)
        info["disk_free_gb"] = round(free / (1024**3), 1)
        info["disk_used_gb"] = round(used / (1024**3), 1)
        info["disk_pct"] = round(100.0 * used / total, 1) if total > 0 else 0.0
    except Exception:
        pass
    try:
        mem = {}
        for ln in Path("/proc/meminfo").read_text().splitlines():
            k, v = ln.split(":", 1)
            mem[k.strip()] = int(v.strip().split()[0])
        tot_gb = mem.get("MemTotal", 0) / (1024**2)
        avail_gb = mem.get("MemAvailable", 0) / (1024**2)
        info["ram_total_gb"] = round(tot_gb, 1)
        info["ram_used_gb"] = round(max(0.0, tot_gb - avail_gb), 1)
    except Exception:
        pass
    return info

class Cache:
    def __init__(self):
        self.payload = b"{}"
        self.compressed = gzip.compress(b"{}")
        self.last_sys = 0.0
        self.sys_cache = {}

    def refresh(self):
        now = time.time()
        if now - self.last_sys >= 15.0:
            self.sys_cache = sys_health()
            self.last_sys = now

        st = safe_json(FLEUBOT_DATA / "training_stats.json")
        log_m = parse_train_log(FLEUBOT_LOG)
        evals = read_evals(FLEUBOT_EVALS)
        ckpts = list_ckpts(FLEUBOT_CKPTS)
        milestones = list_ckpts(FLEUBOT_MILESTONES)
        sessions = tmux_sessions()

        steps = max(int(st.get("cumulative_timesteps", 0) or 0), int(log_m.get("total_timesteps_log") or 0))
        # 1v1 counts 2 agent-steps per physics tick -> physics_ticks = steps / 2
        # sim_seconds = physics_ticks * TICK_SKIP / 120 = (steps / 2) * 8 / 120 = steps / 30
        physics_ticks = steps / 2.0
        sim_hours = physics_ticks * TICK_SKIP / 120.0 / 3600.0
        sim_days = sim_hours / 24.0

        games_obj = st.get("games", {}) if isinstance(st.get("games"), dict) else {}
        games_played = int(st.get("games_played", 0) or games_obj.get("games", 0) or 0)
        games_1v1 = int(games_obj.get("games_1v1", 0) or 0)
        games_drills = int(games_obj.get("games_drills", 0) or 0)

        in_warmup = steps < CRITIC_WARMUP_STEPS
        warmup_pct = min(100.0, round(100.0 * steps / CRITIC_WARMUP_STEPS, 1))
        phase = "Phase 1: Critic Warmup (Policy Frozen)" if in_warmup else "Phase 2: Conservative Fine-Tuning"
        policy_lr = 0.0 if in_warmup else 5e-6
        critic_lr = 3.0e-4 if in_warmup else 1.5e-4

        latest_eval = evals[-1] if evals else None
        ot_evals = [e for e in evals if (e.get("overtime") or {}).get("enabled")]
        comparable = ot_evals if ot_evals else evals
        best_eval = max(comparable, key=lambda e: (e.get("win_rate", 0), e.get("goal_diff", -999))) if comparable else None

        # Paused Wall Freestyle snapshot
        fs_st = safe_json(FREESTYLE_DATA / "training_stats.json")
        fs_ckpts = list_ckpts(FREESTYLE_CKPTS)
        fs_steps = max(int(fs_st.get("timesteps", 0) or 0), fs_ckpts[-1] if fs_ckpts else 0)
        # Freestyle is solo 1v0: 1 agent-step = 1 physics tick
        fs_sim_hours = fs_steps * TICK_SKIP / 120.0 / 3600.0

        run_hours = max(0.0, (now - RUN_START_UTC) / 3600.0)
        rental_hours = max(0.0, (now - RENTAL_START_UTC) / 3600.0)

        data = {
            "active_run": "fleubot_nexto",
            "updated_at": now,
            "updated_et": eastern_str(now),
            "fleubot": {
                "running": "rltrain" in sessions,
                "eval_loop_running": "eval_fleubot" in sessions,
                "milestones_running": "milestones_fleubot" in sessions,
                "steps": steps,
                "physics_ticks": int(physics_ticks),
                "sim_hours": round(sim_hours, 2),
                "sim_days": round(sim_days, 2),
                "games_played": games_played,
                "games_1v1": games_1v1,
                "games_drills": games_drills,
                "goals_per_game": st.get("goals_per_game"),
                "avg_car_speed": st.get("avg_car_speed"),
                "sps": log_m["overall_sps"] or st.get("sps"),
                "avg_sps": st.get("avg_sps"),
                "collection_sps": log_m["collection_sps"],
                "consumption_sps": log_m["consumption_sps"],
                "sps_history": log_m["sps_history"],
                "phase": phase,
                "in_warmup": in_warmup,
                "warmup_target": CRITIC_WARMUP_STEPS,
                "warmup_pct": warmup_pct,
                "policy_lr": policy_lr,
                "critic_lr": critic_lr,
                "clip_range": 0.10,
                "target_kl": 0.01,
                "reward_mode": "Nexto (NectoRewardFunction port)",
                "opponent_mix": "50% frozen Nexto / 15% past versions / 35% latest self",
                "log_metrics": {
                    "avg_step_reward": log_m["avg_step_reward"],
                    "policy_entropy": log_m["policy_entropy"],
                    "policy_update_mag": log_m["policy_update_mag"],
                    "critic_update_mag": log_m["critic_update_mag"],
                    "kl_divergence": log_m["kl_divergence"],
                    "clip_fraction": log_m["clip_fraction"],
                    "collection_time": log_m["collection_time"],
                    "inference_time": log_m["inference_time"],
                    "env_step_time": log_m["env_step_time"],
                    "ppo_learn_time": log_m["ppo_learn_time"],
                    "iterations": log_m["iterations"],
                    "nan_detected": log_m["nan_detected"],
                },
                "latest_checkpoint": ckpts[-1] if ckpts else None,
                "checkpoint_count": len(ckpts),
                "milestones": milestones,
                "nexto_evals": evals,
                "latest_eval": latest_eval,
                "best_eval": best_eval,
                "eval_schedule": "10000 × 180s head-to-head matches vs frozen original Nexto, golden-goal overtime (max 5 min), every 100M steps (with 95% Wilson range)",
                "overtime_calibration": safe_json(FLEUBOT_DATA / "nexto_overtime_calibration.json"),
                "eval_status": safe_json(FLEUBOT_DATA / "nexto_eval_status.json"),
                "eval_progress": safe_json(FLEUBOT_DATA / "nexto_eval_progress.json"),
                "eval_guard": safe_json(FLEUBOT_DATA / "nexto_guard_state.json"),
                "rollbacks": read_evals(FLEUBOT_DATA / "nexto_rollbacks.jsonl"),
            },
            "freestyle_paused": {
                "status": "paused",
                "paused_checkpoint": fs_ckpts[-1] if fs_ckpts else None,
                "steps": fs_steps,
                "sim_hours": round(fs_sim_hours, 1),
                "sim_days": round(fs_sim_hours / 24.0, 1),
                "stage": fs_st.get("curriculum_stage", "B"),
                "episodes": fs_st.get("episodes"),
                "air_touches_per_ep": fs_st.get("air_touches_per_ep"),
                "avg_air_dribble_chain": fs_st.get("avg_air_dribble_chain"),
                "max_air_dribble_chain": fs_st.get("max_air_dribble_chain"),
                "steps_per_sec_last": fs_st.get("steps_per_sec"),
            },
            "rental": {
                "rate_per_hr": RENTAL_RATE_HR,
                "run_hours": round(run_hours, 2),
                "run_spend": round(run_hours * RENTAL_RATE_HR, 2),
                "total_hours": round(rental_hours, 2),
                "total_spend": round(rental_hours * RENTAL_RATE_HR, 2),
                "hardware": "Threadripper PRO 7985WX (64C/128T) + NVIDIA L40S 46GB",
            },
            "system": self.sys_cache,
        }
        raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
        self.payload = raw
        self.compressed = gzip.compress(raw)

c = Cache()

def loop():
    while True:
        start = time.monotonic()
        try:
            c.refresh()
        except Exception:
            traceback.print_exc()
        time.sleep(max(0.2, 5.0 - (time.monotonic() - start)))

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        compressed = "gzip" in self.headers.get("Accept-Encoding", "")
        if path in ("/", "/index.html"):
            body, zipped, typ = PAGE, PAGE_GZ, "text/html; charset=utf-8"
        elif path == "/api/status":
            body, zipped, typ = c.payload, c.compressed, "application/json; charset=utf-8"
        elif path == "/healthz":
            body, zipped, typ = b"ok", None, "text/plain"
        elif path == "/favicon.ico":
            self.send_response(204); self.send_header("Content-Length", "0"); self.end_headers(); return
        else:
            self.send_error(404); return
        use_gz = compressed and zipped is not None
        data = zipped if use_gz else body
        self.send_response(200)
        self.send_header("Content-Type", typ)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Vary", "Accept-Encoding")
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    do_HEAD = do_GET
    def log_message(self, *args): pass

class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

if __name__ == "__main__":
    try:
        if os.getpriority(os.PRIO_PROCESS, 0) < 19:
            os.nice(19 - os.getpriority(os.PRIO_PROCESS, 0))
    except OSError:
        pass
    PAGE = (HERE / "index.html").read_bytes()
    PAGE_GZ = gzip.compress(PAGE)
    c.refresh()
    threading.Thread(target=loop, daemon=True).start()
    Server(("127.0.0.1", PORT), Handler).serve_forever()
