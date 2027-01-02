#!/usr/bin/env python3
"""Live status server for wall freestyle training."""
import os, sys, json, time, re, gzip, math, threading, subprocess, traceback
from pathlib import Path
from datetime import datetime, timezone, timedelta
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from cumulative import CumulativeEpisodes

ROOT = Path(os.environ.get("STATUS_ROOT", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data_freestyle"
PORT = int(os.environ.get("STATUS_PORT", "8765"))
START = datetime(2027, 1, 1, 23, 15, tzinfo=timezone.utc).timestamp()
RATE = 0.878
HERE = Path(__file__).resolve().parent
STAGES = ["Air touches", "Air dribbles", "Resets and mustys", "Advanced: quad resets, Arsenal, TKO, pogo"]
GATES = {
    "gate_a1_rate": (0, "At least 1 controlled air touch", ["gate_a1", "a1", "controlled_air_touch"]),
    "gate_a2_rate": (0, "2+ close air touches", ["gate_a2", "a2", "close_touches", "two_close_touches"]),
    "chain5_rate": (1, "5+ touch close air dribble", ["chain5", "chain_5", "five_touch_chain"]),
    "nobounce_goal_rate": (1, "No-bounce air dribble goal", ["nobounce_goal", "no_bounce_goal", "no_bounce_dribble_goal", "nobounce"]),
    "good_placement_goal_rate": (1, "Well-placed goal", ["good_placement_goal", "good_placement", "placement_goal"]),
    "reset_touch_rate": (2, "Flip reset followed by a touch", ["reset_touch", "reset_followup", "reset_follow", "flip_reset_touch"]),
}
VARIANT_NAMES = {
    "PoppedOffWall":"Popped off wall",
    "RollingUpWall":"Rolling up wall",
    "UnderBallAir":"Under ball in air",
    "NearWallMidAir":"Near wall in air",
    "BallOnCarWall":"Ball on car up the wall",
    "AirDribbleMid":"Air dribble in progress",
    "ResetReady":"Ready for a flip reset",
}
WALL_NAMES = {
    "SideOwnHalf":"Side wall · own half",
    "SideOpponentHalf":"Side wall · opponent half",
    "BackOwnHalf":"Back wall · own half",
    "BackOpponentHalf":"Back wall · opponent half",
    "CornerOwnHalf":"Corner · own half",
    "CornerOpponentHalf":"Corner · opponent half",
}
HISTORY_KEYS = ["timesteps", "steps_per_sec", "air_touches_per_ep", "avg_air_dribble_chain",
                "rolling_air_touches_per_ep", "rolling_avg_air_dribble_chain"]

def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def ts(v):
    try:
        if num(v): return float(v)
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        if d.tzinfo is None: d = d.replace(tzinfo=timezone.utc)
        return d.timestamp()
    except Exception:
        return 0

def loads(s):
    return json.loads(s, parse_constant=lambda x: None)

def eastern(t):
    """US Eastern time without requiring system timezone data."""
    d = datetime.fromtimestamp(t, timezone.utc)
    y = d.year
    mar = datetime(y, 3, 1, tzinfo=timezone.utc)
    nov = datetime(y, 11, 1, tzinfo=timezone.utc)
    begin = mar + timedelta(days=(6-mar.weekday()) % 7 + 7, hours=7)
    end = nov + timedelta(days=(6-nov.weekday()) % 7, hours=6)
    delta = -4 if begin <= d < end else -5
    return d.astimezone(timezone(timedelta(hours=delta))).strftime("%b %-d, %-I:%M %p") + " ET"

class Incremental:
    """Read only complete, newly appended JSONL records."""
    def __init__(self, path, on_record, on_reset):
        self.path, self.on_record, self.on_reset = path, on_record, on_reset
        self.offset = 0
        self.inode = None
        self.head = b""

    def read(self):
        try:
            with self.path.open("rb") as f:
                st = os.fstat(f.fileno())
                head = f.read(min(128, st.st_size))
                changed = self.inode is not None and (
                    st.st_ino != self.inode or st.st_size < self.offset or
                    (self.head and head[:len(self.head)] != self.head[:len(head)]))
                if changed:
                    self.offset = 0
                    self.on_reset()
                self.inode = st.st_ino
                self.head = head
                f.seek(self.offset)
                while True:
                    line = f.readline()
                    if not line or not line.endswith(b"\n"):
                        break
                    self.offset = f.tell()
                    try:
                        obj = loads(line)
                        if isinstance(obj, dict): self.on_record(obj)
                    except (ValueError, TypeError, KeyError):
                        pass
        except FileNotFoundError:
            if self.inode is not None:
                self.offset, self.inode, self.head = 0, None, b""
                self.on_reset()

def scalar(s):
    s = s.strip()
    if not s: return None
    if s[0] == "{" and s.endswith("}"):
        try: return loads(s)
        except ValueError: pass
        out = {}
        for part in s[1:-1].split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                out[k.strip().strip("\"'")] = scalar(v)
        return out
    if s[0] == "[" and s.endswith("]"):
        return [scalar(x) for x in s[1:-1].split(",") if x.strip()]
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'": return s[1:-1]
    if s.lower() in ("true", "false"): return s.lower() == "true"
    if s.lower() in ("null", "~"): return None
    try:
        if s.endswith("%"): return float(s[:-1]) / 100
        return float(s.replace("_", "")) if re.fullmatch(r"[+-]?[0-9_]+(?:\.[0-9_]*)?(?:[eE][+-]?[0-9]+)?", s) else s
    except ValueError:
        return s

def parse_yaml(text):
    """Parse the nested scalar mappings used by the trainer configuration."""
    root = {}
    stack = [(-1, root)]
    for raw in text.splitlines():
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
        if not line.strip(): continue
        m = re.match(r"^(\s*)(?:-\s+)?([^:#]+?)\s*:\s*(.*)$", line)
        if not m: continue
        indent = len(m.group(1))
        key = m.group(2).strip().strip("\"'")
        val = m.group(3)
        while len(stack) > 1 and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if not val:
            child = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = scalar(val)
    return root

def flatten(d, path=()):
    for k, v in d.items():
        p = path + (str(k),)
        if isinstance(v, dict):
            yield from flatten(v, p)
        else:
            yield p, v

def norm(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(s))
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

def fraction(v):
    if isinstance(v, str):
        try: v = scalar(v)
        except Exception: return None
    if not num(v): return None
    if v < 0 or v > 100: return None
    return float(v) / 100 if v > 1 else float(v)

def threshold(key, cfg):
    stage, _, aliases = GATES[key]
    letter = "ABCD"[stage]
    best = (0, 0.70, False)
    specific = set(aliases + [key])
    for path, raw in flatten(cfg):
        parts = [norm(p) for p in path]
        joined = "_".join(parts)
        leaf = parts[-1]
        if any(x in joined for x in ("weight", "w_", "reward", "steps", "checks", "interval", "window")):
            continue
        v = fraction(raw)
        if v is None: continue
        score = 0
        reduced = leaf
        for _ in range(3):
            reduced = re.sub(r"^(?:min_|minimum_|required_|target_|threshold_|gate_threshold_)", "", reduced)
            reduced = re.sub(r"_(?:threshold|thresholds|target|min|minimum|required|gate|fraction|pct|percent)$", "", reduced)
        candidates = {leaf, reduced}
        if candidates & specific or candidates & {a + "_rate" for a in aliases}:
            score = 100
        # Nested metric definition: gate_a1_rate: {threshold: 0.7}
        if leaf in ("threshold", "target", "min", "minimum", "required", "required_rate", "min_rate"):
            if len(parts) > 1 and parts[-2] in specific | {a + "_rate" for a in aliases}:
                score = 110
        if not score and re.fullmatch(
            r"(?:gate_)?(?:stage_)?([abcd])_?(?:stage_)?(?:gate_)?(?:threshold|target|required_rate|consistency|consistency_rate|consistency_threshold|rate_threshold|success_rate|min_rate)", leaf):
            m = re.search(r"(?:^|_)([abcd])(?:_|$)", leaf)
            if m and m.group(1) == letter.lower(): score = 60
        if not score and leaf in ("threshold", "target", "required_rate", "consistency", "consistency_threshold", "min_rate", "gate_threshold"):
            parents = parts[:-1]
            if any(p in (letter.lower(), "stage_"+letter.lower(), "gate_"+letter.lower(), "gates_"+letter.lower()) for p in parents):
                if any("gate" in p or "curric" in p or "stage" in p for p in parents):
                    score = 60
            if parents and any(p in ("gates", "curriculum", "curriculum_gates", "stage_gates", "consistency") for p in parents) and not any(
                re.fullmatch(r"(?:stage_|gate_)?[abcd]", p) for p in parents):
                score = 40
        if not score and leaf in (
            "consistency_threshold", "consistency_target", "gate_threshold", "gate_target",
            "curriculum_threshold", "stage_gate_threshold", "stage_threshold",
            "required_consistency", "consistency_rate", "gate_consistency",
            "gate_rate_threshold", "curriculum_gate_threshold", "stage_gate_rate",
            "advance_threshold", "gate_consistency_threshold", "curriculum_consistency_threshold"):
            score = 40
        # Prefer thresholds scoped to the matching stage.
        scoped = [m.group(1) for p in parts[:-1] for m in [re.fullmatch(r"(?:stage_|gate_|gates_)?([abcd])", p)] if m]
        if score and scoped:
            if letter.lower() in scoped: score += 5
            else: continue
        if score > best[0]:
            best = (score, v, True)
    return best[1], best[2]

def rate_value(v):
    if num(v): return float(v)
    if isinstance(v, dict):
        for k in ("overall", "rate", "value", "all", "average", "fraction"):
            if num(v.get(k)): return float(v[k])
    return None

def find_gates(stats):
    result = {k: {"value": None, "variants": {}} for k in GATES}
    def walk(d, path=()):
        if not isinstance(d, dict): return
        for k, v in d.items():
            if "threshold" in str(k).lower() or k in ("reward_terms", "wall_starts"):
                continue
            if k in GATES:
                val = rate_value(v)
                if not path or path[-1] in ("gates", "curriculum", "consistency", "gate_rates", "rolling", "overall", "metrics"):
                    if val is not None: result[k]["value"] = val
                    if isinstance(v, dict):
                        for name in ("variants", "per_variant", "by_variant", "by_start", "starts", "breakdown"):
                            sub = v.get(name)
                            if isinstance(sub, dict):
                                for vn, vv in sub.items():
                                    x = rate_value(vv)
                                    if x is not None: result[k]["variants"][str(vn)] = x
                        for vn, vv in v.items():
                            if vn not in ("overall","rate","value","all","average","fraction","count","episodes","successes","threshold","target"):
                                if num(vv): result[k]["variants"][str(vn)] = float(vv)
                elif val is not None:
                    result[k]["variants"][" / ".join(path)] = val
            elif isinstance(v, dict):
                walk(v, path + (str(k),))
    walk(stats)
    # Also accept sibling breakdown maps indexed by variant or by gate.
    for parent in [stats] + [v for v in stats.values() if isinstance(v, dict)]:
        for k, v in parent.items():
            nk = norm(k)
            if isinstance(v, dict) and any(w in nk for w in ("variant", "by_start", "per_start", "start_type")):
                for a, b in v.items():
                    if a in GATES and isinstance(b, dict):
                        for vn, vv in b.items():
                            x = rate_value(vv)
                            if x is not None: result[a]["variants"][str(vn)] = x
            for g in GATES:
                if isinstance(v, dict) and k != g and (k.startswith(g+"_") or (k.endswith("_"+g))) :
                    for vn, vv in v.items():
                        x = rate_value(vv)
                        if x is not None: result[g]["variants"][str(vn)] = x
    return result

LABELS = {
 "air_dribble_goal_no_bounce": "No-bounce air dribble goal",
 "corner_freestyle_goal": "Corner goal off a freestyle",
 "flip_reset": "Flip reset",
 "flip_reset_touch": "Touch after a flip reset",
 "musty": "Musty flick",
 "double_reset_chain": "Double reset",
 "triple_reset_chain": "Triple reset",
 "quad_reset_chain": "Quad reset",
 "tko_reset": "TKO reset",
 "pogo_chain": "Pogo chain",
 "arsenal_musty": "Arsenal musty",
 "reset_goal": "Reset goal",
 "air_dribble": "Air dribble",
}

def milestone_view(m):
    event = str(m.get("event", ""))
    d = m.get("details") if isinstance(m.get("details"), dict) else {}
    kind = "first"
    if event == "longest_air_dribble_chain_record":
        title = "New air dribble record"
        kind = "record"
    elif event.startswith("first_"):
        base = event[6:]
        label = LABELS.get(base, base.replace("_", " ").capitalize())
        title = "First " + label[0].lower() + label[1:]
    elif event.startswith("consistent_"):
        base = event[11:]
        label = LABELS.get(base, base.replace("_", " ").capitalize())
        title = label + " crossed the repeat-event count"
        kind = "repeat"
    else:
        title = event.replace("_", " ").capitalize()
        kind = "other"
    bits = []
    for k in ("chain_touches", "chain_len"):
        if num(d.get(k)): bits.append(str(int(d[k])) + " touches")
    if d.get("origin") in ("air", "ground"): bits.append("From the air" if d["origin"] == "air" else "From the ground")
    if num(d.get("speed")): bits.append("%.0f km/h" % (d["speed"] * .036))
    if num(d.get("resets")): bits.append(str(int(d["resets"])) + " resets")
    if kind == "repeat": bits.append("Trainer counter; does not necessarily mean consistent success")
    t = ts(m.get("timestamp"))
    return {"event": event, "title": title, "kind": kind, "step": m.get("step", 0),
            "timestamp": t, "time_et": eastern(t) if t else "", "detail": " · ".join(bits)}

class Collector:
    def __init__(self):
        self.stats = {}
        self.history = []
        self.milestones = {}
        self.file_cache = {}
        self.parsed_cache = {}
        self.stride = 1_000_000
        self.hist = Incremental(DATA/"freestyle_stats.jsonl", self.add_history, self.reset_history)
        self.miles = Incremental(DATA/"milestones.jsonl", self.add_milestone, self.milestones.clear)
        self.payload = b"{}"
        self.compressed = gzip.compress(self.payload)
        self.cpu_start = time.process_time()
        self.wall_start = time.time()

    def reset_history(self):
        self.history = []

    def add_history(self, d):
        step = d.get("timesteps")
        if not num(step): return
        p = {k: d.get(k) if num(d.get(k)) else None for k in HISTORY_KEYS}
        # Keep the restarted timeline when training resumes from an earlier checkpoint.
        while self.history and self.history[-1]["timesteps"] > step:
            self.history.pop()
        if self.history and self.history[-1]["timesteps"] == step:
            self.history[-1] = p
        else:
            self.history.append(p)
        if len(self.history) > 4000:
            self.history = self.history[::2] + ([p] if len(self.history[::2]) and self.history[::2][-1] is not p else [])

    def add_milestone(self, m):
        e = m.get("event")
        if not isinstance(e, str): return
        existing = self.milestones.get(e)
        order = lambda x: (ts(x.get("timestamp")), x.get("step") or 0)
        if existing is None or order(m) < order(existing):
            self.milestones[e] = m

    def cached_text(self, path):
        try:
            st = path.stat()
            sig = (st.st_ino, st.st_mtime_ns, st.st_size)
            old = self.file_cache.get(str(path))
            if old and old[0] == sig: return old[1]
            text = path.read_text()
            self.file_cache[str(path)] = (sig, text)
            return text
        except OSError:
            return ""

    def cached_parse(self, path, parser):
        text = self.cached_text(path)
        key = str(path)
        old = self.parsed_cache.get(key)
        if old is not None and old[0] == text:
            return old[1]
        result = parser(text)
        self.parsed_cache[key] = (text, result)
        return result

    def is_trainer(self, pid):
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                args=f.read().split(b"\0")
            exe=os.path.basename(args[0].decode(errors="replace"))
            if not exe.startswith("WallFreestyleTrainer"): return False
            with open("/proc/%s/stat" % pid) as f:
                return f.read().rsplit(")",1)[1].split()[0] not in ("Z","X")
        except (OSError,IndexError):
            return False

    def trainer(self):
        pid=getattr(self,"trainer_pid",None)
        if pid and self.is_trainer(pid): return True
        self.trainer_pid=None
        try:
            with os.scandir("/proc") as entries:
                for p in entries:
                    if p.name.isdigit() and self.is_trainer(p.name):
                        self.trainer_pid=p.name
                        return True
        except OSError:
            r=subprocess.run(["pgrep","-x","WallFreestyleTr"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            return r.returncode==0
        return False

    def refresh(self):
        try:
            s = self.cached_parse(DATA/"training_stats.json", loads)
            if isinstance(s, dict): self.stats = s
        except (ValueError, TypeError):
            pass
        errors = []
        self.hist.read()
        self.miles.read()
        s = self.stats
        cfg = self.cached_parse(ROOT/"config_freestyle.yaml", parse_yaml)
        steps = s.get("timesteps") or 0
        speed = s.get("steps_per_sec")
        stats_time = ts(s.get("timestamp"))
        log_time = 0
        try:
            lp = ROOT/"train_freestyle.log"
            with lp.open("rb") as f:
                st = os.fstat(f.fileno())
                log_time = st.st_mtime
                f.seek(max(0, st.st_size-32768))
                tail = f.read().decode(errors="replace")
            log_steps = re.findall(r"^Total Timesteps:\s*([\d,]+)\s*$", tail, re.M)
            log_speed = re.findall(r"^Overall Steps/Second:\s*([\d,.]+)\s*$", tail, re.M)
            if log_time >= stats_time:
                if log_steps:
                    ls = int(log_steps[-1].replace(",", ""))
                    # Avoid an old log from a previous run overriding a rollback.
                    if ls >= steps and ls - steps < 20_000_000:
                        steps = ls
                        if log_speed: speed = float(log_speed[-1].replace(",", ""))
        except OSError:
            pass
        except (ValueError, TypeError):
            errors.append("Could not read the latest training log.")

        running = self.trainer()
        now = time.time()
        stage = str(s.get("curriculum_stage", "A")).upper()
        idx = "ABCD".find(stage) if len(stage) == 1 else -1
        if idx < 0:
            idx = s.get("curriculum_stage_idx", 0)
            if not isinstance(idx, int) or idx not in range(4): idx = 0
            stage = "ABCD"[idx]

        found = find_gates(s)
        gates = []
        for key, (si, label, _) in GATES.items():
            item = found[key]
            if item["value"] is None: continue
            target, configured = threshold(key, cfg)
            gates.append({"key": key, "stage": "ABCD"[si], "label": label, "value": item["value"],
                          "target": target, "configured": configured, "variants": item["variants"]})
        current = [g for g in gates if g["stage"] == stage]
        cg = cfg.get("curriculum_gates")
        if isinstance(cg, dict) or isinstance(s.get("gate_thresholds"), dict):
            cg = cg if isinstance(cg, dict) else {}
            exported = s.get("gate_thresholds") if isinstance(s.get("gate_thresholds"), dict) else {}
            mode = cg.get("b_goal_mode", "nobounce_and_average_placement")
            bkey = {"nobounce_and_each_placed":"nobounce_placed_goal_rate",
                    "nobounce_or_placed":"nobounce_or_placed_goal_rate"}.get(mode, "nobounce_goal_rate")
            blabel = {"nobounce_and_each_placed":"Well-placed no-bounce air dribble goal",
                      "nobounce_or_placed":"No-bounce or well-placed air dribble goal"}.get(mode,"No-bounce air dribble goal")
            a2 = cg.get("a_close_chain_touches",2)
            b2 = cg.get("b_close_chain_touches",5)
            defs = [
                ("A","gate_a1_rate","At least 1 controlled air touch","a_controlled_touch","gate_a1_rate",.70,"percent"),
                ("A","gate_a2_rate","%s+ close air touches" % int(a2 if num(a2) else 2),"a_two_close_touches","gate_a2_rate",.70,"percent"),
                ("B","chain5_rate","%s+ touch close air dribble" % int(b2 if num(b2) else 5),"b_chain5","chain5_rate",.70,"percent"),
                ("B",bkey,blabel,"b_nobounce_goal","gate_b_goal_rate",.70,"percent"),
            ]
            if mode == "nobounce_and_average_placement":
                defs.append(("B","rolling_avg_nobounce_goal_placement","Average placement of no-bounce goals","b_placement","rolling_avg_nobounce_goal_placement",.50,"number"))
            defs += [
                ("C","reset_touch_rate","Flip reset followed by a touch","c_reset_touch","reset_touch_rate",.70,"percent"),
                ("C","nobounce_goal_rate","No-bounce air dribble goal","c_nobounce_goal","gate_c_nobounce_goal_rate",.70,"percent"),
            ]
            conditional = num(s.get("controlled_attempt_rate"))
            comparisons = {}
            if conditional:
                a2n = int(a2 if num(a2) else 2)
                b2n = int(b2 if num(b2) else 5)
                bdefs = [
                    ("B","controlled_attempt_rate","Controlled attempts (%s+ close air touches)" % a2n,
                     "b_controlled_attempt","controlled_attempt_rate",.70,"percent"),
                    ("B","chain5_given_control_rate","%s+ touch close air dribble once it has control" % b2n,
                     "b_chain5_given_control","chain5_given_control_rate",.70,"percent"),
                    ("B","gate_b_goal_given_control_rate",blabel+" once it has control",
                     "b_nobounce_goal_given_control","gate_b_goal_given_control_rate",.70,"percent"),
                ]
                if mode == "nobounce_and_average_placement":
                    bdefs.append(("B","rolling_avg_nobounce_goal_placement_given_control",
                                  "Average placement of no-bounce goals once it has control","b_placement",
                                  "rolling_avg_nobounce_goal_placement_given_control",.50,"number"))
                bdefs.append(("B","controlled_attempts","Controlled attempts in the recent window",
                              "b_min_controlled_attempts","controlled_attempts",20000,"count"))
                defs = [d for d in defs if d[0]=="A"] + bdefs + [d for d in defs if d[0]=="C"]
                comparisons = {
                    "chain5_given_control_rate":"chain5_rate",
                    "gate_b_goal_given_control_rate":"gate_b_goal_rate" if num(s.get("gate_b_goal_rate")) else bkey,
                    "rolling_avg_nobounce_goal_placement_given_control":"rolling_avg_nobounce_goal_placement",
                }
            exact=[]
            variants=s.get("start_variants") if isinstance(s.get("start_variants"),dict) else {}
            names=VARIANT_NAMES
            for st,key,label,ck,ek,default,unit in defs:
                value=s.get(key)
                if st=="B" and ck=="b_nobounce_goal" and num(s.get("gate_b_goal_rate")):
                    value=s["gate_b_goal_rate"]
                if not num(value): continue
                # Use the thresholds exported by the running trainer when available,
                # because an edited config only takes effect after a restart.
                if conditional and st=="B":
                    target=exported.get(ek)
                    configured=num(target)
                    if not configured:
                        target=cg.get(ck)
                        configured=num(target)
                else:
                    target=cg.get(ck)
                    configured=num(target)
                    if not configured:
                        target=exported.get(ek)
                if not num(target): target=default
                vv={}
                overall_key=comparisons.get(key) if st=="B" else None
                overall_vv={}
                for vn,vd in variants.items():
                    name=names.get(vn,vn)
                    if isinstance(vd,dict) and num(vd.get(key)):
                        if conditional:
                            denominator = ("controlled_attempts" if overall_key else
                                           "controlled_attempts" if key=="controlled_attempts" else "episodes")
                            if key=="controlled_attempts":
                                if not num(vd.get("episodes")) or vd["episodes"]<=0: continue
                            elif num(vd.get(denominator)) and vd[denominator]<=0:
                                continue
                        vv[name]=vd[key]
                        if overall_key:
                            ov = vd.get(bkey) if overall_key=="gate_b_goal_rate" else vd.get(overall_key)
                            if num(ov):
                                overall_vv[name]=ov
                if not variants and key in found: vv=found[key]["variants"]
                item={"key":st+"_"+key,"stage":st,"label":label,"value":value,"target":target,
                      "configured":configured,"variants":vv,"unit":unit}
                if overall_key and num(s.get(overall_key)):
                    item["overall"]=s[overall_key]
                    item["overall_variants"]=overall_vv
                    if key=="gate_b_goal_given_control_rate":
                        details=[]
                        if mode!="nobounce_and_average_placement":
                            details.append(["No-bounce goals",s.get("nobounce_goal_given_control_rate"),s.get("nobounce_goal_rate")])
                        details.append(["Well-placed no-bounce goals",s.get("placed_goal_given_control_rate"),s.get("nobounce_placed_goal_rate")])
                        item["details"]=[{"label":l,"value":v,"overall":o} for l,v,o in details if num(v) and num(o)]
                if st=="C" and key=="reset_touch_rate" and num(s.get("reset_touch_given_reset_rate")):
                    item["note"]="Among attempts with a flip reset: %s (informational)" % (
                        ("%.1f%%" % (100*s["reset_touch_given_reset_rate"])) if s.get("reset_attempts",0) else "no flip resets yet")
                exact.append(item)
            if exact:
                gates=exact
                current=[g for g in gates if g["stage"]==stage]

        starts = []
        raw_starts = s.get("start_variants")
        if isinstance(raw_starts, dict):
            total_starts = sum(v["episodes"] for v in raw_starts.values()
                               if isinstance(v,dict) and num(v.get("episodes")))
            for vn, vd in raw_starts.items():
                if not isinstance(vd,dict): continue
                fields = ["episodes","controlled_attempts","gate_a2_rate","controlled_attempt_rate",
                          "chain5_rate","nobounce_goal_rate","chain5_given_control_rate",
                          "nobounce_goal_given_control_rate","placed_goal_given_control_rate",
                          "reset_attempts","reset_touch_rate","reset_touch_given_reset_rate"]
                row = {k:vd.get(k) if num(vd.get(k)) else None for k in fields}
                excluded = vd.get("counted_for_gates") is False
                row.update({"key":str(vn),"name":VARIANT_NAMES.get(vn,str(vn))+(" — practice starts (not counted)" if excluded else ""),
                            "counted_for_gates":not excluded,
                            "share":vd["episodes"]/total_starts if total_starts and num(vd.get("episodes")) else 0})
                starts.append(row)

        walls = []
        raw_walls = s.get("wall_starts")
        if isinstance(raw_walls,dict):
            total_walls = sum(v["episodes"] for v in raw_walls.values()
                              if isinstance(v,dict) and num(v.get("episodes")))
            for wn,wd in raw_walls.items():
                if not isinstance(wd,dict): continue
                fields = ["episodes","controlled_attempts","gate_a1_rate","gate_a2_rate","controlled_attempt_rate",
                          "chain5_rate","nobounce_goal_rate","chain5_given_control_rate",
                          "nobounce_goal_given_control_rate","placed_goal_given_control_rate",
                          "reset_attempts","reset_touch_rate","reset_touch_given_reset_rate"]
                row = {k:wd.get(k) if num(wd.get(k)) else None for k in fields}
                row.update({"key":str(wn),"name":WALL_NAMES.get(wn,str(wn)),"counted_for_gates":True,
                            "share":wd["episodes"]/total_walls if total_walls and num(wd.get("episodes")) else 0})
                walls.append(row)

        all_start_comparisons = []
        if isinstance(s.get("gate_excluded_starts"),list):
            for key,label in [
                ("gate_a1_rate","At least 1 controlled air touch"),
                ("gate_a2_rate","2+ close air touches"),
                ("chain5_given_control_rate","5+ touch air dribble once it has control"),
                ("nobounce_goal_given_control_rate","No-bounce goal once it has control"),
                ("reset_touch_rate","Flip reset followed by a touch"),
            ]:
                if num(s.get(key)) and num(s.get(key+"_all_starts")):
                    all_start_comparisons.append({"label":label,"counted":s[key],"all":s[key+"_all_starts"]})

        legacy = []
        if not gates and idx < 3:
            # Fallback until the new consistency metrics are exported.
            defaults = {"gate_a_air_touches":1.8, "gate_a_chain":1.4, "gate_b_no_bounce_rate":.2,
                        "gate_b_chain":3.0, "min_steps_stage_a":40_000_000,
                        "min_steps_stage_b":120_000_000, "min_steps_stage_c":400_000_000}
            source = self.cached_text(ROOT/"cpp/src/WallFreestyleRewards.h")
            for k in defaults:
                m = re.search(r"\b"+k+r"\s*=\s*([0-9_.]+)", source)
                if m:
                    try: defaults[k] = float(m.group(1).replace("_",""))
                    except ValueError: pass
            for path, v in flatten(cfg):
                if path[-1] in defaults and num(v): defaults[path[-1]] = v
            def pick(*keys):
                for k in keys:
                    if num(s.get(k)): return s[k]
                return None
            def add(label, value, target, unit):
                if value is not None:
                    legacy.append({"label":label,"value":value,"target":target,"unit":unit,"variants":{}})
            if idx == 0:
                add("Air touches per attempt", pick("rolling_air_touches_per_ep","air_touches_per_ep"), defaults["gate_a_air_touches"], "number")
                add("Average air dribble chain", pick("rolling_avg_air_dribble_chain","avg_air_dribble_chain"), defaults["gate_a_chain"], "number")
                add("Training steps", s.get("timesteps"), defaults["min_steps_stage_a"], "steps")
            elif idx == 1:
                add("No-bounce air dribble goal", pick("no_bounce_dribble_goal_rate"), defaults["gate_b_no_bounce_rate"], "percent")
                add("Average air dribble chain", pick("rolling_avg_air_dribble_chain","avg_air_dribble_chain"), defaults["gate_b_chain"], "number")
                add("Steps in this stage", pick("stage_steps"), defaults["min_steps_stage_b"], "steps")
            else:
                add("Flip reset followed by a touch", pick("rolling_reset_followup_rate","flip_reset_followups_per_ep"), .08, "percent")
                add("Goal off an air dribble", pick("rolling_goal_chain_rate"), .06, "percent")
                add("Steps in this stage", pick("stage_steps"), defaults["min_steps_stage_c"], "steps")

        extra = []
        if idx in (1,2) and current:
            letter = "abcd"[idx]
            defaults = {"a":40_000_000,"b":120_000_000,"c":400_000_000}
            minimum = defaults[letter]
            source = self.cached_text(ROOT/"cpp/src/WallFreestyleRewards.h")
            m = re.search(r"\bmin_steps_stage_"+letter+r"\s*=\s*([0-9_]+)",source)
            if m: minimum = int(m.group(1).replace("_",""))
            for path,v in flatten(cfg):
                if path[-1] == "min_steps_stage_"+letter and num(v): minimum=v
            if num(s.get("stage_steps")) and minimum > 0:
                extra.append({"label":"Minimum steps in this stage","value":s["stage_steps"],"target":minimum,"unit":"steps","variants":{}})

        cumulative = None
        try:
            if getattr(self, "cumulative", None) is None:
                self.cumulative = CumulativeEpisodes(DATA, ROOT/"train_freestyle.log")
            cumulative = self.cumulative.refresh()
        except Exception:
            traceback.print_exc()
            errors.append("Could not update the total number of attempts.")
        tick_skip = 8
        for path, v in flatten(cfg):
            if path[-1] == "tick_skip" and num(v) and v > 0:
                tick_skip = v
                break
        simulated_hours = max(0, steps) * tick_skip / 120.0 / 3600.0

        chart = self.history
        if len(chart) > 300:
            last = len(chart)-1
            chart = [chart[round(i*last/299)] for i in range(300)]
        miles = sorted(self.milestones.values(), key=lambda m: (ts(m.get("timestamp")), m.get("step") or 0), reverse=True)
        best = max(getattr(self, "best_chain", 0), s.get("max_air_dribble_chain") if num(s.get("max_air_dribble_chain")) else 0)
        self.best_chain = best

        allow = ["timesteps","steps_per_sec","avg_episode_length_s","air_touches_per_ep","avg_air_dribble_chain",
                 "max_air_dribble_chain","flip_resets_per_ep","flip_reset_followups_per_ep","best_reset_chain",
                 "goals_off_chains_per_m","avg_goal_placement","avg_goal_speed_uu","no_bounce_dribble_goal_rate",
                 "nobounce_goal_rate","rolling_air_touches_per_ep","rolling_avg_air_dribble_chain","total_goals",
                 "multi_resets_2_per_m","multi_resets_3_per_m","multi_resets_4_per_m","arsenal_mustys_per_m",
                 "tko_resets_per_m","best_tko_chain","pogo_chains_per_m","best_pogo_chain","musty_air_per_m",
                 "musty_ground_per_m","latest_checkpoint"]
        public = {k:s[k] for k in allow if k in s and isinstance(s[k], (str,int,float,type(None)))}
        last_data = max(stats_time, log_time if log_time <= now+60 else 0)
        hours = max(0, (now-START)/3600)
        out = {
            "server_time":now, "running":running,
            "stale": bool(running and last_data and now-last_data > 120),
            "data_time":last_data, "steps":steps, "steps_per_sec":speed if running else 0,
            "stage":stage, "stage_idx":idx, "stages":[{"id":"ABCD"[i],"name":n} for i,n in enumerate(STAGES)],
            "starts":starts, "walls":walls, "all_start_comparisons":all_start_comparisons,
            "dodge_air_touch_share":s.get("dodge_air_touch_share") if num(s.get("dodge_air_touch_share")) else None,
            "first_air_dodge_share":s.get("first_air_dodge_share") if num(s.get("first_air_dodge_share")) else None,
            "gates":current, "all_gates":gates, "legacy_gates":legacy, "extra_gates":extra,
            "stats":public, "best_air_dribble":best,
            "goal_speed_kmh":s.get("avg_goal_speed_uu")*.036 if num(s.get("avg_goal_speed_uu")) else None,
            "history":[[p.get(k) for k in HISTORY_KEYS] for p in chart],
            "milestones":[milestone_view(m) for m in miles],
            "reward_terms":{str(k):v for k,v in (s.get("reward_terms") or {}).items() if num(v)} if isinstance(s.get("reward_terms"),dict) else {},
            "totals":{"simulated_hours":simulated_hours, "simulated_days":simulated_hours/24.0,
                      "attempts":cumulative["episodes"] if cumulative else None,
                      "attempts_estimated":cumulative["estimated"] if cumulative else False},
            "spend":{"start":START,"hourly":RATE,"hours":hours,"estimated":hours*RATE},
            "checks": {"passed": s.get("gate_consecutive_checks"), "required": s.get("gate_required_checks")}
                      if num(s.get("gate_consecutive_checks")) and num(s.get("gate_required_checks")) else None,
            "server_cpu_percent":round(100*(time.process_time()-self.cpu_start)/max(.001,now-self.wall_start),3),
            "errors":errors
        }
        payload = json.dumps(out, separators=(",",":"), allow_nan=False).encode()
        comp = gzip.compress(payload, compresslevel=3)
        self.payload, self.compressed = payload, comp

c = Collector()

# Track the best chain across all history records, including restarts.
original_add_history = c.add_history
def add_history_with_best(d):
    v = d.get("max_air_dribble_chain")
    if num(v): c.best_chain = max(getattr(c,"best_chain",0),v)
    original_add_history(d)
c.hist.on_record = add_history_with_best

def loop():
    while True:
        start = time.monotonic()
        try: c.refresh()
        except Exception:
            traceback.print_exc()
        time.sleep(max(.1, 5-(time.monotonic()-start)))

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def do_GET(self):
        path = self.path.split("?",1)[0]
        compressed = "gzip" in self.headers.get("Accept-Encoding","")
        if path in ("/","/index.html"):
            body, zipped, typ = PAGE, PAGE_GZ, "text/html; charset=utf-8"
        elif path == "/api/status":
            body, zipped, typ = c.payload, c.compressed, "application/json; charset=utf-8"
        elif path == "/healthz":
            body, zipped, typ = b"ok", None, "text/plain"
        elif path == "/favicon.ico":
            self.send_response(204); self.send_header("Content-Length","0"); self.end_headers(); return
        else:
            self.send_error(404); return
        use_gz = compressed and zipped is not None
        data = zipped if use_gz else body
        self.send_response(200)
        self.send_header("Content-Type",typ)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Vary","Accept-Encoding")
        if use_gz: self.send_header("Content-Encoding","gzip")
        self.end_headers()
        if self.command != "HEAD":
            try: self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError): pass

    do_HEAD = do_GET
    def log_message(self, *args): pass

class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

if __name__ == "__main__":
    try:
        if os.getpriority(os.PRIO_PROCESS,0) < 19: os.nice(19-os.getpriority(os.PRIO_PROCESS,0))
    except OSError: pass
    PAGE = (HERE/"index.html").read_bytes()
    PAGE_GZ = gzip.compress(PAGE)
    c.refresh()
    threading.Thread(target=loop,daemon=True).start()
    Server(("127.0.0.1",PORT),Handler).serve_forever()
