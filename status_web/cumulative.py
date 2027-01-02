"""Persistent episode totals across all freestyle trainer restarts."""
import json, math, os, re
from pathlib import Path
from datetime import datetime

def valid(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

class CumulativeEpisodes:
    def __init__(self, data, log=None):
        self.data = Path(data)
        self.source = self.data / "freestyle_stats.jsonl"
        self.path = self.data / "cumulative_episodes.json"
        self.log = Path(log) if log else None
        self.state = {"version": 1, "offset": 0, "head": "", "last": None,
                      "estimated": True, "current": None, "restarts": {}, "total_episodes": 0}
        self.restarts = []
        self.log_sig = None
        self.blocked = False
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text())
                if not isinstance(saved, dict) or not isinstance(saved.get("restarts"), dict):
                    raise ValueError("invalid cumulative episode file")
                self.state = saved
            except (OSError, ValueError):
                # Preserve an unreadable ledger rather than silently replacing it.
                self.blocked = True
                raise

    def read_restarts(self):
        if not self.log:
            return
        try:
            st = self.log.stat()
            # Restart markers are uncommon; scan incrementally to avoid rereading the whole log.
            if self.log_sig is None or st.st_size < self.log_sig[0] or st.st_ino != self.log_sig[1]:
                offset = 0
                self.restarts = []
            else:
                offset = self.log_sig[0]
            self.log_sig = (offset, st.st_ino)
            with self.log.open("rb") as f:
                f.seek(offset)
                while True:
                    line = f.readline()
                    if not line or not line.endswith(b"\n"):
                        break
                    offset = f.tell()
                    m = re.search(rb"=====.*restarting from (\d+).*=====", line)
                    if m:
                        self.restarts.append(int(m.group(1)))
            self.log_sig = (offset, st.st_ino)
        except OSError:
            pass

    def new_run(self, d, previous):
        step = int(d["timesteps"])
        ep = int(d["episodes"])
        length = d.get("avg_episode_length_s")
        rate = 15.0 * length if valid(length) and length > 0 else 48.0
        estimated_start = max(0, step - int(round(ep * rate)))
        start = estimated_start
        explicit = d.get("training_start_step")
        if valid(explicit):
            start = int(explicit)
        else:
            candidates = []
            for x in self.restarts:
                if x <= step and (previous is None or x >= previous["last_step"] - 50_000_000):
                    if abs(x - estimated_start) <= max(3_000_000, (step - estimated_start) * .6):
                        candidates.append(x)
            if candidates:
                start = min(candidates, key=lambda x: abs(x - estimated_start))
            elif previous is None and estimated_start < 2_000_000:
                start = 0

        if previous is not None:
            # Estimate episodes completed after the previous process's last stats write.
            gap = start - previous["last_step"]
            prev_rate = previous.get("steps_per_episode") or rate
            if 0 < gap <= 30_000_000:
                previous["estimated_tail_episodes"] = int(round(gap / prev_rate))
                self.state["estimated"] = True

        key = str(start)
        suffix = 2
        while key in self.state["restarts"]:
            key = "%d-%d" % (start, suffix)
            suffix += 1
        run = {"start_step": start, "first_seen": d.get("timestamp"), "last_step": step,
               "episodes": ep, "estimated_tail_episodes": 0,
               "steps_per_episode": rate, "session": d.get("training_session")}
        self.state["restarts"][key] = run
        self.state["current"] = key

    def add(self, d):
        if not isinstance(d, dict) or not valid(d.get("timesteps")) or not valid(d.get("episodes")):
            return
        step, ep = int(d["timesteps"]), int(d["episodes"])
        if step < 0 or ep < 0:
            return
        ident = [d.get("timestamp"), step, ep, d.get("training_session")]
        if ident == self.state.get("last"):
            return
        current = self.state.get("current")
        prev = self.state["restarts"].get(current) if current is not None else None
        session = d.get("training_session")
        restarted = prev is not None and (
            ep < prev["episodes"] or step < prev["last_step"] or
            (session is not None and session != prev.get("session")))
        if prev is None or restarted:
            self.new_run(d, prev)
        else:
            prev["episodes"] = ep
            prev["last_step"] = step
            elapsed = step - prev["start_step"]
            if ep > 0 and elapsed > 0:
                prev["steps_per_episode"] = elapsed / ep
            elif valid(d.get("avg_episode_length_s")) and d["avg_episode_length_s"] > 0:
                prev["steps_per_episode"] = 15.0 * d["avg_episode_length_s"]
        self.state["last"] = ident

    def refresh(self):
        if self.blocked:
            raise RuntimeError("Cannot read cumulative episode file")
        dirty = not self.path.exists()
        initial = dirty
        try:
            with self.source.open("rb") as f:
                st = os.fstat(f.fileno())
                head_data = f.read(128)
                old_head = self.state.get("head", "").encode("latin-1")
                offset = int(self.state.get("offset", 0))
                changed = (st.st_size < offset or
                           (old_head and head_data[:len(old_head)] != old_head[:len(head_data)]))
                if changed:
                    offset = 0
                if changed or st.st_size > offset:
                    self.read_restarts()
                f.seek(offset)
                last = self.state.get("last")
                replay_until = self.state.get("replay_until")
                if changed and last:
                    replay_until = last[0]
                while True:
                    line = f.readline()
                    if not line or not line.endswith(b"\n"):
                        break
                    offset = f.tell()
                    dirty = True
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if replay_until and isinstance(d, dict):
                        t = d.get("timestamp")
                        if isinstance(t, str) and t <= replay_until:
                            continue
                    self.add(d)
                self.state.pop("replay_until", None)
                self.state["offset"] = offset
                if head_data:
                    f.seek(0)
                    new_head = f.read(min(128, offset))
                    # latin-1 preserves arbitrary bytes.
                    self.state["head"] = new_head.decode("latin-1")
        except FileNotFoundError:
            pass

        total = sum(int(r["episodes"]) + int(r.get("estimated_tail_episodes", 0))
                    for r in self.state["restarts"].values())
        self.state["total_episodes"] = total
        if dirty and self.data.exists():
            tmp = self.path.with_name(self.path.name + ".tmp")
            with tmp.open("w") as f:
                json.dump(self.state, f, indent=2)
                f.write("\n")
            tmp.replace(self.path)
        return {"episodes": total if self.state["restarts"] else None,
                "estimated": bool(self.state.get("estimated", True)),
                "restarts": max(0, len(self.state["restarts"]) - 1)}
