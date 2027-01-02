#!/usr/bin/env python3
"""Keep the status server and its public tunnel alive. Never controls training."""
import os, sys, time, re, fcntl, subprocess, shlex, json, urllib.request, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("STATUS_ROOT", HERE.parent))
RUN = ROOT / "tools" / "status_web_runtime"
PORT = int(os.environ.get("STATUS_PORT", "8765"))
URL_FILE = ROOT / "status_url.txt"
CLOUDFLARED = ROOT / "tools" / "cloudflared"
SERVER = "statusweb"
TUNNEL = "statusweb_tunnel"
WATCHDOG = "statusweb_watchdog"

def tmux(*args):
    return subprocess.run(["tmux", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)

def exists(name):
    return tmux("has-session", "-t", "=" + name).returncode == 0

def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), msg, flush=True)

def atomic(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)

def start(name, args, logfile):
    cmd = "exec " + shlex.join(["nice", "-n", "19", *map(str,args)]) + " > " + shlex.quote(str(logfile)) + " 2>&1"
    r = tmux("new-session", "-d", "-s", name, "-c", str(ROOT), cmd)
    if r.returncode: raise RuntimeError(r.stderr.strip())
    log("Started " + name)

def healthy():
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/healthz" % PORT, timeout=4) as r:
            return r.status == 200
    except Exception:
        return False

def sync_url():
    url = ""
    if exists(TUNNEL):
        try:
            with (RUN/"tunnel.log").open("rb") as f:
                # The quick-tunnel URL is printed near the beginning of the log.
                text = f.read(131072).decode(errors="replace")
            m = re.search(r"https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com", text)
            if m: url = m.group(0)
        except FileNotFoundError:
            pass
    value = url + "\n" if url else ""
    old = URL_FILE.read_text() if URL_FILE.exists() else None
    if old != value:
        atomic(URL_FILE, value)
        log("Public URL: " + (url or "(tunnel unavailable)"))
    return url

class Watchdog:
    def __init__(self):
        self.server_started = time.time()
        self.tunnel_started = time.time()
        self.failures = 0

    def start_server(self):
        start(SERVER, [sys.executable, "-u", HERE/"server.py"], RUN/"server.log")
        self.server_started = time.time()
        self.failures = 0

    def start_tunnel(self):
        p = RUN/"tunnel.log"
        if p.exists():
            try:
                size = p.stat().st_size
                with p.open("rb") as f:
                    f.seek(max(0,size-131072))
                    (RUN/"tunnel.previous.log").write_bytes(f.read())
            except OSError: pass
        p.write_text("")
        atomic(URL_FILE, "")
        start(TUNNEL, ["/usr/bin/env","GOMAXPROCS=1",CLOUDFLARED,"tunnel","--no-autoupdate",
                       "--metrics","127.0.0.1:8766","--url","http://localhost:%d"%PORT], p)
        self.tunnel_started = time.time()

    def check(self):
        now = time.time()
        if not exists(SERVER):
            self.start_server()
        elif now-self.server_started > 30:
            if healthy():
                self.failures = 0
            else:
                self.failures += 1
                log("Status server health check failed (%d/3)" % self.failures)
                if self.failures >= 3:
                    tmux("kill-session","-t","="+SERVER)
                    self.start_server()

        if not exists(TUNNEL):
            self.start_tunnel()
        else:
            url = sync_url()
            # Restart a tunnel that never obtains an address.
            if not url and now-self.tunnel_started > 180:
                log("Tunnel did not publish a URL; restarting")
                tmux("kill-session","-t","="+TUNNEL)
                self.start_tunnel()
            else:
                # Limit tunnel log growth by copy-truncating only after preserving the startup URL.
                p = RUN/"tunnel.log"
                if p.exists() and p.stat().st_size > 5_000_000 and url:
                    with p.open("rb") as f:
                        f.seek(-65536,2)
                        tail=f.read()
                    with p.open("r+b") as f:
                        f.truncate(0)
                        f.write((url+"\n").encode()+tail)
        return sync_url()

def main():
    RUN.mkdir(parents=True,exist_ok=True)
    try:
        pr=os.getpriority(os.PRIO_PROCESS,0)
        if pr<19: os.nice(19-pr)
    except OSError: pass
    if "--start" in sys.argv:
        if not exists(WATCHDOG):
            start(WATCHDOG,[sys.executable,"-u",HERE/"watchdog.py"],RUN/"watchdog.log")
        return
    lock=(RUN/"watchdog.lock").open("w")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        return
    w=Watchdog()
    while True:
        try:
            url=w.check()
        except Exception:
            traceback.print_exc()
            url=""
        # Poll more frequently only while waiting for the initial tunnel address.
        time.sleep(10 if url else 2)

if __name__=="__main__":
    main()
