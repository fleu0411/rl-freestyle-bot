# Wall Freestyle Bot status website

Status dashboard using only the Python standard library. It persists cumulative attempts in data_freestyle/cumulative_episodes.json.
Start on the training rental with:

    python3 /root/rl-freestyle-bot/status_web/watchdog.py --start

- tmux `statusweb`: HTTP server on localhost port 8765; refreshes cached data every 5 seconds.
- tmux `statusweb_tunnel`: Cloudflare quick tunnel using `tools/cloudflared`.
- tmux `statusweb_watchdog`: restarts either service if it exits.
- Current public URL: `/root/rl-freestyle-bot/status_url.txt`. The URL changes whenever the tunnel restarts.
- Logs: `/root/rl-freestyle-bot/tools/status_web_runtime/`.
- All three services run at low CPU priority (nice 19).

Stop only the dashboard by stopping `statusweb_watchdog` first, then `statusweb` and `statusweb_tunnel`.
