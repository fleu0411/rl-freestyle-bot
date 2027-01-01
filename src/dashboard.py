"""Zero-dependency local live web dashboard for RL Freestyle Bot training."""
from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RL Freestyle Bot — Live Training Dashboard</title>
<style>
  :root { --bg:#0b0f17; --card:#131a26; --border:#233047; --text:#e6edf7; --muted:#8ea1bd; --accent:#38bdf8; --green:#34d399; --purple:#a78bfa; --amber:#fbbf24; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); padding:24px; }
  .wrap { max-width:1180px; margin:0 auto; }
  header { display:flex; justify-content:space-between; align-items:center; margin-bottom:20px; flex-wrap:wrap; gap:12px; }
  h1 { margin:0; font-size:22px; }
  .pill { padding:6px 12px; border-radius:999px; font-size:13px; font-weight:600; background:rgba(56,189,248,0.14); color:var(--accent); border:1px solid rgba(56,189,248,0.35); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .label { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:0.6px; }
  .val { font-size:26px; font-weight:700; margin-top:6px; }
  .sub { color:var(--muted); font-size:12px; margin-top:4px; }
  .row2 { display:grid; grid-template-columns:1.4fr 1fr; gap:14px; margin-bottom:18px; }
  @media (max-width:860px) { .row2 { grid-template-columns:1fr; } }
  table { width:100%; border-collapse:collapse; margin-top:8px; font-size:13px; }
  th, td { text-align:left; padding:8px 6px; border-bottom:1px solid var(--border); }
  th { color:var(--muted); font-weight:600; }
  svg { width:100%; height:180px; display:block; margin-top:8px; }
  .mech-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; margin-top:10px; }
  .mech { background:#0f1520; border:1px solid var(--border); border-radius:8px; padding:10px; }
  .mech .v { font-size:20px; font-weight:700; color:var(--purple); margin-top:4px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>RL Freestyle Bot — Live Training Dashboard</h1>
      <div class="sub" id="stageText">Waiting for training data...</div>
    </div>
    <div class="pill" id="statusPill">Connecting...</div>
  </header>
  <div class="grid">
    <div class="card"><div class="label">Total Steps</div><div class="val" id="steps">0</div><div class="sub" id="ckpt">Checkpoint: -</div></div>
    <div class="card"><div class="label">Speed (SPS)</div><div class="val" id="sps" style="color:var(--green)">0</div><div class="sub" id="elapsed">Running: 0m</div></div>
    <div class="card"><div class="label">In-Game Hours Sim</div><div class="val" id="hours" style="color:var(--accent)">0.0 h</div><div class="sub" id="ballh">Avg Ball Height: 0 uu</div></div>
    <div class="card"><div class="label">Average Reward</div><div class="val" id="reward" style="color:var(--amber)">0.00</div><div class="sub" id="speed">Avg Car Speed: 0 uu/s</div></div>
  </div>
  <div class="card" style="margin-bottom:18px;">
    <div class="label">Mechanic Counters (Saved Totals / Last Iteration)</div>
    <div class="mech-grid">
      <div class="mech"><div class="label">Flip Resets</div><div class="v" id="mResets">0</div></div>
      <div class="mech"><div class="label">Air Touches</div><div class="v" id="mAir">0</div></div>
      <div class="mech"><div class="label">Wall Takeoffs</div><div class="v" id="mWall">0</div></div>
      <div class="mech"><div class="label">Dashes</div><div class="v" id="mDash">0</div></div>
      <div class="mech"><div class="label">Goals</div><div class="v" id="mGoals" style="color:var(--green)">0</div></div>
    </div>
  </div>
  <div class="card" style="margin-bottom:18px;">
    <div class="label">Games Played (Completed Training Episodes)</div>
    <div class="mech-grid">
      <div class="mech"><div class="label">Total Games</div><div class="v" id="gTotal">0</div></div>
      <div class="mech"><div class="label">1v1 Kickoff Games</div><div class="v" id="gMatches">0</div></div>
      <div class="mech"><div class="label">Drills</div><div class="v" id="gDrills">0</div></div>
      <div class="mech"><div class="label">Goals / Game</div><div class="v" id="gGoals">0.00</div></div>
    </div>
    <div class="sub" id="gStages" style="margin-top:10px"></div>
    <div class="sub" id="gScenarios"></div>
  </div>
  <div class="card" style="margin-bottom:18px;">
    <div class="label">Movement &amp; Additional Mechanics (Saved Totals)</div>
    <div class="sub" id="extraStats">-</div>
  </div>
  <div class="row2">
    <div class="card"><div class="label">Steps/Sec Trend</div><svg id="chart" viewBox="0 0 600 180" preserveAspectRatio="none"></svg></div>
    <div class="card"><div class="label">Self-Play Checkpoint League (ELO)</div><table><thead><tr><th>Checkpoint</th><th>ELO</th><th>W-L-D</th></tr></thead><tbody id="eloBody"><tr><td colspan="3" style="color:var(--muted)">Run League Eval after saving 2+ checkpoints.</td></tr></tbody></table></div>
  </div>
</div>
<script>
function fmtNum(n) { return Number(n || 0).toLocaleString(); }
function fmtDur(s) { s = Math.floor(s || 0); var h = Math.floor(s/3600), m = Math.floor((s%3600)/60), sec = s%60; return h > 0 ? (h + 'h ' + m + 'm') : (m + 'm ' + sec + 's'); }
function drawChart(history) {
  var svg = document.getElementById('chart');
  if (!history || history.length < 2) { svg.innerHTML = '<text x="16" y="95" fill="#8ea1bd" font-size="13">Collecting training points...</text>'; return; }
  var vals = history.map(function(p){ return Number(p.sps || 0); });
  var min = Math.min.apply(null, vals), max = Math.max.apply(null, vals.concat([min + 1]));
  var pts = vals.map(function(v, i){ var x = (i/(vals.length-1))*580+10; var y = 165-((v-min)/(max-min))*145; return x.toFixed(1)+','+y.toFixed(1); }).join(' ');
  svg.innerHTML = '<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="'+pts+'" />' +
    '<text x="10" y="16" fill="#8ea1bd" font-size="11">Max SPS: '+fmtNum(Math.round(max))+'</text>' +
    '<text x="10" y="176" fill="#8ea1bd" font-size="11">Min SPS: '+fmtNum(Math.round(min))+'</text>';
}
async function poll() {
  try {
    var res = await fetch('/api/stats');
    var d = await res.json();
    var s = d.stats || {};
    document.getElementById('statusPill').textContent = s.status === 'running' ? 'Training Active' : 'Idle / Waiting';
    document.getElementById('stageText').textContent = s.curriculum_label || 'Waiting for first training iteration...';
    document.getElementById('steps').textContent = fmtNum(s.cumulative_timesteps);
    document.getElementById('sps').textContent = fmtNum(Math.round(s.sps || 0));
    document.getElementById('hours').textContent = Number(s.ingame_hours || 0).toFixed(1) + ' h';
    document.getElementById('elapsed').textContent = 'Running: ' + fmtDur(s.elapsed_seconds);
    document.getElementById('reward').textContent = Number(s.avg_reward || 0).toFixed(3);
    document.getElementById('speed').textContent = 'Avg Car Speed: ' + fmtNum(Math.round(s.avg_car_speed || 0)) + ' uu/s';
    document.getElementById('ballh').textContent = 'Avg Ball Height: ' + fmtNum(Math.round(s.avg_ball_height || 0)) + ' uu';
    document.getElementById('ckpt').textContent = 'Checkpoint: ' + (s.latest_checkpoint || 'None yet');
    var tot = s.totals || {}, rec = s.recent || {};
    document.getElementById('mResets').textContent = fmtNum(tot.flip_resets) + ' (+' + (rec.flip_resets || 0) + ')';
    document.getElementById('mAir').textContent = fmtNum(tot.air_touches) + ' (+' + (rec.air_touches || 0) + ')';
    document.getElementById('mWall').textContent = fmtNum(tot.wall_takeoffs) + ' (+' + (rec.wall_takeoffs || 0) + ')';
    document.getElementById('mDash').textContent = fmtNum(tot.dashes) + ' (+' + (rec.dashes || 0) + ')';
    document.getElementById('mGoals').textContent = fmtNum(tot.goals) + ' (+' + (rec.goals || 0) + ')';
    var g = s.games || {}, ex = s.extra_totals || {};
    document.getElementById('gTotal').textContent = fmtNum(s.games_played);
    document.getElementById('gMatches').textContent = fmtNum(g.games_1v1);
    document.getElementById('gDrills').textContent = fmtNum(g.games_drills);
    document.getElementById('gGoals').textContent = Number(s.goals_per_game || 0).toFixed(2);
    document.getElementById('gStages').textContent = [1,2,3,4].map(function(i){return 'Stage '+i+': '+fmtNum(g['games_stage_'+i]);}).join('  |  ');
    document.getElementById('gScenarios').textContent = [['kickoff','Kickoff'],['ground_dribble_recovery','Ground & recovery'],['wall_roll_setup','Ball up wall'],['wall_under_ball','Car on wall'],['air_dribble_setup','Air dribble'],['high_aerial_reset','High aerial reset']].map(function(x){return x[1]+': '+fmtNum(g['games_'+x[0]]);}).join('  |  ');
    document.getElementById('extraStats').textContent = [['wave_dash','Wave dashes'],['zap_dash','Zap dashes'],['wall_dash','Wall dashes'],['chain_dash','Chain dash bonuses'],['half_flip','Half-flips'],['wall_takeoff_air_touch','Takeoff follow-up touches'],['empty_wall_jump','Empty wall jumps'],['musty','Mustys'],['maktuf','Maktufs'],['arsenal','Arsenal resets'],['combo_dribble_reset','Dribble-to-reset combos'],['combo_takeoff_dribble','Takeoff-to-dribble combos'],['combo_takeoff_chain','Takeoff full-chain combos']].map(function(x){return x[1]+': '+fmtNum(ex[x[0]]);}).join('  |  ');
    drawChart(s.history || []);
    var elo = d.elo || {}; var rows = elo.ratings || [];
    var tbody = document.getElementById('eloBody');
    if (rows.length > 0) {
      tbody.innerHTML = rows.slice(0, 8).map(function(r){ return '<tr><td>'+r.name+'</td><td style="color:var(--green);font-weight:700">'+Math.round(r.elo)+'</td><td>'+r.wins+'-'+r.losses+'-'+r.draws+'</td></tr>'; }).join('');
    }
  } catch (e) {}
}
poll();
setInterval(poll, 2000);
</script>
</body>
</html>
"""


def start_dashboard_server(
    data_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
) -> Optional[ThreadingHTTPServer]:
    """Start the local dashboard HTTP server in a daemon thread."""
    stats_file = Path(data_dir) / "training_stats.json"
    elo_file = Path(data_dir) / "league_elo.json"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/api/stats":
                stats = {}
                elo = {}
                if stats_file.exists():
                    try:
                        stats = json.loads(stats_file.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                if elo_file.exists():
                    try:
                        elo = json.loads(elo_file.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                body = json.dumps({"stats": stats, "elo": elo}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError:
        return None

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://{host}:{port}"
    print(f"Live dashboard running at {url}")
    if open_browser:
        webbrowser.open(url)
    return server
