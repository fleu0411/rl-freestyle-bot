"""Simulate kickoffs in RocketSim: scripted speed flip vs plain boost + front flip.

Usage: python scripts/kickoff_sim.py [collision_meshes_dir]
Meshes are read from a local folder and are never written into the repo.
"""
import math, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rlbot_bot"))
import RocketSim as rs
from scripted_kickoff import SpeedflipKickoff, KickoffObs, Controls, SPAWNS

MESH = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RS_COLLISION_MESHES", "collision_meshes")
rs.init(MESH)

# Best plain kickoff found by sweeping the front-flip time (boost + steer at ball + front flip).
PLAIN_FLIP_AT = {"diag": 0.9, "off": 1.1, "back": 0.5}

def v3(v): return (v.x, v.y, v.z)

def obs_from(car, ball, team, frame):
    s = car.get_state(); b = ball.get_state(); m = s.rot_mat
    return KickoffObs(v3(b.pos), v3(b.vel), v3(s.pos), v3(s.vel), v3(m.forward), v3(m.up), v3(m.right),
                      s.is_on_ground, team, "kickoff", frame)

def setup(spawn, team, opponent=False):
    a = rs.Arena(rs.GameMode.SOCCAR)
    car = a.add_car(rs.Team.BLUE if team == 0 else rs.Team.ORANGE)
    opp = None
    if opponent:
        opp = a.add_car(rs.Team.ORANGE if team == 0 else rs.Team.BLUE)
    a.reset_kickoff(0)
    sx, sy = SPAWNS[spawn]
    st = car.get_state()
    if team == 0:
        st.pos = rs.Vec(sx, sy, 17.0)
        yaw = (math.pi / 4 if sx < 0 else 3 * math.pi / 4) if spawn.startswith("diag") else math.pi / 2
    else:
        st.pos = rs.Vec(-sx, -sy, 17.0)
        yaw = (math.pi / 4 + math.pi if sx < 0 else 3 * math.pi / 4 - math.pi) if spawn.startswith("diag") else -math.pi / 2
    st.rot_mat = rs.Angle(yaw, 0, 0).as_rot_mat()
    st.boost = 33.333
    car.set_state(st)
    if opp is not None:
        # opponent mirrored spawn, parked (does nothing)
        os_ = opp.get_state()
        os_.pos = rs.Vec(-st.pos.x, -st.pos.y, 17.0)
        opp.set_state(os_)
    bs = a.ball.get_state(); bs.pos = rs.Vec(0, 0, 93.15); bs.vel = rs.Vec(0, 0, 0); a.ball.set_state(bs)
    return a, car

def apply(car, c):
    x = rs.CarControls()
    x.throttle = c.throttle; x.steer = c.steer; x.pitch = c.pitch; x.yaw = c.yaw; x.roll = c.roll
    x.jump = c.jump; x.boost = c.boost; x.handbrake = c.handbrake
    car.set_controls(x)

def plain_controls(t, spawn, car, ball, team):
    c = Controls()
    sgn = -1 if team == 1 else 1
    s = car.get_state(); b = ball.get_state()
    fx, fy = sgn * s.rot_mat.forward.x, sgn * s.rot_mat.forward.y
    err = math.atan2(sgn * b.pos.y - sgn * s.pos.y, sgn * b.pos.x - sgn * s.pos.x) - math.atan2(fy, fx)
    err = (err + math.pi) % (2 * math.pi) - math.pi
    c.steer = max(-1.0, min(1.0, 3.0 * err))
    jt = PLAIN_FLIP_AT["diag" if spawn.startswith("diag") else "off" if spawn.startswith("off") else "back"]
    if jt <= t < jt + 0.05:
        c.jump = True
    elif jt + 0.075 <= t < jt + 0.075 + 1 / 120:
        c.jump = True; c.pitch = -1.0
    return c

def run(spawn, team=0, mode="script", params=None, max_t=4.5, trace=False):
    a, car = setup(spawn, team)
    ko = SpeedflipKickoff(params)
    hit = {"t": None}
    tick = [0]
    def cb(*args, **kwargs):
        if hit["t"] is None:
            hit["t"] = (tick[0] + 1) / 120.0
    a.set_ball_touch_callback(cb)
    land_up = None; was_air = False; release = None; release_reason = ""
    max_speed = 0.0
    for i in range(int(max_t * 120)):
        tick[0] = i
        if mode == "script":
            c = ko.step(obs_from(car, a.ball, team, i))
            if c is None:
                if release is None:
                    release = i / 120.0; release_reason = ko.reason
                c = plain_controls(-10, spawn, car, a.ball, team)  # after release: boost + steer at ball
        else:
            c = plain_controls(i / 120.0, spawn, car, a.ball, team)
        apply(car, c)
        a.step(1)
        st = car.get_state()
        max_speed = max(max_speed, math.hypot(st.vel.x, st.vel.y, st.vel.z))
        if not st.is_on_ground:
            was_air = True
        elif was_air and land_up is None:
            land_up = st.rot_mat.up.z
        if trace and i % 12 == 0:
            print(f"  t={i/120:.2f} pos=({st.pos.x:.0f},{st.pos.y:.0f},{st.pos.z:.0f}) spd={math.hypot(st.vel.x, st.vel.y):.0f} up={st.rot_mat.up.z:.2f} ground={st.is_on_ground}")
        if hit["t"] is not None:
            b = a.ball.get_state()
            sgn = -1 if team == 1 else 1
            return dict(t=hit["t"], land_up=land_up, ball_vel=(sgn * b.vel.x, sgn * b.vel.y), release=release,
                        reason=release_reason, max_speed=max_speed, up_at_touch=st.rot_mat.up.z)
    return dict(t=None, land_up=land_up, release=release, reason=release_reason, max_speed=max_speed)

if __name__ == "__main__":
    print(f"{'spawn':10} {'team':4} {'speedflip':>9} {'plain':>7} {'gain':>6}  land_up  ball_vel_after (x,y blue frame)  release")
    for spawn in SPAWNS:
        for team in (0, 1):
            r = run(spawn, team, "script")
            p = run(spawn, team, "plain")
            f = lambda v: "miss" if v is None else f"{v:.3f}"
            gain = "" if r["t"] is None or p["t"] is None else f"{p['t'] - r['t']:+.3f}"
            bv = r.get("ball_vel")
            bvs = "" if bv is None else f"({bv[0]:.0f}, {bv[1]:.0f})"
            lu = r["land_up"]
            print(f"{spawn:10} {team:4} {f(r['t']):>9} {f(p['t']):>7} {gain:>6}  {0 if lu is None else lu:.2f}     {bvs:20} {r['release']} {r['reason']}")
