"""Compare the Python wall-setup controller with a trace from test_wall_all_walls."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlbot_bot.scripted_wall_setup import WallSetupController


def main(path):
    ctl = WallSetupController()
    mismatches = 0
    rows = 0
    for rows, line in enumerate(Path(path).read_text().splitlines(), 1):
        v = [float(x) for x in line.split()]
        if len(v) != 35:
            raise ValueError(f"Invalid trace row {rows}: {len(v)} values")
        vectors = [tuple(v[i:i + 3]) for i in range(0, 21, 3)]
        on_ground, boost, team, reset = v[21:25]
        if reset:
            ctl.reset()
        out = ctl.step(*vectors, on_ground=bool(on_ground), team=int(team), boost=boost)
        expected = v[25:]
        controls = [0.0] * 8
        if out is not None:
            controls = [float(getattr(out, k)) for k in
                        ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")]
        actual = [float(out is not None), float(ctl.state)] + controls
        if any(abs(a - b) > 2e-3 for a, b in zip(actual, expected)):
            mismatches += 1
            if mismatches <= 10:
                print(f"Row {rows}: python={actual}, cpp={expected}")
    print(f"Scripted setup parity: {rows} steps, {mismatches} mismatches")
    return 1 if mismatches or not rows else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: test_scripted_wall_parity.py TRACE")
    raise SystemExit(main(sys.argv[1]))
