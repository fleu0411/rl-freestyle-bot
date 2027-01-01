import copy
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

import kit_runtime as rt
from scripts import update
from src import event_bus
from src.config import load_config
from src.env_builder import build_rlgym_env
from src.metrics import FreestyleMetricsLogger

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def clear_events():
    event_bus.consume()
    yield
    event_bus.consume()


def old_config():
    cfg = load_config()
    text = (ROOT / "config.yaml").read_text(encoding="utf-8")
    lines = []
    for line in text.splitlines(keepends=True):
        if line.startswith("wall_takeoff_detection:"):
            break
        if line.startswith("  wall_takeoff_air_touch:") or line.startswith("  empty_wall_jump:") or line.startswith("config_version:"):
            continue
        if line.startswith("  wall_takeoff:"):
            line = "  wall_takeoff: 1.60              # Popping ball off wall and jumping after it cleanly\n"
        lines.append(line)
    return "".join(lines)


def test_merge_preserves_user_edits_and_migrates_old_default():
    new = (ROOT / "config.yaml").read_text(encoding="utf-8")
    old = old_config()
    old = "\n".join(
        "  n_proc: 7  # my setting" if l.startswith("  n_proc:") else l
        for l in old.splitlines()
    ) + "\n"
    merged = update.merge_config(old, new)
    data = yaml.safe_load(merged)
    assert data["ppo"]["n_proc"] == 7
    assert "# my setting" in merged
    assert data["rewards"]["wall_takeoff"] == 0.60
    assert data["rewards"]["wall_takeoff_air_touch"] == 1.20
    assert data["rewards"]["empty_wall_jump"] == load_config()["rewards"]["empty_wall_jump"]
    assert data["wall_takeoff_detection"] == load_config()["wall_takeoff_detection"]
    assert update.merge_config(merged, new) == merged

    custom = old.replace("wall_takeoff: 1.60", "wall_takeoff: 0.90")
    assert yaml.safe_load(update.merge_config(custom, new))["rewards"]["wall_takeoff"] == 0.90

    flow = yaml.safe_load(old)
    inline = yaml.safe_dump(flow, default_flow_style=True)
    assert yaml.safe_load(update.merge_config(inline, new))["ppo"]["n_proc"] == 7


def make_archive(path, changed_requirements=False):
    with zipfile.ZipFile(path, "w") as z:
        for name in ["train.py", "config.yaml", "kit_runtime.py", "requirements.txt"]:
            content = (ROOT / name).read_bytes()
            if changed_requirements and name == "requirements.txt":
                content += b"\n# changed\n"
            z.writestr("rl-freestyle-bot/" + name, content)
        for folder in ["checkpoints", "collision_meshes", ".venv", "data", "logs"]:
            z.writestr(f"rl-freestyle-bot/{folder}/keep.txt", "should not overwrite")


def test_silent_update_preserves_local_data(tmp_path):
    root = tmp_path / "kit with spaces"
    root.mkdir()
    (root / "config.yaml").write_text(old_config(), encoding="utf-8")
    (root / "train.py").write_text("old code", encoding="utf-8")
    (root / "requirements.txt").write_bytes((ROOT / "requirements.txt").read_bytes())
    preserved = {}
    for folder in ["checkpoints", "collision_meshes", ".venv", "data", "logs"]:
        p = root / folder / "keep.txt"
        p.parent.mkdir()
        p.write_text("original " + folder)
        preserved[p] = p.read_text()
    archive = tmp_path / "release.zip"
    make_archive(archive)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "update.py"), "--yes", "--root", str(root),
         "--archive", str(archive), "--version", "v" + (ROOT / "VERSION").read_text().strip()],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (root / "train.py").read_bytes() == (ROOT / "train.py").read_bytes()
    for p, content in preserved.items():
        assert p.read_text() == content
    assert "Dependencies unchanged" in result.stdout
    assert load_config(root / "config.yaml")["config_version"] == "1.0.1"

    make_archive(archive, changed_requirements=True)
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    source = update.extract(archive.read_bytes(), extracted)
    assert update.install(root, source, "v" + (ROOT / "VERSION").read_text().strip(), log=lambda _: None) is True


def test_update_rejects_unsafe_archive(tmp_path):
    import io
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("../outside.txt", "bad")
    with pytest.raises(RuntimeError, match="Unsafe"):
        update.extract(b.getvalue(), tmp_path)


def test_stop_only_this_kits_training(tmp_path):
    mine = tmp_path / "mine"
    other = tmp_path / "other"
    for d in (mine, other):
        d.mkdir()
        (d / "train.py").write_text("import time\ntime.sleep(60)\n")
    a = subprocess.Popen([sys.executable, str(mine / "train.py")], cwd=str(mine))
    b = subprocess.Popen([sys.executable, str(other / "train.py")], cwd=str(other))
    try:
        assert a.pid in {p["pid"] for p in rt.kit_processes(mine)}
        rt.stop_training(mine, log=lambda _: None)
        a.wait(timeout=5)
        assert b.poll() is None
    finally:
        for p in (a, b):
            if p.poll() is None:
                p.kill()
            p.wait()


def test_games_counted_once_and_saved_across_resume(tmp_path):
    cfg = copy.deepcopy(load_config())
    data = tmp_path / "data"
    ckpt = tmp_path / "checkpoints"
    env = build_rlgym_env(cfg, forced_stage=3, use_mock_sim=True)
    try:
        obs = env.reset()
        logger = FreestyleMetricsLogger(cfg, data, ckpt)
        reward = env.rlgym_env.reward_fn
        shared = env.rlgym_env.shared_info
        agents = list(env.rlgym_env.state.cars)
        collected = []
        for stage, scenario, goal in [(1, "kickoff", True), (2, "wall_under_ball", False), (4, "kickoff", False)]:
            shared["curriculum_stage"] = stage
            shared["scenario"] = scenario
            state = env.rlgym_env.state
            reward.get_rewards(agents, state, {a: goal for a in agents}, {a: not goal for a in agents}, shared)
            # Repeated delivery of the same terminal state must not count another game.
            reward.get_rewards(agents, state, {a: goal for a in agents}, {a: not goal for a in agents}, shared)
            env.reset()
            collected.append(logger.collect_metrics(env.rlgym_env.state))
            reward = env.rlgym_env.reward_fn
            shared = env.rlgym_env.shared_info
        logger.report_metrics(collected, None, 3)
        saved = json.loads((data / "training_stats.json").read_text())
        assert saved["games_played"] == 3
        assert saved["games"]["games_1v1"] == 2
        assert saved["games"]["games_drills"] == 1
        assert saved["games"]["games_stage_1"] == 1
        assert saved["games"]["games_stage_2"] == 1
        assert saved["games"]["games_stage_4"] == 1
        assert saved["games"]["games_wall_under_ball"] == 1

        resumed = FreestyleMetricsLogger(cfg, data, ckpt)
        event_bus.publish_game({"scenario": "air_dribble_setup", "curriculum_stage": 3}, False)
        resumed.report_metrics([resumed.collect_metrics(env.rlgym_env.state)], None, 4)
        again = json.loads((data / "training_stats.json").read_text())
        assert again["games_played"] == 4
        assert again["games"]["games_drills"] == 2

    finally:
        env.close()


def test_worker_initialization_fits_datagram_limit(tmp_path):
    import functools
    import pickle
    from train import _env_factory

    cfg = load_config()
    logger = FreestyleMetricsLogger(cfg, tmp_path / "data", tmp_path / "checkpoints")
    factory = functools.partial(_env_factory, str(ROOT / "config.yaml"), None, True)
    data = pickle.dumps(("initialization_data", factory, logger.collect_metrics))
    assert len(data) < 4096
    _, _, collector = pickle.loads(data)
    env = build_rlgym_env(cfg, forced_stage=1, use_mock_sim=True)
    try:
        event_bus.consume()
        event_bus.publish_game({"scenario": "kickoff", "curriculum_stage": 1}, False)
        values = collector(env.rlgym_env.state)
        assert len(values) > 0
    finally:
        env.close()
