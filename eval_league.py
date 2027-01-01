"""
Self-Play Checkpoint League Evaluator & ELO Tracker.
Pits the latest checkpoint against past checkpoints in headless RocketSim 1v1 matches
and saves ELO ratings to data/league_elo.json (displayed on the live dashboard).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.checkpoint_utils import CheckpointInfo, PolicyRunner, list_checkpoints
from src.config import load_config, resolve_project_path
from src.env_builder import build_rlgym_env


def _expected_score(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + math.pow(10.0, (elo_b - elo_a) / 400.0))


def _update_elo(elo_a: float, elo_b: float, score_a: float, k: float = 24.0) -> Tuple[float, float]:
    exp_a = _expected_score(elo_a, elo_b)
    new_a = elo_a + k * (score_a - exp_a)
    new_b = elo_b + k * ((1.0 - score_a) - (1.0 - exp_a))
    return new_a, new_b


def run_match(
    runner_blue: PolicyRunner,
    runner_orange: PolicyRunner,
    cfg: Dict[str, Any],
    max_seconds: float = 120.0,
    use_mock_sim: bool = False,
) -> Tuple[int, int]:
    """Run one 1v1 match and return (blue_goals, orange_goals)."""
    env = build_rlgym_env(cfg, forced_stage=4, use_mock_sim=use_mock_sim)
    action_repeat = int(cfg.get("environment", {}).get("action_repeat", 8))
    max_steps = int((max_seconds * 120.0) / action_repeat)

    blue_goals = 0
    orange_goals = 0
    obs = env.reset()
    steps = 0

    try:
        while steps < max_steps:
            act_blue = runner_blue.act(obs[0])
            act_orange = runner_orange.act(obs[1])
            obs, _, terminated, truncated, _ = env.step(np.asarray([act_blue, act_orange], dtype=np.int32).reshape(-1, 1))
            done = bool(terminated or truncated)
            steps += 1
            if done:
                gs = env.rlgym_env.state
                if gs.goal_scored:
                    if gs.scoring_team == 0:
                        blue_goals += 1
                    else:
                        orange_goals += 1
                obs = env.reset()
    finally:
        env.close()

    return blue_goals, orange_goals


def run_league_eval(cfg: Dict[str, Any], use_mock_sim: bool = False) -> Dict[str, Any]:
    paths_cfg = cfg.get("paths", {})
    league_cfg = cfg.get("league_eval", {})
    ckpt_dir = resolve_project_path(paths_cfg.get("checkpoints_dir", "checkpoints"))
    data_dir = resolve_project_path(paths_cfg.get("data_dir", "data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    elo_file = data_dir / "league_elo.json"

    ckpts: List[CheckpointInfo] = list_checkpoints(ckpt_dir)
    if len(ckpts) < 2:
        print("Need at least 2 saved checkpoints to run league evaluation.")
        return {"ratings": []}

    table: Dict[str, Dict[str, Any]] = {}
    if elo_file.exists():
        try:
            saved = json.loads(elo_file.read_text(encoding="utf-8"))
            for row in saved.get("ratings", []):
                table[row["name"]] = row
        except Exception:
            pass

    for c in ckpts:
        name = f"{c.timesteps:,} ({c.path.name})"
        table.setdefault(name, {"name": name, "timesteps": c.timesteps, "elo": 1000.0, "wins": 0, "losses": 0, "draws": 0})

    latest = ckpts[-1]
    latest_name = f"{latest.timesteps:,} ({latest.path.name})"
    max_opps = int(league_cfg.get("max_opponents_to_test", 4))
    matches_per = int(league_cfg.get("matches_per_opponent", 3))
    match_secs = float(league_cfg.get("match_duration_seconds", 120.0))
    k_factor = float(league_cfg.get("elo_k_factor", 24.0))

    past = ckpts[:-1]
    if len(past) > max_opps:
        idxs = np.linspace(0, len(past) - 1, max_opps, dtype=int)
        opponents = [past[i] for i in idxs]
    else:
        opponents = past

    latest_runner = PolicyRunner(latest, device="cpu", deterministic=True)
    print(f"Evaluating latest checkpoint {latest_name} against {len(opponents)} past checkpoints...")

    for opp in opponents:
        opp_name = f"{opp.timesteps:,} ({opp.path.name})"
        opp_runner = PolicyRunner(opp, device="cpu", deterministic=True)
        for m in range(matches_per):
            bg, og = run_match(latest_runner, opp_runner, cfg, max_seconds=match_secs, use_mock_sim=use_mock_sim)
            if bg > og:
                score = 1.0
                table[latest_name]["wins"] += 1
                table[opp_name]["losses"] += 1
            elif og > bg:
                score = 0.0
                table[latest_name]["losses"] += 1
                table[opp_name]["wins"] += 1
            else:
                score = 0.5
                table[latest_name]["draws"] += 1
                table[opp_name]["draws"] += 1

            new_a, new_b = _update_elo(table[latest_name]["elo"], table[opp_name]["elo"], score, k=k_factor)
            table[latest_name]["elo"] = round(new_a, 1)
            table[opp_name]["elo"] = round(new_b, 1)
            print(f"  Match {m + 1}/{matches_per} vs {opp_name}: {bg}-{og} | Latest ELO: {table[latest_name]['elo']}")

    ratings = sorted(table.values(), key=lambda r: r["elo"], reverse=True)
    out = {"ratings": ratings}
    elo_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved league ELO standings to {elo_file}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved checkpoints in a 1v1 ELO league.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mock-sim", action="store_true", help="Use mock physics stub (testing only)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_league_eval(cfg, use_mock_sim=args.mock_sim)


if __name__ == "__main__":
    main()
