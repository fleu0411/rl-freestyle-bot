"""Process-local transfer of the exact reward-detector events to the metrics collector."""
from typing import Any, Dict

SCENARIOS = (
    "kickoff", "ground_dribble_recovery", "wall_roll_setup",
    "wall_under_ball", "air_dribble_setup", "high_aerial_reset",
)
GAME_KEYS = (
    ("games", "games_1v1", "games_drills", "games_goal", "games_timeout")
    + tuple(f"games_stage_{i}" for i in range(1, 5))
    + tuple(f"games_{name}" for name in SCENARIOS)
)
KEYS = (
    "flip_reset", "multi_reset", "air_touch", "wall_takeoff", "wall_takeoff_air_touch",
    "empty_wall_jump", "wave_dash", "zap_dash", "wall_dash", "chain_dash", "half_flip",
    "musty", "maktuf", "arsenal", "combo_dribble_reset", "combo_takeoff_dribble", "combo_takeoff_chain", "freestyle_goal", "goal",
) + GAME_KEYS
_pending: Dict[str, int] = {k: 0 for k in KEYS}
_active = False


def publish(state: Any, *groups: Dict[Any, Dict[str, int]]) -> None:
    global _active
    _active = True
    for group in groups:
        for per_agent in group.values():
            for k, v in per_agent.items():
                if k in _pending:
                    _pending[k] += int(v)
    if state.goal_scored:
        _pending["goal"] += 1


def publish_game(shared_info: Dict, terminated: bool) -> None:
    global _active
    _active = True
    scenario = shared_info.get("scenario", "kickoff")
    stage = int(shared_info.get("curriculum_stage", 1))
    _pending["games"] += 1
    _pending["games_1v1" if scenario == "kickoff" else "games_drills"] += 1
    _pending["games_goal" if terminated else "games_timeout"] += 1
    if 1 <= stage <= 4:
        _pending[f"games_stage_{stage}"] += 1
    key = f"games_{scenario}"
    if key in _pending:
        _pending[key] += 1


def consume():
    global _active
    result = dict(_pending) if _active else None
    for k in KEYS:
        _pending[k] = 0
    _active = False
    return result
