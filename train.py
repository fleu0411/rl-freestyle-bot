"""
Main training entrypoint for RL Freestyle Bot.
Uses RLGym v2 + RocketSim + rlgym-ppo with staged curriculum, space-aware freestyle
rewards, movement mechanics, live local web dashboard, and automatic checkpoint resume.
"""
from __future__ import annotations

import argparse
import functools
import os
import sys
from pathlib import Path

from src.checkpoint_utils import find_latest_checkpoint
from src.config import load_config, resolve_project_path
from src.dashboard import start_dashboard_server
from src.env_builder import build_rlgym_env, has_collision_meshes
from src.metrics import FreestyleMetricsLogger


def _env_factory(config_path: str, forced_stage: int | None, use_mock_sim: bool):
    """Top-level picklable factory function required by rlgym-ppo multiprocessing on Windows."""
    cfg = load_config(config_path)
    return build_rlgym_env(cfg, forced_stage=forced_stage, use_mock_sim=use_mock_sim)


def run_smoke_test(cfg: dict, config_path: str) -> None:
    """
    Fast end-to-end smoke test (safe on CPU or headless machines).
    Uses RocketSim if collision_meshes/ exist, otherwise falls back to MockRocketSimEngine
    with a clear notice. Verifies env stepping, PPO policy forward/backward, and checkpoint save/load.
    """
    import json
    import numpy as np
    import torch
    from rlgym_ppo.ppo import DiscreteFF

    from src.checkpoint_utils import PolicyRunner

    mesh_dir = resolve_project_path(cfg.get("paths", {}).get("collision_meshes", "collision_meshes"))
    use_mock = not has_collision_meshes(mesh_dir)
    if use_mock:
        print(
            "[SMOKE TEST] collision_meshes/ not found — using lightweight MockRocketSimEngine.\n"
            "             For real training, run 'python scripts/dump_meshes.py' on a PC with Rocket League installed."
        )
    else:
        print(f"[SMOKE TEST] Found RocketSim collision meshes in {mesh_dir} — using real RocketSimEngine.")

    env = build_rlgym_env(cfg, forced_stage=3, use_mock_sim=use_mock)
    obs = env.reset()
    obs_dim = int(obs[0].shape[0])
    n_actions = int(env.action_space.n)
    layer_sizes = tuple(int(x) for x in cfg.get("ppo", {}).get("policy_layer_sizes", [512, 512, 512]))

    policy = DiscreteFF(obs_dim, n_actions, layer_sizes, device="cpu")
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4)

    total_reward = 0.0
    for step in range(25):
        acts = []
        for agent_obs in obs:
            a, _ = policy.get_action(agent_obs, deterministic=False)
            acts.append(int(a.item()) if hasattr(a, "item") else int(a))
        obs, rewards, terminated, truncated, _ = env.step(np.asarray(acts, dtype=np.int32).reshape(-1, 1))
        done = bool(terminated or truncated)
        total_reward += float(sum(rewards)) if isinstance(rewards, (list, tuple)) else float(rewards)
        if done:
            obs = env.reset()

    # One quick gradient step to verify PyTorch backprop
    obs_t = torch.as_tensor(obs[0], dtype=torch.float32).unsqueeze(0)
    probs = policy.get_output(obs_t)
    loss = -torch.log(probs.max() + 1e-8)
    opt.zero_grad()
    loss.backward()
    opt.step()

    # Save & reload a temporary smoke-test checkpoint
    tmp_ckpt = resolve_project_path(cfg.get("paths", {}).get("data_dir", "data")) / "_smoke_ckpt"
    tmp_ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), tmp_ckpt / "PPO_POLICY.pt")
    (tmp_ckpt / "BOOK_KEEPING_VARS.json").write_text(
        json.dumps({"cumulative_timesteps": 25, "policy_average_reward": total_reward / 25.0}),
        encoding="utf-8",
    )
    from src.checkpoint_utils import CheckpointInfo

    runner = PolicyRunner(
        CheckpointInfo(
            path=tmp_ckpt,
            timesteps=25,
            policy_path=tmp_ckpt / "PPO_POLICY.pt",
            bookkeeping={"cumulative_timesteps": 25},
        ),
        device="cpu",
    )
    test_action = runner.act(obs[0])
    env.close()
    print(
        f"[SMOKE TEST PASSED] obs_dim={obs_dim}, n_actions={n_actions}, "
        f"layers={layer_sizes}, sample_action={test_action}, steps=25"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the RL Freestyle Bot with RLGym v2 + rlgym-ppo.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--fresh", action="store_true", help="Start a brand-new run (ignore existing checkpoints)")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint (default behavior)")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4], default=None, help="Lock curriculum to a specific stage (1-4)")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable the local web dashboard")
    parser.add_argument("--open-dashboard", action="store_true", help="Auto-open the live dashboard in your browser")
    parser.add_argument("--smoke-test", action="store_true", help="Run a quick 25-step sanity check and exit")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.smoke_test:
        run_smoke_test(cfg, args.config)
        return

    paths_cfg = cfg.get("paths", {})
    ppo_cfg = cfg.get("ppo", {})
    dash_cfg = cfg.get("dashboard", {})

    mesh_dir = resolve_project_path(paths_cfg.get("collision_meshes", "collision_meshes"))
    ckpt_dir = resolve_project_path(paths_cfg.get("checkpoints_dir", "checkpoints"))
    data_dir = resolve_project_path(paths_cfg.get("data_dir", "data"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    if not has_collision_meshes(mesh_dir):
        print("=" * 72)
        print("ERROR: RocketSim collision meshes not found!")
        print(f"Expected .cmf files under: {mesh_dir}")
        print("Run Setup (setup.bat / setup.ps1) or 'python scripts/dump_meshes.py'")
        print("while Rocket League is installed on your PC to generate them.")
        print("=" * 72)
        sys.exit(1)

    if dash_cfg.get("enabled", True) and not args.no_dashboard:
        dash_host = str(dash_cfg.get("host", "127.0.0.1"))
        dash_port = int(dash_cfg.get("port", 8765))
        server = start_dashboard_server(data_dir=data_dir, host=dash_host, port=dash_port, open_browser=False)
        if server is None:
            # The desktop app may be serving the dashboard. Take over if the app closes.
            import threading
            import time
            import webbrowser

            def keep_dashboard():
                while True:
                    time.sleep(3)
                    if start_dashboard_server(data_dir=data_dir, host=dash_host, port=dash_port) is not None:
                        return
            threading.Thread(target=keep_dashboard, daemon=True).start()
        if args.open_dashboard:
            webbrowser.open(f"http://127.0.0.1:{dash_port}")

    if args.fresh and ckpt_dir.exists():
        # Keep an archived copy so a fresh run can never overwrite or be confused with older checkpoints.
        existing = [p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.isdigit()]
        if existing:
            import time
            archive = ckpt_dir.parent / (ckpt_dir.name + "_archive_" + time.strftime("%Y%m%d-%H%M%S"))
            archive.mkdir(parents=True, exist_ok=False)
            for p in existing:
                p.rename(archive / p.name)
            print(f"Previous checkpoints moved to {archive}")
    if args.fresh:
        progress = data_dir / "progress.json"
        if progress.exists():
            progress.unlink()
        old_stats = data_dir / "training_stats.json"
        if old_stats.exists():
            import time
            old_stats.rename(data_dir / ("training_stats_archive_" + time.strftime("%Y%m%d-%H%M%S") + ".json"))
    else:
        found = find_latest_checkpoint(ckpt_dir)
        if found is not None:
            import json
            (data_dir / "progress.json").write_text(
                json.dumps({"cumulative_timesteps": found.timesteps}), encoding="utf-8"
            )

    latest = None if args.fresh else find_latest_checkpoint(ckpt_dir)
    load_folder = str(latest.path) if latest is not None else None
    if load_folder:
        print(f"Resuming from checkpoint: {load_folder} ({latest.timesteps:,} steps)")
    else:
        print("Starting fresh training run.")

    from rlgym_ppo import Learner

    env_fn = functools.partial(_env_factory, str(Path(args.config).resolve()), args.stage, False)
    metrics_logger = FreestyleMetricsLogger(
        cfg=cfg,
        data_dir=data_dir,
        checkpoints_dir=ckpt_dir,
        forced_stage=args.stage,
    )

    learner = Learner(
        env_create_function=env_fn,
        metrics_logger=metrics_logger,
        n_proc=int(ppo_cfg.get("n_proc", 20)),
        min_inference_size=int(ppo_cfg.get("min_inference_size", 80)),
        timestep_limit=int(ppo_cfg.get("timestep_limit", 5_000_000_000)),
        exp_buffer_size=int(ppo_cfg.get("exp_buffer_size", 300_000)),
        ts_per_iteration=int(ppo_cfg.get("ts_per_iteration", 100_000)),
        standardize_returns=bool(ppo_cfg.get("standardize_returns", True)),
        standardize_obs=bool(ppo_cfg.get("standardize_obs", False)),
        policy_layer_sizes=tuple(int(x) for x in ppo_cfg.get("policy_layer_sizes", [512, 512, 512])),
        critic_layer_sizes=tuple(int(x) for x in ppo_cfg.get("critic_layer_sizes", [512, 512, 512])),
        ppo_epochs=int(ppo_cfg.get("ppo_epochs", 3)),
        ppo_batch_size=int(ppo_cfg.get("ppo_batch_size", 50_000)),
        ppo_minibatch_size=int(ppo_cfg.get("ppo_minibatch_size", 25_000)),
        ppo_ent_coef=float(ppo_cfg.get("ppo_ent_coef", 0.01)),
        ppo_clip_range=float(ppo_cfg.get("ppo_clip_range", 0.2)),
        gae_lambda=float(ppo_cfg.get("gae_lambda", 0.95)),
        gae_gamma=float(ppo_cfg.get("gae_gamma", 0.992)),
        policy_lr=float(ppo_cfg.get("policy_lr", 0.0002)),
        critic_lr=float(ppo_cfg.get("critic_lr", 0.0002)),
        log_to_wandb=bool(ppo_cfg.get("log_to_wandb", False)),
        wandb_project_name=str(ppo_cfg.get("wandb_project_name", "rl-freestyle-bot")),
        checkpoints_save_folder=str(ckpt_dir),
        add_unix_timestamp=False,
        checkpoint_load_folder=load_folder,
        save_every_ts=int(ppo_cfg.get("save_every_ts", 2_000_000)),
        n_checkpoints_to_keep=int(ppo_cfg.get("n_checkpoints_to_keep", 15)),
        random_seed=int(ppo_cfg.get("random_seed", 42)),
        device=str(ppo_cfg.get("device", "auto")),
    )
    # Allow the app and updater to stop training and save a checkpoint safely.
    import json
    import rlgym_ppo.learner as learner_module
    from src.config import PROJECT_ROOT

    stop_file = data_dir / "stop.request"
    record_file = data_dir / "training_process.json"
    if stop_file.exists():
        stop_file.unlink()

    original_kb = learner_module.KBHit

    class StopAwareKB(original_kb):
        def __init__(self):
            # Redirected or missing stdin is normal for a hidden app process on Linux.
            self._headless = not sys.stdin or not sys.stdin.isatty()
            if not self._headless or os.name == "nt":
                super().__init__()
            self._stop_seen = False

        def kbhit(self):
            if stop_file.exists():
                self._stop_seen = True
                return True
            if self._headless and os.name != "nt":
                return False
            return super().kbhit()

        def getch(self):
            if self._stop_seen:
                return "q"
            return super().getch()

    learner_module.KBHit = StopAwareKB
    record = {"pid": os.getpid(), "root": str(PROJECT_ROOT), "graceful_stop": True}
    try:
        import psutil
        record["create_time"] = psutil.Process(os.getpid()).create_time()
    except Exception:
        pass
    record_file.write_text(json.dumps(record), encoding="utf-8")
    try:
        learner.learn()
    finally:
        learner_module.KBHit = original_kb
        for f in (stop_file, record_file):
            try:
                f.unlink()
            except FileNotFoundError:
                pass
        stats_path = data_dir / "training_stats.json"
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            stats["status"] = "stopped"
            stats["sps"] = 0
            stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        except (OSError, ValueError):
            pass


if __name__ == "__main__":
    # Required for safe multiprocessing on Windows
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
