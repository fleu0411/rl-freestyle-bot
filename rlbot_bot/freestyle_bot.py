"""RLBot v5 wall-freestyle agent: loads the newest checkpoint from
checkpoints_freestyle/ and hooks the toggleable scripted wall setup before
handing airborne control to the RL freestyle policy (obs 89, actions 90).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rlbot.flat import ControllerState, GamePacket

from rlbot_bot.bot import FreestyleRLBot, PacketConverter, packet_to_game_state
from rlbot_bot.scripted_wall_setup import WallSetupController, read_wall_setup_enabled
from src.checkpoint_utils import CheckpointInfo, find_latest_checkpoint


class WallFreestyleRLBot(FreestyleRLBot):
    """RLBot v5 agent for the solo wall-freestyle checkpoints."""

    def initialize(self) -> None:
        super().initialize()
        self.checkpoints_freestyle_dir = PROJECT_ROOT / "checkpoints_freestyle"
        self.checkpoints_cpp_dir = self.checkpoints_freestyle_dir
        self.loaded_ckpt_path = None
        self._maybe_load_latest_checkpoint(force=True)

        ini_path = Path(__file__).resolve().parent / "wall_setup.ini"
        enabled = read_wall_setup_enabled(ini_path)
        self.wall_setup = WallSetupController(enabled=enabled)
        self._wall_setup_err_logged = False
        print(f"[WallFreestyleRL] Scripted wall setup: {'ON' if enabled else 'OFF'}")

    def _resolve_pinned_checkpoint(self) -> CheckpointInfo | None:
        env_ckpt = os.environ.get("FLEU_FREESTYLE_CHECKPOINT", "").strip()
        if env_ckpt:
            p = Path(env_ckpt)
            if not p.is_absolute():
                p = self.checkpoints_freestyle_dir / env_ckpt
            if p.is_dir() and (p / "POLICY.lt").exists():
                try:
                    ts = int(p.name)
                except ValueError:
                    ts = 0
                return CheckpointInfo(
                    path=p, timesteps=ts, policy_path=p / "POLICY.lt", bookkeeping={}, backend="gigalearncpp"
                )
        return find_latest_checkpoint(self.checkpoints_freestyle_dir)

    def get_output(self, packet: GamePacket) -> ControllerState:
        # Run scripted wall setup per physics tick before the learned policy.
        if self.wall_setup.enabled and len(packet.balls) > 0 and self.index < len(packet.players):
            try:
                gs = packet_to_game_state(packet, self.converter)
                car = gs.cars[self.index]
                c_out = self.wall_setup.step(
                    ball_pos=tuple(float(x) for x in gs.ball.position),
                    ball_vel=tuple(float(x) for x in gs.ball.linear_velocity),
                    car_pos=tuple(float(x) for x in car.physics.position),
                    car_vel=tuple(float(x) for x in car.physics.linear_velocity),
                    car_fwd=tuple(float(x) for x in car.physics.forward),
                    car_up=tuple(float(x) for x in car.physics.up),
                    car_right=tuple(float(x) for x in car.physics.right),
                    on_ground=bool(car.on_ground),
                    team=int(car.team_num),
                    boost=float(car.boost_amount),
                )
                if c_out is not None:
                    return ControllerState(
                        throttle=float(c_out.throttle),
                        steer=float(c_out.steer),
                        pitch=float(c_out.pitch),
                        yaw=float(c_out.yaw),
                        roll=float(c_out.roll),
                        jump=bool(c_out.jump),
                        boost=bool(c_out.boost),
                        handbrake=bool(c_out.handbrake),
                    )
            except Exception as exc:
                if not self._wall_setup_err_logged:
                    self._wall_setup_err_logged = True
                    print(f"[WallFreestyleRL] Scripted wall setup error (falling back to policy): {exc}")
        return super().get_output(packet)


if __name__ == "__main__":
    WallFreestyleRLBot("fleu0411/rl-wall-freestyle-bot").run()
