"""Benchmark a G1-D checkpoint on the simulation platform's robot (BanzhiFlywheel
``scripts/g1d/supermimic_plant.py``, run beside it with the same ``--num_envs``).

``eval_g1d``'s benchmark (references, deterministic policy, ruler, scores) with each
action's physics steps run by the platform's PhysX instead of MuJoCo: the policy's
targets go to the platform (16 upper joints, vx, wz and the column speed as a share of
VZ_MAX, or with the body sysid the column height, the platform body's action keys) and its joint states come back into the
MuJoCo model, which then only does the kinematics of the scores. The platform returns
the states after the action's last two physics steps; the scores see what MuJoCo's own
stepping leaves (the kinematics one physics step behind the joints, see mjlab's
``ManagerBasedRlEnv.step``). Every reset sends its reference start state to the
platform. ``--plant selfcheck`` steps MuJoCo and writes its states back the same way:
it must reproduce ``eval_g1d``.

  uv run src/supermimic/scripts/eval_g1d_platform.py --checkpoint <run>/checkpoints/00070000 \\
    --motion-file data/lafan --out evals/platform_lafan --num-envs 250 --port 7311
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import tyro

PLANTS = ("platform", "selfcheck")
AUTHKEY = b"supermimic-plant"


class PlantClient:
  def __init__(self, port: int, timeout: float):
    from multiprocessing.connection import Client

    t0 = time.time()
    while True:  # the platform takes minutes to start
      try:
        self.conn = Client(("127.0.0.1", port), authkey=AUTHKEY)
        break
      except ConnectionRefusedError:
        if time.time() - t0 > timeout:
          raise
        time.sleep(5)
    self.info = json.loads(self.call({"op": "hello"}))

  def call(self, head: dict, data=None) -> bytes:
    import numpy as np

    self.conn.send_bytes(json.dumps(head).encode())
    if data is not None:
      self.conn.send_bytes(np.ascontiguousarray(data, dtype=np.float64).tobytes())
    return self.conn.recv_bytes()

  def close(self) -> None:
    self.conn.send_bytes(json.dumps({"op": "close"}).encode())
    self.conn.close()


def attach_plant(env, plant: str, client: PlantClient | None) -> None:
  """Replace ``env``'s physics steps by the platform's (``plant="platform"``) or by
  MuJoCo's own written back the same way (``"selfcheck"``)."""
  import numpy as np
  import torch

  from supermimic.g1d import constants as C
  from supermimic.g1d.env_cfg import effective_action

  robot = env.scene["robot"]
  names = (*C.BASE_JOINTS, *C.LIFT_JOINTS, *C.UPPER_JOINTS)
  ids = torch.tensor(
    robot.find_joints(names, preserve_order=True)[0], device=env.device
  )
  if client is not None and tuple(client.info["joints"]) != names:
    raise ValueError(f"platform joints {client.info['joints']}, expected {names}")
  if client is not None and client.info["num_envs"] != env.num_envs:
    raise ValueError(
      f"platform has {client.info['num_envs']} envs, this {env.num_envs}"
    )
  term = env.action_manager.get_term("joint_pos")
  decimation = env.cfg.decimation
  native_step, native_reset_idx = env.sim.step, env._reset_idx
  dirty = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  substep = [0]
  last: list = [None, None]  # (positions, velocities) after the last two physics steps

  def reset_idx(env_ids=None, *args, **kwargs):
    dirty[slice(None) if env_ids is None else env_ids] = True
    return native_reset_idx(env_ids, *args, **kwargs)

  def state():
    return robot.data.joint_pos[:, ids].clone(), robot.data.joint_vel[:, ids].clone()

  def platform_action() -> None:
    if dirty.any():
      env_ids = dirty.nonzero().squeeze(-1)
      pos, vel = (x[env_ids] for x in state())
      client.call(
        {"op": "reset", "env_ids": env_ids.tolist()},
        torch.stack([pos, vel], 1).cpu().numpy(),
      )
      dirty.zero_()
    proc = effective_action(term.raw_action) * term.scale + term._offset
    command = torch.cat(
      [
        term._upper_target,
        proc[:, C.NUM_UPPER : C.NUM_UPPER + 2],
        # The body sysid's column command is main's height command already.
        proc[:, -1:] if term.cfg.body_sysid else proc[:, -1:] / C.VZ_MAX,
      ],
      -1,
    )
    out = np.frombuffer(client.call({"op": "step"}, command.cpu().numpy()), np.float64)
    out = torch.as_tensor(
      out.reshape(2, 2, env.num_envs, len(names)), device=env.device
    )
    last[0], last[1] = ((s[0].float(), s[1].float()) for s in out)

  def step() -> None:
    k = substep[0]
    substep[0] = (k + 1) % decimation
    if plant == "selfcheck":
      native_step()
      if k >= decimation - 2:
        last[k - (decimation - 2)] = state()
    elif k == 0:
      platform_action()
    if k == decimation - 1:
      robot.write_joint_state_to_sim(*last[0], joint_ids=ids)
      env.sim.forward()
      robot.write_joint_state_to_sim(*last[1], joint_ids=ids)

  env.sim.step = step
  env._reset_idx = reset_idx


def main(
  checkpoint: Path,
  motion_file: str,
  out: Path,
  plant: str = "platform",
  port: int = 7311,
  modes: tuple[str, ...] = (),
  ruler: str = "soft",
  hands: str = "sharpa_wave",
  num_envs: int = 1024,
  max_clips: int = 0,
  device: str = "cuda:0",
  connect_timeout: float = 3600.0,
) -> None:
  """``--checkpoint``: a dir with actor.pt and run.json. ``--modes``: the goal modes
  to score; by default those the run trained on. ``--hands``: the MuJoCo model's
  hands, whose kinematics score the platform's states (``sharpa_wave``: the platform
  body's); with ``--plant selfcheck`` also its physics. ``--max-clips``: only the
  first clips (0: all). Writes ``<out>/eval_<mode>.json`` (summary + per clip)."""
  import mjlab.tasks  # noqa: F401
  import numpy as np

  import supermimic.tasks  # noqa: F401
  from supermimic.g1d.benchmark import (
    RULERS,
    checkpoint_plant,
    load_actor,
    make_benchmark_env,
    run_benchmark,
    summarize,
  )
  from supermimic.scripts.train_utils import setup_device

  if plant not in PLANTS:
    raise SystemExit(f"--plant {plant!r}: one of {PLANTS}")
  setup_device(device)
  from mjlab.tasks.tracking.mdp.commands import _resolve_motion_file

  files = _resolve_motion_file(motion_file)
  if len(files) == 1 and Path(files[0]).is_dir():
    num_clips = len(np.load(Path(files[0]) / "motion_ends.npy"))
  else:
    num_clips = len(files)
  num_clips = min(num_clips, max_clips or num_clips)
  if not modes:
    trained = json.loads((checkpoint / "run.json").read_text())["runner_cfg"]
    modes = tuple(trained.get("g1d_goal_modes") or ("full",))
  env = make_benchmark_env(
    motion_file,
    RULERS[ruler],
    min(num_envs, num_clips),
    device,
    checkpoint_plant(checkpoint),
    hands=hands,
  )
  client = PlantClient(port, connect_timeout) if plant == "platform" else None
  attach_plant(env, plant, client)
  out.mkdir(parents=True, exist_ok=True)
  for mode in modes:
    t0 = time.time()
    actor, rep, history = load_actor(checkpoint, env, device)
    clips, pooled = run_benchmark(actor, rep, history, env, mode, num_clips)
    s = summarize(clips, pooled)
    result = {
      "summary": s,
      "plant": plant,
      "hands": hands,
      "ruler": ruler,
      "checkpoint": str(checkpoint),
      "motion_file": motion_file,
      "clips": [c.__dict__ for c in clips],
    }
    (out / f"eval_{mode}.json").write_text(json.dumps(result, indent=1))
    print(
      f"[eval_platform] {plant} {mode}: failed {s['failed']}/{s['clips']}, "
      f"palm {100 * s['palm_world_err_mean']:.2f} cm, "
      f"upper {100 * s['upper_err_mean']:.2f} cm, xy {100 * s['xy_err_mean']:.2f} cm, "
      f"column {100 * s['col_err_mean']:.2f} cm, joint {s['joint_err_mean']:.4f}, "
      f"return {s['mean_norm_return']:.3f} ({time.time() - t0:.0f} s)",
      flush=True,
    )
  if client is not None:
    client.close()


if __name__ == "__main__":
  tyro.cli(main)
