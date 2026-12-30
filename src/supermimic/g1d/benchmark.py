"""Tracking benchmark of the G1-D, the protocol of SuperMimic-Reproduced (g1d).

Every clip is played once from its first frame with the deterministic policy: no
action, proprio, goal or reset noise and no domain randomization (only an optional
fixed load at the wrists, ``wrist_payload``); an actor trained
on goal modes is given the parts of one (``C.GOAL_MODES``; the full goal by
default). A clip *fails* when a failure rule of the ruler fires (``RULERS``: the
training rules, or the old Reproduced ones) and stops there. Normalized return = summed step reward / (0.1 *
steps played), also over the whole clip (``return_full_clip``). Also reported:
which rule ended each failed clip and the tracking precision over the steps
played (column height error, chassis world xy distance, mean upper-body distance
to the re-anchored reference and to the reference itself in the world frame, mean
wrist and palm world distance, mean upper-joint error) and the share of those steps
with an upper motor above 75% of its torque limit, and at the limit.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg

from supermimic.g1d import constants as C
from supermimic.g1d.env_cfg import (
  FAILURE_RULE_PRESETS,
  FAILURE_RULES,
  WRIST_BODIES,
  FailureRule,
  G1DMotionCommand,
  add_wrist_payload,
  apply_plant,
  g1d_env_cfg,
  set_failure_rule,
)
from supermimic.g1d.robot import (
  _FEED_FORWARD_ACTUATORS,
  NO_SELF_COLLISION,
  SELF_COLLISION,
  get_g1d_robot_cfg,
  lift_carries_its_load,
)
from supermimic.models import MultiEncoderAE
from supermimic.representations import create_representation, set_goal_frame_stride
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import (
  WorldModel,
  build_actor,
  g1d_odometry_delay,
)
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.helpers import unpack_obs_dims

MAX_STEP_REWARD = 0.1  # dt * the positive tracking weights


# The training rules (``soft``, ``strict``), and the common ruler of the Reproduced
# comparison (the strict rules with the earlier 0.5 m chassis rule) with the column
# rule and without it.
RULERS = {
  **FAILURE_RULE_PRESETS,
  "public": replace(FAILURE_RULE_PRESETS["strict"], chassis_xy=0.5),
  "public_nocol": replace(FAILURE_RULE_PRESETS["strict"], chassis_xy=0.5, column=0.0),
}


@dataclass
class ClipResult:
  name: str
  frames: int
  steps: int
  norm_return: float
  return_full_clip: float
  failed: bool
  fail_rules: list[str] = field(default_factory=list)
  col_err_mean: float = 0.0
  xy_err_mean: float = 0.0
  upper_err_mean: float = 0.0
  upper_world_err_mean: float = 0.0
  wrist_world_err_mean: float = 0.0
  palm_world_err_mean: float = 0.0
  joint_err_mean: float = 0.0
  motor_high_share: float = 0.0
  motor_limit_share: float = 0.0


def checkpoint_plant(checkpoint_dir: Path) -> dict:
  """The plant a checkpoint trained on (``run.json`` "plant"); checkpoints saved before
  it was recorded trained on the soft chassis."""
  run = json.loads((Path(checkpoint_dir) / "run.json").read_text())
  return run.get("plant", {"chassis": "soft"})


def benchmark_env_cfg(
  motion_file: str,
  ruler: FailureRule,
  num_envs: int,
  plant: dict | None = None,
  wrist_payload: float = 0.0,
  lift_holds_payload: bool = False,
  hands: str = "dex3",
  self_collision: bool | None = None,
) -> ManagerBasedRlEnvCfg:
  """The play cfg without randomization, the ruler's failure rules, on ``plant``
  (``checkpoint_plant``; default the soft chassis). ``wrist_payload`` (kg): a point
  mass added at each wrist link's center of mass in every env, as PartyMimic's
  ``--wrist_payload`` (there drawn per env and hidden from the policy). The column's
  gravity feed-forward is the robot's own weight, so the column sinks under the load
  unless the policy drives it up; ``lift_holds_payload`` re-reads it from the loaded
  masses (``lift_carries_its_load``), a column that holds whatever it carries.
  ``hands``: the robot's hands (``load_spec``); other than the trained Dex3 ones,
  the column always holds them, as the real lead screw does. ``self_collision``:
  score with (True) or without (False) the robot's self-collision whatever the
  plant says; None follows the plant."""
  cfg = g1d_env_cfg(play=True)
  if hands != "dex3":
    cfg.scene.entities["robot"].spec_fn = get_g1d_robot_cfg(hands=hands).spec_fn
    lift_holds_payload = True
  cfg.events = {}
  if wrist_payload:
    add_wrist_payload(cfg, (wrist_payload, wrist_payload), p_none=0.0)
  cfg.events.pop("lift_load", None)
  if lift_holds_payload:  # after the mass events
    cfg.events["lift_load"] = EventTermCfg(mode="startup", func=lift_carries_its_load)
  cfg.commands["motion"].motion_file = motion_file
  apply_plant(cfg, plant or {})
  if self_collision is not None:
    collision = SELF_COLLISION if self_collision else NO_SELF_COLLISION
    cfg.scene.entities["robot"].collisions = (collision,)
  set_failure_rule(cfg, ruler)
  cfg.scene.num_envs = num_envs
  return cfg


def make_benchmark_env(
  motion_file: str,
  ruler: FailureRule,
  num_envs: int,
  device: str,
  plant: dict | None = None,
  wrist_payload: float = 0.0,
  lift_holds_payload: bool = False,
  hands: str = "dex3",
  self_collision: bool | None = None,
) -> ManagerBasedRlEnv:
  """``benchmark_env_cfg``'s env."""
  cfg = benchmark_env_cfg(
    motion_file,
    ruler,
    num_envs,
    plant,
    wrist_payload,
    lift_holds_payload,
    hands,
    self_collision,
  )
  return ManagerBasedRlEnv(cfg=cfg, device=device)


def wrist_masses(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The wrist links' masses (kg), ``(..., 2)``: what ``wrist_payload`` set."""
  robot = env.scene["robot"]
  ids = robot.indexing.body_ids[robot.find_bodies(WRIST_BODIES, preserve_order=True)[0]]
  return env.sim.model.body_mass[..., ids]


def lift_feed_forward(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Both lift slides' gravity feed-forward (N), ``(..., 2)`` in ``C.LIFT_JOINTS``
  order: what ``lift_holds_payload`` set."""
  robot = env.scene["robot"]
  (lift,) = [a for a in robot.actuators if isinstance(a, _FEED_FORWARD_ACTUATORS)]
  return env.sim.model.actuator_biasprm[..., lift.global_ctrl_ids, 0]


def motor_loads(env: ManagerBasedRlEnv) -> Callable[[], torch.Tensor]:
  """Reads the largest |torque| / limit of the upper motors, ``(num_envs,)``."""
  model = env.sim.mj_model
  rows = [model.actuator(f"robot/{joint}").id for joint in C.UPPER_JOINTS]
  limit = model.actuator_forcerange[rows, 1]
  limit = torch.tensor(limit, dtype=torch.float, device=env.device)
  columns = torch.tensor(rows, device=env.device)
  return lambda: (env.sim.data.actuator_force[:, columns].abs() / limit).amax(-1)


def load_actor(
  checkpoint_dir: Path, env: ManagerBasedRlEnv, device: str
) -> tuple[MultiEncoderAE, object, int]:
  """The checkpoint's actor, the representation that builds its goal (noise off),
  and its history length."""
  run = json.loads((checkpoint_dir / "run.json").read_text())
  cfg = load_runner_cfg({"runner_cfg": run["runner_cfg"]})
  env_plant = env.action_manager.get_term("joint_pos").plant
  # The benchmark scores on the nominal chassis response, randomized or not in
  # training, gives the actor the middle odometry delay itself (the representation),
  # and may score with or without self-collision whatever the actor trained with.
  free = ("chassis_response", "odometry_delay", "self_collision")
  trained = {k: v for k, v in checkpoint_plant(checkpoint_dir).items() if k not in free}
  if trained != {k: v for k, v in env_plant.items() if k not in free}:
    raise ValueError(
      f"{checkpoint_dir} trained on {checkpoint_plant(checkpoint_dir)}, the env is "
      f"{env_plant}: build it with plant=checkpoint_plant(...)"
    )
  set_goal_frame_stride(cfg.goal_frame_stride)
  obs, _ = env.reset()
  full_dim, num_goals = unpack_obs_dims(obs)
  rep = create_representation(
    "g1d",
    full_dim,
    env.action_manager.total_action_dim,
    env.step_dt,
    env.cfg.decimation,
    env.scene["robot"].data.default_joint_pos[0],
    actor_obs_mode=cfg.actor_obs,
    g1d_actor_goal=cfg.g1d_actor_goal,
    g1d_critic_urr=cfg.g1d_critic_urr,
    g1d_chassis_window=cfg.g1d_chassis_window,
    g1d_urr_table=cfg.g1d_urr_table,
    g1d_urr_body_point=cfg.g1d_urr_body_point,
    g1d_goal_modes=bool(cfg.g1d_goal_modes),
    g1d_odometry_delay=g1d_odometry_delay(cfg),
  )
  rep.actor_goal_noise = False
  wm = WorldModel(rep, None, None, num_goals, env.action_manager.total_action_dim)  # type: ignore[arg-type]
  actor = build_actor(cfg, wm, device)
  actor.load_state_dict(torch.load(checkpoint_dir / "actor.pt", map_location=device))
  actor.eval()
  return actor, rep, cfg.history_length


@torch.no_grad()
def run_benchmark(
  actor: MultiEncoderAE,
  rep,
  history_length: int,
  env: ManagerBasedRlEnv,
  goal_mode: str = "full",
  max_clips: int | None = None,
) -> tuple[list[ClipResult], dict]:
  """``goal_mode``: the parts of its goal the actor is given (``C.GOAL_MODES``), for
  an actor trained on modes; an actor trained on the whole goal reads them all.
  ``max_clips``: only the first clips."""
  device = env.device
  cmd: G1DMotionCommand = env.command_manager.get_term("motion")  # type: ignore[assignment]
  cmd.set_goal_modes({goal_mode: 1.0})  # every env's at its first reset below
  motion = cmd.motion
  ends = motion.motion_ends
  starts = torch.cat([ends.new_zeros(1), ends[:-1]])
  n_clips, num_envs = min(ends.numel(), max_clips or ends.numel()), env.num_envs
  current = torch.arange(num_envs, device=device)
  nxt = current + num_envs
  cmd.forced_frames = starts[current.clamp(max=n_clips - 1)]
  obs, _ = env.reset()
  cmd.forced_frames = starts[nxt.clamp(max=n_clips - 1)]
  active = current < n_clips

  def zeros():
    return torch.zeros(num_envs, device=device)

  ret, col, xy, up, joint = zeros(), zeros(), zeros(), zeros(), zeros()
  up_world, wrist_world, palm_world = zeros(), zeros(), zeros()
  high, limited, motor_load = zeros(), zeros(), motor_loads(env)
  steps = torch.zeros(num_envs, dtype=torch.long, device=device)
  pooled_col: list[torch.Tensor] = []
  results: dict[int, ClipResult] = {}
  thresholds = {
    rule: env.cfg.terminations[rule].params["threshold"]
    for rule in FAILURE_RULES
    if rule in env.cfg.terminations
  }
  hist = obs["actor"].unsqueeze(1).repeat(1, history_length, 1)
  while len(results) < n_clips:
    aux = obs["full_state"][:, :7]
    _, goal = rep.compute_wm_goal(
      motion, cmd.time_steps, aux, rep.represent(obs["full_state"])
    )
    action = actor(
      build_actor_obs_td({"motion": goal}, hist, None, {"motion": cmd.mode})
    )
    obs, reward, terminated, truncated, _ = env.step(action)
    terms = env.__dict__["_g1d_step_terms"][1]
    steps += 1
    ret += reward
    col += terms["column_err"]
    xy += terms["failure"][:, 0]
    up += terms["upper_err"]
    up_world += terms["upper_world_err"]
    wrist_world += terms["wrist_world_err"]
    palm_world += terms["palm_world_err"]
    joint += terms["joint_err"]
    load = motor_load() * ~(terminated | truncated)  # after a reset: the next clip's
    high += load > 0.75
    limited += load > 0.99
    pooled_col.append(terms["column_err"][active])
    done = (terminated | truncated) & active
    for e in done.nonzero().squeeze(-1).tolist():
      ci, st = int(current[e]), max(int(steps[e]), 1)
      failed = bool(terminated[e])
      length = int(ends[ci] - starts[ci])
      rules = [
        rule
        for i, rule in enumerate(FAILURE_RULES)
        if failed
        and rule in thresholds
        and float(terms["failure"][e, i]) > thresholds[rule]
      ]
      results[ci] = ClipResult(
        name=motion.motion_names[ci],
        frames=length,
        steps=st,
        norm_return=float(ret[e]) / (MAX_STEP_REWARD * st),
        return_full_clip=float(ret[e]) / (MAX_STEP_REWARD * max(length - 1, 1)),
        failed=failed,
        fail_rules=rules,
        col_err_mean=float(col[e]) / st,
        xy_err_mean=float(xy[e]) / st,
        upper_err_mean=float(up[e]) / st,
        upper_world_err_mean=float(up_world[e]) / st,
        wrist_world_err_mean=float(wrist_world[e]) / st,
        palm_world_err_mean=float(palm_world[e]) / st,
        joint_err_mean=float(joint[e]) / st,
        motor_high_share=float(high[e]) / st,
        motor_limit_share=float(limited[e]) / st,
      )
    reset = terminated | truncated
    if reset.any():
      ids = reset.nonzero().squeeze(-1)
      current[ids] = nxt[ids]
      nxt[ids] += num_envs
      active = current < n_clips
      cmd.forced_frames[ids] = starts[nxt[ids].clamp(max=n_clips - 1)]
      sums = (ret, col, xy, up, up_world, wrist_world, palm_world, joint, high, limited)
      for t in sums:
        t[ids] = 0.0
      steps[ids] = 0
    hist = torch.cat([hist[:, 1:], obs["actor"].unsqueeze(1)], dim=1)
    hist[reset] = obs["actor"][reset].unsqueeze(1)
  clips = [results[i] for i in range(n_clips)]
  cols = torch.cat(pooled_col)
  pooled = {
    "col_err_mean": float(cols.mean()),
    "col_err_p99": float(torch.quantile(cols[: 2**24].float(), 0.99)),
  }
  return clips, pooled


def summarize(clips: list[ClipResult], pooled: dict) -> dict:
  n = len(clips)
  total = sum(c.steps for c in clips)

  def weighted(key: str) -> float:
    return sum(getattr(c, key) * c.steps for c in clips) / max(total, 1)

  return {
    "clips": n,
    "failed": sum(c.failed for c in clips),
    "mean_norm_return": sum(c.norm_return for c in clips) / max(n, 1),
    "step_weighted_norm_return": weighted("norm_return"),
    "return_full_clip": sum(c.return_full_clip for c in clips) / max(n, 1),
    "fail_rule_counts": {
      rule: sum(rule in c.fail_rules for c in clips) for rule in FAILURE_RULES
    },
    "xy_err_mean": weighted("xy_err_mean"),
    "upper_err_mean": weighted("upper_err_mean"),
    "upper_world_err_mean": weighted("upper_world_err_mean"),
    "wrist_world_err_mean": weighted("wrist_world_err_mean"),
    "palm_world_err_mean": weighted("palm_world_err_mean"),
    "joint_err_mean": weighted("joint_err_mean"),
    "motor_high_share": weighted("motor_high_share"),
    "motor_limit_share": weighted("motor_limit_share"),
    "failed_clips": [c.name for c in clips if c.failed],
    **pooled,
  }
