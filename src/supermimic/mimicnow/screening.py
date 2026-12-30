"""Screening: the policy plays the whole library in the world model, to find where it
fails.

From MimicNow's ``wm_screen.py`` and the exam in its ``train.py`` (Apache License 2.0);
changed: every piece is played in every goal mode, with the G1-D's failure rule and a
fixed load at the wrists, and the compiled step takes a constant number of rows. A piece
of at most 10 s starts 2 s early, from the reference and a history at rest, on the
benchmark's robot (no noise, no randomization), and is played until it fails or ends.
"""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from supermimic.g1d import constants as C
from supermimic.g1d.env_cfg import heading_yaw, yaw_quat_from_angle
from supermimic.mimicnow.segments import SEGMENT, Segments
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import build_actor_obs_td

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.envs.world_model_env import WorldModelEnv
  from supermimic.models import MultiEncoderAE

PIECE = 10  # segments played in one go
RUN_UP = 2 * SEGMENT  # frames a piece starts before its own
REFILL_EVERY = 8  # steps between refills of the rows that are done

Rows = dict[str, torch.Tensor]


@dataclass
class Screened:
  """``peak``: per (mode, segment) the largest error, as a share of the failure
  threshold; at 1 a predicted failure. ``worst`` and ``at``: per (mode, piece) its
  largest error and the frame it came at."""

  peak: torch.Tensor
  worst: torch.Tensor
  at: torch.Tensor

  def flags(self, above: float, segments: Segments) -> torch.Tensor:
    """The (mode, segment)s where the pieces with an error over ``above`` have it."""
    flags = torch.zeros_like(self.peak, dtype=torch.bool)
    mode, piece = (self.worst > above).nonzero(as_tuple=True)
    flags[mode, segments.of(self.at[mode, piece])] = True
    return flags


def benchmark_context(
  env: ManagerBasedRlEnv, sim_context: SimContext, payload: float
) -> torch.Tensor:
  """The normalized context of the robot the benchmark plays: no randomization, and
  ``payload`` kg at each wrist."""
  term = env.action_manager.get_term("joint_pos")
  default = env.sim.get_default_field

  def value(spec) -> torch.Tensor:
    if spec.name == "foot_friction":
      return default("geom_friction")[spec._geom_idx, :1]
    if spec.name == "base_com":
      return default("body_ipos")[spec._body_id]
    if spec.name == "encoder_bias":
      return torch.zeros(spec.dim, device=env.device)
    if spec.name == "wrist_payload":
      return torch.full((spec.dim,), payload, device=env.device)
    if spec.name == "chassis_response":
      limits = [term.nominal_accel, term.nominal_decel]
      return torch.cat([term.nominal_delay.float(), *limits])
    if spec.name == "odometry_delay":
      steps = env.cfg.events[spec.name].params["steps"]
      return torch.tensor([round(sum(steps) / 2)], device=env.device)
    raise ValueError(f"no benchmark value for the context's {spec.name}")

  values = torch.cat([value(spec).flatten().float() for spec in sim_context.specs])
  return (values - sim_context.mean) / sim_context.scale


def pieces(segments: Segments) -> tuple[torch.Tensor, torch.Tensor]:
  """The frame every piece is started from, and its last."""
  within = segments.start - segments.first[segments.clip]
  heads = (within % (PIECE * SEGMENT) == 0).nonzero().squeeze(1)
  clip, start = segments.clip[heads], segments.start[heads]
  final = torch.cat([clip[1:] != clip[:-1], clip.new_ones(1).bool()])
  last = torch.where(final, segments.last[clip], start + PIECE * SEGMENT - 1)
  return torch.maximum(start - RUN_UP, segments.first[clip]), last


class Screening:
  def __init__(
    self,
    env: ManagerBasedRlEnv,
    wm_env: WorldModelEnv,
    actor: MultiEncoderAE,
    sim_context: SimContext,
    segments: Segments,
    modes: torch.Tensor,
    payload: float,
    width: int,
  ) -> None:
    """``modes``: the goal modes' part bits, ``(modes, parts)``. ``width``: the most
    pieces played at a time."""
    self.actor, self.segments, self._modes = actor, segments, modes
    self._motion = wm_env.motion
    self._limits = env.command_manager.get_term("motion").state_limits
    self._gain = env.action_manager.get_term("joint_pos")._gain
    self._context = benchmark_context(env, sim_context, payload)
    # An env of its own holds the rows; the trained one's methods are compiled.
    self._env = copy.copy(wm_env)
    for name in ("step", "reset"):
      self._env.__dict__.pop(name, None)
    self._empty = set(vars(self._env))

    self._begin, self._last = pieces(segments)
    self.width = min(width, len(modes) * len(self._begin))
    on_gpu = self._begin.is_cuda
    self._advance = torch.compile(self._step, dynamic=False) if on_gpu else self._step

  @contextlib.contextmanager
  def _as_deployed(self) -> Iterator[None]:
    """Without observation noise, and every module in eval mode."""
    rep = self._env.representation
    modules = (self.actor, self._env.dynamics, rep)
    training, noisy = [m.training for m in modules], vars(rep).get("actor_goal_noise")
    bounds = rep._proprio_noise_bounds.clone()
    for m in modules:
      m.eval()
    rep.actor_goal_noise = False
    rep._proprio_noise_bounds.zero_()
    try:
      yield
    finally:
      # Compiled code checks that it is still found on the class, not only its value.
      del rep.actor_goal_noise
      if noisy is not None:
        rep.actor_goal_noise = noisy
      rep._proprio_noise_bounds.copy_(bounds)
      for m, was in zip(modules, training, strict=True):
        m.train(was)

  @torch.no_grad()
  def run(self) -> Screened:
    with self._as_deployed():
      screened = self._play()
    for name in vars(self._env).keys() - self._empty:
      delattr(self._env, name)  # the last rows; training needs their memory
    return screened

  def _play(self) -> Screened:
    segs, dev = self.segments, self._begin.device
    num_modes, num_pieces = len(self._modes), len(self._begin)
    peak = torch.zeros(num_modes, len(segs), device=dev)
    worst = torch.zeros(num_modes, num_pieces, device=dev)
    at = torch.zeros(num_modes, num_pieces, dtype=torch.long, device=dev)
    # A job is a (mode, piece); the longest go first, so that the rows end together.
    length = (self._last - self._begin).repeat(num_modes)
    jobs = torch.argsort(length, descending=True)
    job = jobs[: self.width].clone()
    taken = self.width
    rows = self._start(job)
    torch.cuda.empty_cache()  # starting them all at once took more than a step does
    last, mode = self._last[job % num_pieces], job // num_pieces
    playing = torch.ones(self.width, dtype=torch.bool, device=dev)
    steps = 0
    while True:
      frames = rows["motion_times"].clone()
      rows, error = self._advance(rows, self._modes[mode])
      error = torch.where(playing, error.clamp(max=1.0), 0.0)
      key = mode * len(segs) + segs.of(torch.minimum(frames, last))
      peak.view(-1).scatter_reduce_(0, key, error, "amax")
      higher = error > worst.view(-1)[job]
      row_worst = torch.where(higher, error, worst.view(-1)[job])
      row_at = torch.where(higher, frames, at.view(-1)[job])
      worst.view(-1)[job], at.view(-1)[job] = row_worst, row_at
      playing &= (error < 1.0) & (frames < last)
      steps += 1
      if steps % REFILL_EVERY:
        continue
      free = (~playing).nonzero().squeeze(1)[: len(jobs) - taken]
      if len(free):
        job[free] = jobs[taken : taken + len(free)]
        taken += len(free)
        for name, fresh in self._start(job[free]).items():
          rows[name][free] = fresh
        last, mode = self._last[job % num_pieces], job // num_pieces
        playing[free] = True
      elif not playing.any():
        return Screened(peak, worst, at)

  def _start(self, job: torch.Tensor) -> Rows:
    """The rows that start ``job``: at its first frame, moving as the reference."""
    mode, piece = job // len(self._begin), job % len(self._begin)
    m, f, n = self._motion, self._begin[piece], len(job)
    yaw = heading_yaw(m.root_quat_w[f].float())
    linear, angular = m.root_lin_vel_w[f].float(), m.root_ang_vel_w[f].float()
    zero = torch.zeros_like(yaw)
    joints = m.joint_pos[f].float().clip(self._limits[:, 0], self._limits[:, 1])
    position = torch.stack([*m.root_pos_w[f, :2].float().T, zero + C.AGV_HEIGHT], 1)
    linear_w = torch.stack([linear[:, 0], linear[:, 1], zero], 1)
    angular_w = torch.stack([zero, zero, angular[:, 2]], 1)
    twist = [linear_w, angular_w, m.joint_vel[f].float()]
    state = torch.cat([position, yaw_quat_from_angle(yaw), joints, *twist], 1)
    forward = linear[:, 0] * yaw.cos() + linear[:, 1] * yaw.sin()
    command = torch.stack([forward, angular[:, 2]], 1) / self._gain

    env, rep = self._env, self._env.representation
    context = self._context.expand(n, -1)
    action = torch.zeros(n, C.ACT_DIM, device=f.device)
    rep_state, aux_state = rep.represent(state), rep.extract_aux_state(state)
    sensor = rep.compute_actor_sensor(
      rep_state,
      context,
      aux_state=aux_state,
      joint_state=rep.joint_state(rep_state),
      last_action=action,
    )
    history = env.history_length
    start = {
      "state": state,
      "prev_action": action,
      "motion_time": f + 1,  # the frame the first step is scored on
      "sim_ctx": context,
      "cmd_history": command.repeat(1, env.dynamics.cmd_history),
      "mode": self._modes[mode],
      "sensor_window": sensor.unsqueeze(1).expand(-1, history, -1),
      "pad_mask": torch.zeros(n, history, dtype=torch.bool, device=f.device),
    }
    env.reset(start)
    return self._rows()

  def _rows(self) -> Rows:
    """What the env holds of its rows between steps."""
    env = self._env
    names = ("aux_state", "rep_state", "last_actions", "cmd_history", "motion_times")
    names += ("_latest_sensor", "_past_sensors")
    body = {f"body_{i}": x for i, x in enumerate(env._ref_body_state)}
    goal = {"goal": env._task_goal_obs["motion"]}
    return {name: getattr(env, name).contiguous() for name in names} | body | goal

  def _step(self, rows: Rows, mode: torch.Tensor) -> tuple[Rows, torch.Tensor]:
    """One step of every row; its error as a share of the failure threshold."""
    env, rep, dynamics = self._env, self._env.representation, self._env.dynamics
    body = tuple(rows[f"body_{i}"] for i in range(4))
    env.motion_times, env.mode = rows["motion_times"], mode
    env.sim_ctx = self._context.expand(len(mode), -1)
    env._past_sensors, env._latest_sensor = (
      rows["_past_sensors"],
      rows["_latest_sensor"],
    )
    history = torch.cat([env._past_sensors, env._latest_sensor.unsqueeze(1)], 1)
    obs = build_actor_obs_td({"motion": rows["goal"]}, history, None, {"motion": mode})
    with torch.autocast(mode.device.type, torch.bfloat16, enabled=mode.is_cuda):
      action = self.actor(obs)
    action = action.float()
    env.aux_state, env.rep_state = dynamics(
      rows["rep_state"], action, rows["aux_state"], env.sim_ctx, rows["cmd_history"]
    )
    env.cmd_history = dynamics.push_cmd_history(rows["cmd_history"], action)
    env.joint_state = rep.joint_state(env.rep_state)
    env.last_actions = action
    error = rep.normalized_failure_error(env.aux_state, env.rep_state, *body[:2])
    env._compute_commands()
    env._push_sensor()
    return self._rows(), error
