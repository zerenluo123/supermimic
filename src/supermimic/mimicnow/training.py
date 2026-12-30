"""MimicNow's part of the training loop: what happens between the simulator and the
learners. Follows its ``train.py`` (Apache License 2.0), for the G1-D."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from supermimic.g1d.env_cfg import FAILURE_RULES, _step_terms
from supermimic.mimicnow.carried_states import CarriedStates
from supermimic.mimicnow.failure_sampler import FailureSampler
from supermimic.mimicnow.motion_types import cluster_segments
from supermimic.mimicnow.screening import Screening
from supermimic.mimicnow.segments import Segments
from supermimic.utils.distributed import is_main

if TYPE_CHECKING:
  from supermimic.runners.supermimic_runner import SuperMimicRunner


@dataclass
class MimicNowCfg:
  failure_resets: bool = False
  """Resets go to the segments where the policy fails (``FailureSampler``) and resume
  from states it reached itself (``CarriedStates``), instead of ``sampling_mode``'s."""
  review_share: float = 0.6
  run_up_share: float = 0.2
  screening: bool = False
  """The policy plays the library in the world model again and again, and the segments
  where it nearly fails are reviewed (``Screening``); needs ``failure_resets``."""
  t1: float = 0.55
  """Share of the run at which the screenings begin. MimicNow waits until the clips that
  still fail in training fall to 82% of their peak, at 480 to 504 s of its 900 s; on the
  G1-D, loaded and randomized, a fully trained policy still counts 78%."""
  screen_every: float = 0.1
  """Share of the run between screenings (MimicNow: 60 s after the last, 0.1 of its
  900 s from one to the next)."""
  screen_payload: float = 2.0
  """Load at each wrist (kg) while screening."""
  screen_width: int = 16384
  """Pieces played at a time (MimicNow: 32768): the memory it takes, not the result."""
  screen_trial: int = 0
  """Step of an extra screening whose result is thrown away, so that a card without the
  memory for one stops the run early; 0: none."""
  review_error: float = 0.6
  """Largest error of a piece, as a share of the failure threshold, above which it is
  reviewed."""


class MimicNow:
  def __init__(self, cfg: MimicNowCfg, runner: SuperMimicRunner) -> None:
    if cfg.screening and not cfg.failure_resets:
      raise ValueError("MimicNow's screening needs its failure_resets")
    self.cfg = cfg
    self._env = runner.env.unwrapped
    self._total_steps = runner.cfg.max_iterations
    self._next_screening = max(1, round(cfg.t1 * self._total_steps))
    self.sampler: FailureSampler | None = None
    self.screening: Screening | None = None
    self._logs: dict[str, float | torch.Tensor] = {}
    if not cfg.failure_resets:
      return
    motion, command = runner.motion, runner.motion_cmd
    segments = Segments(motion.motion_ends)
    self.sampler = command.practice = FailureSampler(
      segments,
      cluster_segments(*_motion_features(motion), segments),
      max(len(command.mode_table), 1),
      self._env.num_envs,
      cfg.review_share,
      cfg.run_up_share,
      CarriedStates(self._env),
    )
    rules, rewards = self._env.cfg.terminations, self._env.reward_manager
    limits = [rules[r].params["threshold"] if r in rules else 0 for r in FAILURE_RULES]
    weights = [rewards.get_term_cfg(name).weight for name in rewards.active_terms]
    dev = segments.start.device
    self._per_limit = torch.tensor([1 / x if x else 0.0 for x in limits], device=dev)
    self._tracked = torch.tensor([w > 0 for w in weights], device=dev)
    self._most = sum(w for w in weights if w > 0)
    if cfg.screening:
      self.screening = Screening(
        self._env,
        runner.wm_env,
        runner.policy_learner.actor,
        runner.sim_context,
        segments,
        command.mode_table,
        cfg.screen_payload,
        cfg.screen_width,
      )

  # ------------------------------------------------------------ every simulator step

  def before_step(self, step: int) -> None:
    """Screen the library when it is due."""
    if self.screening is None:
      return
    if step == self.cfg.screen_trial != 0:
      self._screen(step, trial=True)
    if step >= self._next_screening:
      self._next_screening += round(self.cfg.screen_every * self._total_steps)
      self._screen(step)

  def _screen(self, step: int, trial: bool = False) -> None:
    assert self.screening is not None and self.sampler is not None
    start = time.time()
    screened = self.screening.run()
    flags = screened.flags(self.cfg.review_error, self.sampler.segments)
    if not trial:
      self.sampler.add_screening(screened.peak, flags)
    failing = (screened.worst > self.cfg.review_error).float().mean()
    self._logs["Screen/near_failure"] = failing
    self._logs["Screen/failure"] = (screened.worst >= 1).float().mean()
    self._logs["Screen/seconds"] = time.time() - start
    gc.collect()  # what compiling the step left behind still holds rows
    torch.cuda.empty_cache()
    if is_main():
      print(
        f"[INFO] Step {step}: {'tried to screen' if trial else 'screened'} the library in "
        f"{time.time() - start:.0f} s, {100 * float(failing):.1f}% of the pieces above "
        f"{self.cfg.review_error:g} of a failure threshold"
      )

  def before_env_step(self, frames: torch.Tensor) -> None:
    if self.sampler is not None:
      self._visit = self.sampler.visiting(frames)

  def after_env_step(self, frames: torch.Tensor) -> None:
    """Read the step scored on ``frames``, once it is in the replay buffer."""
    if self.sampler is None:
      return
    manager = self._env.termination_manager
    fell, done = manager.terminated, manager.dones
    error = (_step_terms(self._env)["failure"] * self._per_limit).amax(1)
    earned = self._env.reward_manager._step_reward.clamp(min=0) * self._tracked
    deficit = 1 - earned.sum(1) / self._most
    self.sampler.observe(self._visit, frames, fell, done, error, deficit)

  def logs(self) -> dict[str, float | torch.Tensor]:
    logs = dict(self._logs)
    if self.sampler is not None:
      logs |= self.sampler.stats()
    return logs


def _motion_features(motion):
  """The G1-D's counterpart of the reference features MimicNow clusters: the column's
  height and speed and the chassis's speed and turning at twice the weight, and the
  upper joints."""

  def features(frames: torch.Tensor) -> torch.Tensor:
    joints = motion.joint_pos[frames]
    drive = motion.root_lin_vel_w[frames, :2].float().norm(dim=1, keepdim=True)
    turn = motion.root_ang_vel_w[frames, 2:3]
    column = [joints[:, :1], motion.joint_vel[frames, :1]]
    return torch.cat([x.float() for x in (*column, drive, turn, joints[:, 1:])], 1)

  weights = torch.ones(motion.joint_pos.shape[1] + 3, device=motion.joint_pos.device)
  weights[:4] = 2.0
  return features, weights
