"""Carried states: resets that resume from what the policy itself reached.

From MimicNow's ``masked_reset.py`` (Apache License 2.0); changed: the state is the
G1-D plant's, chassis response included, and kept per goal mode, at full precision. An
episode that descends from its clip's first frame stores its state as it enters each 1 s
segment. A reset into that segment then resumes from there rather than from the
reference, so a short practice episode carries the drift built up since the clip began,
as the evaluation's does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

SLOTS = 1 << 17  # the (mode, segment)s share them by their remainder; the newest stays


class CarriedStates:
  def __init__(self, env: ManagerBasedRlEnv) -> None:
    self._robot = env.scene["robot"]
    self._actions = env.action_manager
    self._term = env.action_manager.get_term("joint_pos")
    n, dev = env.num_envs, env.device
    self._envs = torch.arange(n, device=dev)
    # One more slot takes the writes of the envs that store nothing.
    self._rows = torch.zeros(SLOTS + 1, self._read().shape[1], device=dev)
    self._keys = torch.full((SLOTS + 1,), -1, device=dev)
    self._frames = torch.zeros(SLOTS + 1, dtype=torch.long, device=dev)

  def _read(self) -> torch.Tensor:
    data = self._robot.data
    plant = self._term.plant_state()
    return torch.cat([data.joint_pos, data.joint_vel, self._actions.action, plant], 1)

  def store(self, keys: torch.Tensor, frames: torch.Tensor, mask: torch.Tensor) -> None:
    """Keep the present states of the envs in ``mask``, reached at ``frames``."""
    slots = torch.where(mask, keys % SLOTS, SLOTS)
    writer = self._envs.new_full((SLOTS + 1,), -1)
    writer.scatter_reduce_(0, slots, self._envs, "amax")
    slots = torch.where(writer[slots] == self._envs, slots, SLOTS)
    self._rows.index_copy_(0, slots, self._read())
    self._keys.index_copy_(0, slots, keys)
    self._frames.index_copy_(0, slots, frames)

  def find(
    self, keys: torch.Tensor, frames: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """The slots holding a state of ``keys`` reached at or before ``frames`` (-1: none),
    and the frames they were reached at."""
    slots = keys % SLOTS
    saved = self._frames[slots]
    held = (self._keys[slots] == keys) & (saved <= frames)
    return torch.where(held, slots, -1), saved

  def restore(self, env_ids: torch.Tensor, slots: torch.Tensor) -> None:
    """Put the envs whose slot is not -1 into its state, after they were reset."""
    held = slots >= 0
    env_ids, rows = env_ids[held], self._rows[slots[held]]
    if not len(env_ids):
      return
    joints = self._robot.data.joint_pos.shape[1]
    actions = self._actions.action.shape[1]
    sizes = [joints, joints, actions, rows.shape[1] - 2 * joints - actions]
    pos, vel, action, plant = rows.split(sizes, dim=1)
    self._robot.write_joint_state_to_sim(pos, vel, env_ids=env_ids)
    self._actions.action[env_ids] = action
    self._term.set_plant_state(env_ids, action, plant)
