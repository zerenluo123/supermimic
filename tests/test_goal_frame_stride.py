"""The goal window's frame stride: 5 by default, 1 for PartyMimic's next 10 frames."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from supermimic.representations import (
  GOAL_FRAME_STRIDE,
  goal_frame_stride,
  goal_window_indices,
  set_goal_frame_stride,
)
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg

# Two clips: frames 0..59 and 60..99.
MOTION = SimpleNamespace(motion_ends=torch.tensor([60, 100]))


@pytest.fixture(autouse=True)
def _restore_stride():
  yield
  set_goal_frame_stride(GOAL_FRAME_STRIDE)


def test_default_window_is_strided_by_five():
  assert goal_frame_stride() == SuperMimicRunnerCfg().goal_frame_stride == 5
  idx = goal_window_indices(MOTION, torch.tensor([0, 30, 70]))
  assert idx[0].tolist() == list(range(0, 50, 5))
  assert idx[1].tolist() == list(range(30, 60, 5)) + [59] * 4  # clamped to the clip
  assert idx[2].tolist() == list(range(70, 100, 5)) + [99] * 4


def test_stride_one_is_the_next_ten_frames():
  set_goal_frame_stride(1)
  idx = goal_window_indices(MOTION, torch.tensor([0, 55, 95]))
  assert idx[0].tolist() == list(range(10))
  assert idx[1].tolist() == list(range(55, 60)) + [59] * 5
  assert idx[2].tolist() == list(range(95, 100)) + [99] * 5


def test_stride_must_be_positive():
  with pytest.raises(ValueError, match="at least 1"):
    set_goal_frame_stride(0)


def test_runs_saved_before_the_field_load_with_stride_five():
  raw = {
    k: v for k, v in vars(SuperMimicRunnerCfg()).items() if k != "goal_frame_stride"
  }
  raw["policy"] = vars(raw["policy"])
  assert load_runner_cfg({"runner_cfg": raw}).goal_frame_stride == 5
