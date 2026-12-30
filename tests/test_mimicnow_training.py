"""When ``MimicNow`` screens the library."""

from __future__ import annotations

from functools import partial
from unittest.mock import MagicMock

import pytest
import torch

from supermimic.mimicnow.training import MimicNow, MimicNowCfg


def _mimicnow(steps: int, **cfg) -> MimicNow:
  """One without a sampler or a world model, for a run of ``steps`` steps."""
  runner = MagicMock()
  runner.cfg.max_iterations = steps
  m = MimicNow(MimicNowCfg(**cfg), runner)
  m._screen = MagicMock()
  return m


def test_screenings_begin_at_t1_and_follow_every_tenth_of_the_run():
  m = _mimicnow(1000)
  m.screening = MagicMock()
  for step in range(1000):
    m.before_step(step)
  assert [c.args[0] for c in m._screen.call_args_list] == [550, 650, 750, 850, 950]


def test_a_trial_screening_comes_early_and_marks_nothing():
  m = _mimicnow(1000, screen_trial=30)
  screened = MagicMock()
  screened.worst = torch.tensor([[1.0, 0.2]])
  m.screening, m.sampler = MagicMock(run=lambda: screened), MagicMock()
  m._screen = partial(MimicNow._screen, m)
  marked = []
  for step in range(700):
    m.before_step(step)
    marked.append(m.sampler.add_screening.call_count)
  assert marked[30] == marked[549] == 0 and marked[550] == 1 and marked[699] == 2


def test_screening_needs_the_failure_resets():
  with pytest.raises(ValueError, match="failure_resets"):
    _mimicnow(1000, screening=True)
