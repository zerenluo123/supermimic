"""The bookkeeping of ``Screening``: which pieces are played, and what is kept of them,
against playing every piece by itself."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from supermimic.mimicnow.screening import REFILL_EVERY, Screened, Screening, pieces
from supermimic.mimicnow.segments import Segments

ENDS = torch.tensor([400, 520, 1540, 2041])
SEGMENTS = Segments(ENDS)


def test_pieces_cover_the_clips_with_a_run_up():
  begin, last = pieces(SEGMENTS)
  assert begin.tolist() == [0, 400, 520, 920, 1420, 1540]
  assert last.tolist() == [399, 519, 1019, 1519, 1539, 2040]


def _screening(errors: torch.Tensor, width: int) -> Screening:
  """One whose step only looks up ``errors[mode, frame]``."""
  s = Screening.__new__(Screening)
  s.segments, s._modes = SEGMENTS, torch.eye(len(errors))
  s._begin, s._last = pieces(SEGMENTS)
  s.width = min(width, len(errors) * len(s._begin))
  s.steps = 0

  def start(job):
    frames = s._begin[job % len(s._begin)] + 1
    return {"motion_times": frames, "mode": job // len(s._begin)}

  def advance(rows, mode):
    s.steps += 1
    assert torch.equal(mode.argmax(1), rows["mode"])
    frames = rows["motion_times"].clamp(max=errors.shape[1] - 1)
    rows = {"motion_times": rows["motion_times"] + 1, "mode": rows["mode"].clone()}
    return rows, errors[mode.argmax(1), frames]

  s._start, s._advance = start, advance
  return s


@pytest.mark.parametrize("width", [1, 5, 100])
def test_every_piece_is_played_until_it_fails_or_ends(width):
  torch.manual_seed(width)
  errors = 0.9 * torch.rand(2, 2041)
  errors[0, [250, 1100, 1430]] = 1.3
  errors[1, [401, 1039]] = 1.0
  screening = _screening(errors, width)
  screened = screening._play()

  begin, last = pieces(SEGMENTS)
  peak = torch.zeros(2, len(SEGMENTS))
  for mode in range(2):
    for piece in range(len(begin)):
      worst, at = 0.0, 0
      for frame in range(int(begin[piece]) + 1, int(last[piece]) + 1):
        error = min(float(errors[mode, frame]), 1.0)
        segment = SEGMENTS.of(torch.tensor(frame))
        peak[mode, segment] = max(peak[mode, segment], error)
        if error > worst:
          worst, at = error, frame
        if error >= 1:
          break
      assert float(screened.worst[mode, piece]) == pytest.approx(worst)
      assert int(screened.at[mode, piece]) == at
  torch.testing.assert_close(screened.peak, peak)
  longest = int((last - begin).max())
  if width == 100:
    assert screening.steps <= longest + REFILL_EVERY


def test_a_pass_leaves_the_networks_and_its_env_as_they_were():
  """Compiled code notices more than values: where an attribute is found, too."""

  class Representation(torch.nn.Module):
    actor_goal_noise = True

    def __init__(self):
      super().__init__()
      self.register_buffer("_proprio_noise_bounds", torch.ones(3))

  rep, actor, dynamics = Representation(), torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
  env = SimpleNamespace(representation=rep, dynamics=dynamics)
  s = Screening.__new__(Screening)
  s._env, s.actor, s._empty = env, actor.eval(), set(vars(env))

  def play():
    assert not (rep.actor_goal_noise or rep.training or rep._proprio_noise_bounds.any())
    env.rep_state = torch.zeros(5)  # its rows

  s._play = play
  before = set(vars(rep))
  s.run()
  assert set(vars(rep)) == before and rep.actor_goal_noise
  assert rep.training and dynamics.training and not actor.training
  assert rep._proprio_noise_bounds.all() and not hasattr(env, "rep_state")


def test_flags_are_where_the_pieces_near_failure_peak():
  worst = torch.tensor([[0.7, 0.2, 0.6, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
  at = torch.tensor([[130, 450, 600, 0, 0, 0], [0, 519, 0, 0, 0, 0]])
  flags = Screened(torch.zeros(2, len(SEGMENTS)), worst, at).flags(0.6, SEGMENTS)
  # Segment 2 of the first clip; the last one of the second, its last frame's.
  assert flags.nonzero().tolist() == [[0, 2], [1, 8 + 2]]
