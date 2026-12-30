"""MimicNow's failure-driven resets (``FailureSampler``) and the clusters of motion
types, on clips of 400, 120, 1020 and 501 frames."""

from __future__ import annotations

import pytest
import torch

from supermimic.mimicnow import failure_sampler as fs
from supermimic.mimicnow.failure_sampler import NEVER, FailureSampler
from supermimic.mimicnow.motion_types import cluster_segments
from supermimic.mimicnow.segments import Segments

ENDS = torch.tensor([400, 520, 1540, 2041])
SEGMENTS = Segments(ENDS)
FULL, THREE_POINT = 0, 1


def _sampler(num_envs: int = 4, steps: int = fs.START_STEPS, **cfg) -> FailureSampler:
  types = torch.arange(len(SEGMENTS)) % 3
  sampler = FailureSampler(SEGMENTS, types, 2, num_envs, **cfg)
  sampler.steps = steps
  return sampler


def test_segments_cut_every_clip_and_keep_its_last_frame_inside():
  segs = SEGMENTS
  assert segs.per_clip.tolist() == [8, 3, 21, 10]
  frames = torch.arange(2041)
  segment = segs.of(frames)
  assert (segment.diff() >= 0).all() and segment[-1] == len(segs) - 1
  assert (segs.clip[segment] == segs.clip_of(frames)).all()
  assert (frames >= segs.start[segment]).all()
  # 50 frames each but a clip's last segment, whose rest may be 2 to 51 long.
  sizes = torch.bincount(segment)
  assert (sizes[torch.isin(torch.arange(len(segs)), segs.first_segment)] == 50).all()
  assert sizes[segs.of(torch.tensor([2040]))] == 51
  torch.manual_seed(0)
  drawn = segs.draw_frames(torch.arange(len(segs)).repeat(500))
  assert not torch.isin(drawn, ENDS - 1).any()
  assert (segs.of(drawn) == torch.arange(len(segs)).repeat(500)).all()


def test_plain_resets_draw_every_type_alike():
  torch.manual_seed(0)
  n = 30000
  types = (torch.arange(len(SEGMENTS)) >= 40).long() + 1  # type 0 is empty
  sampler = FailureSampler(SEGMENTS, types, 2, n)
  frames, slots = sampler.starts(torch.arange(n), torch.zeros(n, dtype=torch.long))
  rare = SEGMENTS.of(frames) >= 40
  assert rare.float().mean() == pytest.approx(0.5, abs=0.02)
  assert (slots == -1).all() and (sampler.stop == NEVER).all()


def test_each_share_practises_the_failures_of_the_env_s_mode():
  torch.manual_seed(0)
  n = 40000
  sampler = _sampler(n)
  segs = SEGMENTS
  review, target = segs.of(torch.tensor(1000)), segs.of(torch.tensor(330))
  sampler.flagged[FULL, review] = True
  sampler._stats[fs.FALLS, FULL, target] = 3.0  # both reviewed and run up to
  modes = (torch.arange(n) % 2).long()
  frames, _ = sampler.starts(torch.arange(n), modes)

  other = modes == THREE_POINT  # no failures known: plain resets only
  assert (sampler.stop[other] == NEVER).all() and (sampler.target[other] == -1).all()
  run_up = sampler.target >= 0
  assert (sampler.target[run_up] == target).all()
  assert run_up[~other].float().mean() == pytest.approx(0.2, abs=0.01)
  inside = (sampler.stop < NEVER) & ~run_up
  assert inside[~other].float().mean() == pytest.approx(0.3, abs=0.01)
  # An untried run-up starts midway of the clip's run-ups, 4 segments ahead.
  assert (frames[run_up] == segs.start[target] - 4 * 50).all()
  assert (sampler.stop[run_up] == segs.start[target] + 100).all()
  # Reviews start in the segment or the one before, and end a segment later.
  started = segs.of(frames[inside])
  expected = {int(s) - back for s in (review, target) for back in (0, 1)}
  assert set(started.tolist()) == expected
  assert (sampler.stop[inside] == segs.start[started] + 100).all()
  # The rest of them, 0.3 of all, starts the two clips at their first frames.
  first = torch.isin(
    frames[~other], segs.first[segs.clip[torch.stack([review, target])]]
  )
  assert first.float().mean() == pytest.approx(0.3, abs=0.02)


def _run_up(sampler, target: int, lead: int, last: int, fell: bool) -> tuple[int, int]:
  """Env 0 runs up to ``target`` and last scores frame ``last``; its new interval."""
  sampler.target[0], sampler.lead[0], sampler.mode[0] = target, lead, FULL
  sampler.finish(torch.tensor([0]), torch.tensor([last]), torch.tensor([fell]))
  return int(sampler.lo[FULL, target]), int(sampler.hi[FULL, target])


def test_run_ups_bisect_the_distance_from_which_the_policy_fails():
  sampler = _sampler()
  target = int(SEGMENTS.of(torch.tensor(520 + 612)))  # segment 12 of the third clip
  start = int(SEGMENTS.start[target])
  assert _run_up(sampler, target, 4, start + 60, False) == (4, 9)
  assert _run_up(sampler, target, 6, start - 80, True) == (4, 6)
  assert _run_up(sampler, target, 5, start + 49, True) == (4, 5)  # in the segment
  assert _run_up(sampler, target, 5, start + 50, True) == (5, 9)  # past it: a pass
  assert _run_up(sampler, target, 3, start + 10, True) == (2, 3)  # below lo
  # Ended before the segment without a fall: nothing learned.
  assert _run_up(sampler, target, 3, start - 10, False) == (2, 3)
  # From the clip's first frame a pass closes the search: no run-up is longer.
  near = int(SEGMENTS.of(torch.tensor(400 + 119)))
  assert _run_up(sampler, near, 2, 519, False) == (2, 3)


def test_run_ups_of_one_step_to_one_target_count_together():
  sampler = _sampler()
  target = int(SEGMENTS.of(torch.tensor(1132)))
  sampler.target[:3] = target
  sampler.lead[:3] = torch.tensor([3, 7, 5])
  frames = SEGMENTS.start[target] + torch.tensor([60, -40, 60])
  sampler.finish(
    torch.arange(4), torch.cat([frames, frames[:1]]), torch.tensor([0, 1, 0, 1]).bool()
  )
  assert (int(sampler.lo[FULL, target]), int(sampler.hi[FULL, target])) == (5, 7)


def test_statistics_count_steps_falls_and_whole_episodes():
  sampler = _sampler(3, steps=0)
  sampler.mode[:] = torch.tensor([FULL, THREE_POINT, THREE_POINT])
  sampler.start[:] = torch.tensor([0, 410, 400])
  frames = torch.tensor([50, 451, 451])
  visit = sampler.visiting(frames)
  sampler.observe(
    visit,
    frames,
    torch.tensor([False, True, True]),
    torch.tensor([False, True, True]),
    torch.tensor([0.75, 1.2, 1.4]),
    torch.tensor([0.1, 0.3, 0.5]),
  )
  s, second = sampler._stats, SEGMENTS.first_segment[1] + 1
  assert s[fs.VISITS].sum() == 3 and s[fs.VISITS, FULL, 1] == 1
  assert s[fs.NEAR, FULL, 1] == pytest.approx(0.5) and s[fs.NEAR].sum() == 0.5
  assert s[fs.FALLS, THREE_POINT, second] == 2
  assert s[fs.WHOLE_FALLS, THREE_POINT, second] == 1  # env 1 started inside
  assert s[fs.WHOLE_VISITS].sum() == 2
  assert s[fs.DEFICIT, THREE_POINT, second] == pytest.approx(0.8)
  sampler.observe(
    sampler.visiting(frames),
    frames,
    *[torch.zeros(3).bool()] * 2,
    *[torch.zeros(3)] * 2,
  )
  assert s[fs.FALLS, THREE_POINT, second] == pytest.approx(2 * fs.DECAY)
  # Falls 2, visits 2 * DECAY + 2 (one step is 1/50 crossing), deficit above the mean.
  hazard = sampler._hazard()[THREE_POINT, second]
  visits = 2 * fs.DECAY + 2
  mean = 0.8 * fs.DECAY / visits
  excess = (0.8 * fs.DECAY - mean * visits) / (visits + 50)
  expected = (2 * fs.DECAY / (visits / 50 + 1) + 0.5 * excess) ** 2
  assert hazard == pytest.approx(expected, rel=1e-5)


def test_screenings_are_remembered_and_flagged_segments_are_run_up_to():
  sampler = _sampler()
  shape = sampler.flagged.shape
  for i in range(5):
    flags = torch.zeros(shape, dtype=torch.bool)
    flags[FULL, i] = True
    sampler.add_screening(torch.zeros(shape), flags)
  assert sampler.flagged[FULL].nonzero().squeeze(1).tolist() == [2, 3, 4]

  sampler._stats[fs.FALLS, FULL, 20] = 5.0
  peak = torch.zeros(shape)
  peak[FULL, 30], peak[FULL, 31] = 0.8, 0.45
  sampler.add_screening(peak, torch.zeros(shape, dtype=torch.bool))
  assert sampler._stats[fs.SCREENED, FULL, 30] == pytest.approx(0.6)
  sampler._refresh_targets()
  targets = sampler._targets[FULL, : sampler._num_targets[FULL]]
  assert targets[0] == 20 and set(targets.tolist()) == {0, 1, 2, 3, 4, 20, 30}
  # Once visited enough, only a fall keeps a flagged segment a target.
  sampler._since_flagged[FULL, 30] = fs.UNVERIFIED_STEPS
  sampler._refresh_targets()
  assert 30 not in sampler._targets[FULL, : sampler._num_targets[FULL]]


def test_reviews_prefer_the_segments_that_fail_most(monkeypatch):
  monkeypatch.setattr(fs, "MAX_REVIEW", 1)
  torch.manual_seed(0)
  sampler = _sampler()
  # Two candidates crossed 40 times from the first frame, failing 36 and 4 times.
  for segment, falls in ((5, 36.0), (6, 4.0)):
    sampler._stats[fs.FALLS, FULL, segment] = falls
    sampler._stats[fs.WHOLE_FALLS, FULL, segment] = falls
    sampler._stats[fs.WHOLE_VISITS, FULL, segment] = 40 * 50.0
  picks = []
  for _ in range(100):
    sampler._refresh_review()
    picks.append(int(sampler._review[FULL, 0]))
  assert picks.count(5) == 100 and sampler._num_review.tolist() == [1, 0]


def test_motion_types_separate_what_differs():
  frames = torch.arange(2041)
  value = (SEGMENTS.of(frames) % 2).float()

  def features(at: torch.Tensor) -> torch.Tensor:
    return torch.stack([value[at], torch.ones(len(at))], 1)

  labels = cluster_segments(features, torch.tensor([2.0, 1.0]), SEGMENTS, clusters=2)
  assert (labels[::2] == labels[0]).all() and (labels[1::2] == labels[1]).all()
  assert labels[0] != labels[1]
