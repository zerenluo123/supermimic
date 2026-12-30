"""Failure-driven resets: review of the segments where the policy fails, and run-ups to
them.

From MimicNow's ``failure_segment_reset.py`` and ``training_reset.py`` (Apache License
2.0). Changed: every statistic is kept per goal mode, an env drawing its mode first and
then a start among that mode's failures; mirrored clips do not share statistics (the
packed library deals a clip and its mirror to different cards); and a run-up's outcome is
read before its env draws the next target, as the paper has it (the released code reads
it after).

Decayed statistics per 1 s segment tell where the policy fails. Of the resets

* ``review_share`` review a segment that the last screenings flagged or
  the simulator recently saw a fall in. Every 8 steps each of these draws a fall rate
  from its Beta posterior, and the 1024 highest are reviewed alike. Half of the reviews
  start the clip at its first frame, as the evaluation does; the others start in the
  segment or the one before it and end a segment later.
* ``run_up_share`` run up to a segment with recent falls, or one that was flagged and
  hardly visited since. A bisection finds the distance: ``lo`` is the longest run-up (in
  segments) known to pass, ``hi`` the shortest known to fail. They end a segment after it.
* the rest draw a type of motion uniformly, then one of its segments.
"""

from __future__ import annotations

from collections import deque

import torch

from supermimic.mimicnow.carried_states import CarriedStates
from supermimic.mimicnow.segments import SEGMENT, Segments

DECAY = 0.9995  # per control step, of every statistic
START_STEPS = 1000  # control steps of plain resets before the first review
REVIEW_EVERY, TARGETS_EVERY = 8, 50  # control steps between refreshes
MAX_REVIEW, MAX_TARGETS = 1024, 512  # segments practised at a time, per mode
MAX_LEAD = 8  # longest run-up, in segments
UNVERIFIED_STEPS = 100  # visits from which a flagged segment needs falls as a target
NEAR_MISS = 0.5  # share of its threshold from which an error is a near miss
SCREENINGS = 3  # the last ones, whose flags count
NEVER = 1 << 60
BRANCHES = ("types", "first_frame", "inside", "run_up")
# Rows of the statistics; WHOLE_*: of the episodes from their clip's first frame.
FALLS, WHOLE_FALLS, VISITS, WHOLE_VISITS, DEFICIT, NEAR, SCREENED = range(7)


class FailureSampler:
  def __init__(
    self,
    segments: Segments,
    types: torch.Tensor,
    num_modes: int,
    num_envs: int,
    review_share: float = 0.6,
    run_up_share: float = 0.2,
    carried: CarriedStates | None = None,
  ) -> None:
    self.segments, self.carried = segments, carried
    self.review_share, self.run_up_share = review_share, run_up_share
    self.steps = 0
    self._refreshed = {"review": -NEVER, "targets": -NEVER}  # at which step
    self.device = dev = segments.start.device
    self._by_type = torch.argsort(types)
    size = torch.bincount(types)
    self._type_start = (size.cumsum(0) - size)[size > 0]
    self._type_size = size[size > 0]

    shape = (num_modes, len(segments))
    self._stats = torch.zeros(7, *shape, device=dev)
    self._since_flagged = torch.full(shape, torch.inf, device=dev)
    self.flagged = torch.zeros(shape, dtype=torch.bool, device=dev)
    self._screenings: deque[torch.Tensor] = deque(maxlen=SCREENINGS)
    self._review = torch.zeros(num_modes, MAX_REVIEW, dtype=torch.long, device=dev)
    self._targets = torch.zeros(num_modes, MAX_TARGETS, dtype=torch.long, device=dev)
    self._num_review = torch.zeros(num_modes, dtype=torch.long, device=dev)
    self._num_targets = torch.zeros(num_modes, dtype=torch.long, device=dev)
    self.lo = torch.full(shape, -1, dtype=torch.int8, device=dev)
    self.hi = torch.full(shape, MAX_LEAD + 1, dtype=torch.int8, device=dev)

    # The episode of each env: its first frame, mode, the frame that ends it, whether it
    # descends from its clip's first frame, and its run-up's target (-1: none) and length.
    self.start = torch.zeros(num_envs, dtype=torch.long, device=dev)
    self.mode = torch.zeros(num_envs, dtype=torch.long, device=dev)
    self.stop = torch.full((num_envs,), NEVER, device=dev)
    self.descends = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    self.target = torch.full((num_envs,), -1, device=dev)
    self.lead = torch.zeros(num_envs, dtype=torch.long, device=dev)
    self._drawn = torch.zeros(len(BRANCHES) + 1, device=dev)  # and resumed states

  # ------------------------------------------------------------------- resets

  def due(self, frames: torch.Tensor) -> torch.Tensor:
    """Which envs' practice episodes end with the step scored on ``frames``."""
    return frames + 1 >= self.stop

  @torch.no_grad()
  def starts(
    self, env_ids: torch.Tensor, modes: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """The frames ``env_ids`` start from in goal modes ``modes``, and the slots of the
    carried states they resume from (-1: from the reference)."""
    segs, count, dev = self.segments, len(env_ids), self.device

    def chance(p: float) -> torch.Tensor:
      return torch.rand(count, device=dev) < p

    kind = torch.randint(len(self._type_size), (count,), device=dev)
    within = torch.rand(count, device=dev) * self._type_size[kind]
    frames = segs.draw_frames(self._by_type[self._type_start[kind] + within.long()])
    branch = torch.zeros(count, dtype=torch.long, device=dev)
    target, lead = torch.full_like(branch, -1), torch.zeros_like(branch)
    stop = torch.full_like(branch, NEVER)
    if self.steps >= START_STEPS:
      self._refresh()
      draw = torch.rand(count, device=dev)

      segment, listed = self._pick(self._review, self._num_review, modes)
      review = listed & (draw < self.review_share)
      before = (segment - 1).clamp(min=0)
      back = chance(0.5) & (segs.clip[before] == segs.clip[segment])
      segment = torch.where(back, before, segment)
      whole = chance(0.5)
      first = segs.first[segs.clip[segment]]
      begin = torch.where(whole, first, segs.draw_frames(segment))
      frames = torch.where(review, begin, frames)
      after = segs.start[segment] + 2 * SEGMENT
      stop = torch.where(review & ~whole, after, stop)
      branch = torch.where(review, torch.where(whole, 1, 2), branch)

      aim, aimed = self._pick(self._targets, self._num_targets, modes)
      run_up = listed & aimed & ~review
      run_up &= draw < self.review_share + self.run_up_share
      lo, hi = self.lo[modes, aim].long(), self.hi[modes, aim].long()
      length = torch.where(hi - lo > 1, (lo + hi) // 2, hi).clamp(0, MAX_LEAD)
      length = torch.minimum(length, aim - segs.first_segment[segs.clip[aim]])
      frames = torch.where(run_up, segs.start[aim - length], frames)
      stop = torch.where(run_up, segs.start[aim] + 2 * SEGMENT, stop)
      target = torch.where(run_up, aim, target)
      lead = torch.where(run_up, length, lead)
      branch = torch.where(run_up, 3, branch)

    whole = frames == segs.first[segs.clip_of(frames)]
    slots = torch.full_like(branch, -1)
    if self.carried is not None:
      slots, saved = self.carried.find(self._key(modes, segs.of(frames)), frames)
      slots = torch.where(whole, -1, slots)
      frames = torch.where(slots >= 0, saved, frames)
    self._drawn[:-1].index_add_(0, branch, torch.ones_like(frames, dtype=torch.float))
    self._drawn[-1] += (slots >= 0).sum()
    self.start[env_ids], self.mode[env_ids], self.stop[env_ids] = frames, modes, stop
    self.descends[env_ids] = whole | (slots >= 0)
    self.target[env_ids], self.lead[env_ids] = target, lead
    return frames, slots

  def _pick(
    self, table: torch.Tensor, counts: torch.Tensor, modes: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """A uniform entry of each mode's row of ``table``, and whether it has any."""
    n = counts[modes]
    return table[modes, (torch.rand(len(n), device=n.device) * n).long()], n > 0

  def _key(self, modes: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
    return modes * len(self.segments) + segments

  # ----------------------------------------------------------------- outcomes

  @torch.no_grad()
  def finish(
    self, env_ids: torch.Tensor, frames: torch.Tensor, fell: torch.Tensor
  ) -> None:
    """Read the run-ups that end in ``env_ids``: ``frames`` are the reference frames
    their last step was scored on, ``fell`` whether it failed there. Moves their targets'
    intervals as MimicNow's ``_observe_reverse``: a pass raises ``lo``, and re-opens the
    search above when it reaches ``hi``; from the clip's first frame, where no run-up is
    longer, it closes the search. A fall lowers ``hi``, and ``lo`` below it."""
    ran = self.target[env_ids] >= 0
    env_ids, frames, fell = env_ids[ran], frames[ran], fell[ran]
    if not len(env_ids):
      return
    segs, top = self.segments, MAX_LEAD + 1
    target, lead = self.target[env_ids], self.lead[env_ids]
    end = torch.minimum(segs.start[target] + SEGMENT, segs.last[segs.clip[target]] + 1)
    passed = frames + (~fell).long() >= end
    fell = fell & ~passed

    keys, at = torch.unique(self._key(self.mode[env_ids], target), return_inverse=True)
    lo, hi = self.lo.view(-1)[keys].long(), self.hi.view(-1)[keys].long()
    best = torch.full_like(lo, -1)
    best.scatter_reduce_(0, at, torch.where(passed, lead, -1), "amax")
    worst = torch.full_like(hi, top)
    worst.scatter_reduce_(0, at, torch.where(fell, lead, top), "amin")
    segment = keys % len(segs)
    room = segment - segs.first_segment[segs.clip[segment]]
    lo_p = torch.maximum(lo, best)
    hi_p = torch.where(best >= room, lo_p + 1, torch.where(hi <= lo_p, top, hi))
    lo, hi = torch.where(best >= 0, lo_p, lo), torch.where(best >= 0, hi_p, hi)
    hi_f = torch.minimum(hi, worst)
    lo_f = torch.where(lo >= hi_f, hi_f - 1, lo)
    lo, hi = torch.where(worst < top, lo_f, lo), torch.where(worst < top, hi_f, hi)
    self.lo.view(-1)[keys], self.hi.view(-1)[keys] = (
      lo.to(torch.int8),
      hi.to(torch.int8),
    )

  @torch.no_grad()
  def visiting(self, frames: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """What each env's coming step, scored on ``frames``, visits: its (mode, segment)
    key, whether its episode began at the clip's first frame, and whether its state will
    be one to carry (it descends from there and enters a segment)."""
    segment = self.segments.of(frames)
    first = self.segments.first[self.segments.clip[segment]]
    enters = (
      self.descends & (frames == self.segments.start[segment]) & (frames != first)
    )
    return self._key(self.mode, segment), self.start == first, enters

  @torch.no_grad()
  def observe(
    self,
    visit: tuple[torch.Tensor, ...],
    frames: torch.Tensor,
    fell: torch.Tensor,
    done: torch.Tensor,
    error: torch.Tensor,
    deficit: torch.Tensor,
  ) -> None:
    """Count one control step: ``visit`` and ``frames`` from before it (``visiting``),
    whether it ended the episode and by a fall, its failure ``error`` as a share of the
    threshold, and the share of the tracking reward it missed."""
    key, whole, enters = visit
    near = ((error - NEAR_MISS) / (1 - NEAR_MISS)).clamp(0, 1) * ~fell
    ones = torch.ones_like(near)
    rows = [fell, fell & whole, ones, whole, deficit.clamp(0, 1), near]
    self._stats.mul_(DECAY)
    self._stats[:SCREENED].flatten(1).index_add_(
      1, key, torch.stack([r.float() for r in rows])
    )
    self._since_flagged.view(-1).index_add_(0, key, ones)
    if self.carried is not None:
      self.carried.store(key, frames, enters & ~done)
    self.steps += 1

  @torch.no_grad()
  def add_screening(self, peak: torch.Tensor, flags: torch.Tensor) -> None:
    """Read a screening of the library in the world model: ``peak`` is each (mode,
    segment)'s largest error as a share of the threshold, a predicted fall from 1 on;
    those in ``flags`` are reviewed, with the ones of the screenings before it."""
    self._stats[SCREENED] += ((peak - NEAR_MISS) / (1 - NEAR_MISS)).clamp(0, 1)
    self._screenings.append(flags)
    self.flagged = torch.stack(list(self._screenings)).any(0)
    self._since_flagged.masked_fill_(flags | (peak > NEAR_MISS), 0.0)

  # ------------------------------------------------------- what is practised next

  def _hazard(self) -> torch.Tensor:
    """Per (mode, segment) the falls per crossing (one crossing before the first
    shrinks single samples), the near misses and the tracking reward missed beyond the
    mode's mean, squared."""
    s = self._stats
    crossings = s[VISITS] / SEGMENT + 1
    mean = s[DEFICIT].sum(1, True) / s[VISITS].sum(1, True).clamp_min(1e-30)
    excess = (s[DEFICIT] - mean * s[VISITS]).clamp(min=0) / (s[VISITS] + SEGMENT)
    falls = s[FALLS] + s[SCREENED] + s[NEAR] / SEGMENT
    return (falls / crossings + 0.5 * excess).square()

  def _refresh(self) -> None:
    if self.steps - self._refreshed["review"] >= REVIEW_EVERY:
      self._refresh_review()
      self._refreshed["review"] = self.steps
    if self.steps - self._refreshed["targets"] >= TARGETS_EVERY:
      self._refresh_targets()
      self._refreshed["targets"] = self.steps

  def _refresh_review(self) -> None:
    """Thompson sampling: per candidate a fall rate drawn from its Beta posterior, the
    prior one crossing at the mode's pooled rate. Every fall counts; a pass only counts
    if its episode began at the clip's first frame."""
    s = self._stats
    for m, candidates in enumerate(self.flagged | (s[FALLS] >= 0.5)):
      ids = candidates.nonzero().squeeze(1)
      falls = s[FALLS, m, ids]
      n = s[WHOLE_VISITS, m, ids] / SEGMENT
      n = n + (falls - s[WHOLE_FALLS, m, ids]).clamp(min=0)
      rate = (falls.sum() / n.sum().clamp_min(1e-9)).clamp(1e-4, 1 - 1e-4)
      count = min(MAX_REVIEW, len(ids))
      if count:
        alpha = (falls + rate).clamp_min(1e-3)
        beta = ((n + 1 - falls).clamp(min=0) + 1 - rate).clamp_min(1e-3)
        drawn = torch.distributions.Beta(alpha, beta).sample()
        self._review[m, :count] = ids[drawn.topk(count).indices]
      self._num_review[m] = count

  def _refresh_targets(self) -> None:
    """The segments run up to: those with recent falls, by their number, then the flagged
    ones hardly visited since, by hazard; without any recent fall the highest hazards.
    Targets whose search is under way stay, up to half of the places."""
    hazard = self._hazard()
    for m in range(len(hazard)):
      falls, score = self._stats[FALLS, m], hazard[m]
      count = min(MAX_TARGETS, len(score))
      recent = falls >= 1
      if recent.any():
        flagged = (self._since_flagged[m] < UNVERIFIED_STEPS) & ~recent
        rest = torch.where(flagged, score.clamp_min(1e-12), 0.0)
        score = torch.where(recent, falls + score.max() + 1, rest)
        count = min(count, int((recent | flagged).sum()))
      keep = self._targets[m, : int(self._num_targets[m])]
      lo, hi = self.lo[m, keep], self.hi[m, keep]
      searching = ((lo >= 0) | (hi <= MAX_LEAD)) & (hi - lo > 1)
      keep = keep[searching][: count // 2]
      top = score.topk(min(count + len(keep), len(score))).indices
      top = torch.cat([keep, top[~torch.isin(top, keep)]])[:count]
      self._targets[m, : len(top)] = top
      self._num_targets[m] = len(top)

  def stats(self) -> dict[str, torch.Tensor]:
    """Shares of the branches, and of resumed carried states, among the resets since the
    last call, and how many segments are under review and flagged."""
    share = self._drawn / self._drawn[:-1].sum().clamp(min=1)
    self._drawn.zero_()
    names = [f"Practice/{name}" for name in (*BRANCHES, "carried")]
    logs = dict(zip(names, share, strict=True))
    logs["Practice/candidates"] = (self.flagged | (self._stats[FALLS] >= 0.5)).sum()
    logs["Practice/flagged"] = self.flagged.sum()
    logs["Practice/falling"] = (self._stats[FALLS] >= 1).sum()
    return logs
