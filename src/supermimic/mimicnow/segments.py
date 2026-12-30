"""The motion library cut into 1 s segments, MimicNow's reset bins."""

from __future__ import annotations

import torch

SEGMENT = 50  # control steps


class Segments:
  """Per clip its ``first`` and ``last`` frame, ``first_segment`` and ``per_clip``
  segments; per segment its ``clip`` and ``start`` frame."""

  def __init__(self, motion_ends: torch.Tensor) -> None:
    self._ends = motion_ends
    self.first = torch.cat([motion_ends.new_zeros(1), motion_ends[:-1]])
    self.last = motion_ends - 1
    # A clip's last frame belongs to the segment before it: no episode starts there.
    self.per_clip = (self.last - self.first - 1).clamp(min=0) // SEGMENT + 1
    self.first_segment = self.per_clip.cumsum(0) - self.per_clip
    clips = torch.arange(len(motion_ends), device=motion_ends.device)
    self.clip = torch.repeat_interleave(clips, self.per_clip)
    within = torch.arange(len(self), device=clips.device)
    within = within - self.first_segment[self.clip]
    self.start = self.first[self.clip] + within * SEGMENT

  def __len__(self) -> int:
    return len(self.clip)

  def clip_of(self, frames: torch.Tensor) -> torch.Tensor:
    return torch.searchsorted(self._ends, frames, right=True)

  def of(self, frames: torch.Tensor) -> torch.Tensor:
    """The segment each frame lies in."""
    clip = self.clip_of(frames)
    within = (frames - self.first[clip]) // SEGMENT
    return self.first_segment[clip] + torch.minimum(within, self.per_clip[clip] - 1)

  def draw_frames(self, segments: torch.Tensor) -> torch.Tensor:
    """A uniform frame of each segment, never a clip's last."""
    start = self.start[segments]
    width = torch.minimum(start + SEGMENT, self.last[self.clip[segments]]) - start
    return start + (torch.rand(len(start), device=start.device) * width).long()
