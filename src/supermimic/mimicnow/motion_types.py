"""Types of motion: clusters of the library's 1 s segments, for resets that draw every
type alike however often the library shows it.

From ``reference_rarity`` in MimicNow's ``failure_segment_reset.py`` (Apache License
2.0); changed: the features are the caller's and are read in chunks, a large library's
segment index being computed rather than stored per frame.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from supermimic.mimicnow.segments import Segments

CHUNK = 1 << 20  # frames, or segments, at a time


@torch.no_grad()
def cluster_segments(
  features: Callable[[torch.Tensor], torch.Tensor],
  weights: torch.Tensor,
  segments: Segments,
  clusters: int = 1024,
  iterations: int = 12,
) -> torch.Tensor:
  """k-means label of every segment by its mean ``features(frames)``, ``(n, F)``, each
  at unit variance over the segments times its weight in ``weights``."""
  dev, count = segments.start.device, len(segments)
  total = torch.zeros(count, len(weights) + 1, device=dev)
  num_frames = int(segments.last[-1]) + 1
  for begin in range(0, num_frames, CHUNK):
    frames = torch.arange(begin, min(begin + CHUNK, num_frames), device=dev)
    x = features(frames).float()
    total.index_add_(0, segments.of(frames), torch.cat([x, x.new_ones(len(x), 1)], 1))
  x = total[:, :-1] / total[:, -1:]
  x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6) * weights
  generator = torch.Generator().manual_seed(0)
  k = min(clusters, count)
  centers = x[torch.randperm(count, generator=generator)[:k].to(dev)]
  for _ in range(iterations):
    labels = torch.cat([torch.cdist(c, centers).argmin(1) for c in x.split(CHUNK // 8)])
    size = torch.bincount(labels, minlength=k)
    centers = torch.zeros_like(centers).index_add_(0, labels, x)
    centers /= size.clamp(min=1).unsqueeze(1)
    empty = (size == 0).nonzero().squeeze(1)
    drawn = torch.randint(count, (len(empty),), generator=generator).to(dev)
    centers[empty] = x[drawn]
  return labels
