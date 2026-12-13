"""Skip battle-timer OCR on frames whose value the capture clock pins exactly.

The elapsed-seconds timer the author OCR produces satisfies
``timer(c) = floor(c - theta)`` for an unknown offset ``theta`` between the
host capture clock and the game clock (measured slope 1.003 over a match).
Each real OCR read ``(c, v)`` bounds ``theta`` to ``(c - v - 1, c - v]``;
intersecting recent reads narrows it.  A later frame's value is *predicted*
only when every ``theta`` still allowed, widened by a capture-jitter margin,
gives the same integer; otherwise the frame is OCR'd.

Safety properties:
* OCR is forced when the last real read is older than ``max_interval``.
* Only reads inside ``window`` seconds are intersected (clock drift).
* A read that contradicts the interval resets it to that read.
* Predicted values are never passed to the continuity guard as readings.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Deque, Optional, Tuple

SCHEMA = "katacr.timer_schedule/v1"


class TimerSchedule:
  def __init__(self, *, max_interval: float = 2.0, window: float = 10.0,
               jitter: float = 0.15, margin: float = 0.1):
    if not (0 < max_interval <= 5 and 0 < window <= 60 and 0 <= jitter < .5 and 0 <= margin < .5):
      raise ValueError("invalid timer schedule parameters")
    self.max_interval = float(max_interval)
    self.window = float(window)
    self.jitter = float(jitter)
    self.margin = float(margin)
    self.reads: Deque[Tuple[float, int]] = deque()
    self.contradictions = 0

  def reset(self) -> None:
    self.reads.clear()

  def _bounds(self) -> Optional[Tuple[float, float]]:
    low, high = -math.inf, math.inf
    for capture, value in self.reads:
      low = max(low, capture - value - 1 - self.jitter)
      high = min(high, capture - value + self.jitter)
    if not self.reads or low >= high:
      return None
    return low, high

  def observe(self, capture: float, value: int) -> None:
    """Record a real OCR read (finite integral elapsed seconds)."""
    capture, value = float(capture), int(value)
    if self.reads and capture < self.reads[-1][0]:
      self.reset()
    self.reads.append((capture, value))
    while self.reads and capture - self.reads[0][0] > self.window:
      self.reads.popleft()
    if self._bounds() is None:
      self.contradictions += 1
      self.reads.clear()
      self.reads.append((capture, value))

  def predict(self, capture: float) -> Optional[int]:
    """Return the exactly implied value, or None when OCR is required."""
    if not self.reads:
      return None
    last_capture = self.reads[-1][0]
    if not 0 <= capture - last_capture <= self.max_interval:
      return None
    bounds = self._bounds()
    if bounds is None:
      return None
    low, high = bounds
    # timer = floor(capture - theta) for theta in (low, high]; widen by margin.
    smallest = math.floor(capture - high - self.margin)
    largest = math.floor(capture - low + self.margin - 1e-9)
    return smallest if smallest == largest else None
