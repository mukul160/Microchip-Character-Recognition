"""Tiny dependency-free progress bar for the long run commands.

    bar = Progress(total=10, label="SVM sweep")
    bar.step("svm_baseline_train")      # call after each finished step; prints bar, count, elapsed, ETA

On a terminal the bar redraws in place; when output is redirected (a log file, CI) it prints one
plain line per step instead, so nothing is lost.
"""
from __future__ import annotations

import sys
import time


def _fmt(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


class Progress:
    def __init__(self, total: int, label: str = "", width: int = 28, stream=None):
        self.total, self.label, self.width = max(total, 1), label, width
        self.stream = stream or sys.stdout
        self.done = 0
        self.t0 = time.perf_counter()
        self.tty = self.stream.isatty()

    def _line(self, current: str) -> str:
        frac = self.done / self.total
        filled = int(round(self.width * frac))
        elapsed = time.perf_counter() - self.t0
        eta = _fmt(elapsed / self.done * (self.total - self.done)) if self.done else "--:--"
        return (f"{self.label} [{'#' * filled}{'-' * (self.width - filled)}] {self.done}/{self.total} "
                f"{frac * 100:3.0f}%  elapsed {_fmt(elapsed)}  ETA {eta}  {current}")

    def start(self, current: str = "") -> None:
        """Show the bar before a step runs (terminal only), so a long step is not a blank screen."""
        if self.tty:
            self.stream.write("\r\033[K" + self._line(f"running {current} ..."))
            self.stream.flush()

    def step(self, current: str = "") -> None:
        self.done += 1
        end = "" if self.tty and self.done < self.total else "\n"
        self.stream.write(("\r\033[K" if self.tty else "") + self._line(f"done {current}") + end)
        self.stream.flush()
