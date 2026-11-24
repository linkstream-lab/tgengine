"""Compare two execution modes on consecutive windows of real training batches."""

import math


class BinarySchedule:
    """Receive wall-clock timings for windows of full training batches."""

    _WARMUP_BATCHES = 4
    _PROBE_BATCHES = 8
    _HOLD_WINDOW = 32
    _INITIAL_HOLD = 256
    _MAX_HOLD = 3072
    _SWITCH_RATIO = 0.95
    _DRIFT_RATIO = 1.25

    def __init__(self):
        self.selected = False
        self.candidate = False
        self.remaining = self._WARMUP_BATCHES
        self._phase = "warmup"
        self._elapsed = 0.0
        self._probe_times = []
        self._hold_limit = self._INITIAL_HOLD
        self._hold_remaining = 0
        self._hold_reference = None
        self._slow_windows = 0
        self.decision_count = 0
        self._switch_count = 0
        self._sampled_batches = 0
        self.baseline_rate = None
        self.candidate_rate = None

    @property
    def measuring(self) -> bool:
        return self._phase != "warmup"

    def observe(self, elapsed_seconds: float | None, batches: int) -> None:
        """Record a full window or a segment cut short by an epoch boundary."""
        if not 0 < batches <= self.remaining:
            raise ValueError("batches must fit in the current scheduling window")
        if self.measuring:
            if (
                elapsed_seconds is None
                or not math.isfinite(elapsed_seconds)
                or elapsed_seconds < 0
            ):
                raise ValueError("measured windows require finite, nonnegative elapsed seconds")
            self._elapsed += elapsed_seconds
        if self._phase == "probe":
            self._sampled_batches += batches
        self.remaining -= batches
        if self.remaining:
            return

        if self._phase == "warmup":
            if self.candidate:
                self._start_probe()
            else:
                self.candidate = True
                self.remaining = self._WARMUP_BATCHES
        elif self._phase == "probe":
            self._finish_probe_window()
        else:
            self._finish_hold_window()
        self._elapsed = 0.0

    def _start_probe(self) -> None:
        self._phase = "probe"
        self.candidate = self.selected
        self._probe_times.clear()
        self.remaining = self._PROBE_BATCHES

    def _finish_probe_window(self) -> None:
        self._probe_times.append(self._elapsed / self._PROBE_BATCHES)
        windows = len(self._probe_times)
        if windows < 4:
            self.candidate = not self.selected if windows < 3 else self.selected
            self.remaining = self._PROBE_BATCHES
            return

        first, second, third, fourth = self._probe_times
        incumbent = (first + fourth) / 2
        candidate = (second + third) / 2
        if self.selected:
            self.baseline_rate, self.candidate_rate = candidate, incumbent
        else:
            self.baseline_rate, self.candidate_rate = incumbent, candidate
        if (
            candidate < incumbent * self._SWITCH_RATIO
            and second < first
            and third < fourth
        ):
            self.selected = not self.selected
            self._switch_count += 1
            self._hold_limit = self._INITIAL_HOLD
        elif self.decision_count:
            self._hold_limit = min(self._hold_limit * 2, self._MAX_HOLD)
        self.decision_count += 1
        self._phase = "hold"
        self.candidate = self.selected
        self._hold_remaining = self._hold_limit
        self._hold_reference = None
        self._slow_windows = 0
        self.remaining = self._HOLD_WINDOW

    def _finish_hold_window(self) -> None:
        rate = self._elapsed / self._HOLD_WINDOW
        if self._hold_reference is None:
            self._hold_reference = rate
        if rate > self._hold_reference * self._DRIFT_RATIO:
            self._slow_windows += 1
        else:
            self._slow_windows = 0
        self._hold_remaining -= self._HOLD_WINDOW
        if self._slow_windows == 2 or self._hold_remaining == 0:
            self._start_probe()
        else:
            self.remaining = self._HOLD_WINDOW


class PrefetchSchedule(BinarySchedule):
    @property
    def prefetch(self):
        return self.candidate

    def summary(self) -> dict[str, bool | int | float | None]:
        return {
            "selected_prefetch": self.selected,
            "decision_count": self.decision_count,
            "switch_count": self._switch_count,
            "sampled_batches": self._sampled_batches,
            "sync_seconds_per_batch": self.baseline_rate,
            "prefetch_seconds_per_batch": self.candidate_rate,
        }
