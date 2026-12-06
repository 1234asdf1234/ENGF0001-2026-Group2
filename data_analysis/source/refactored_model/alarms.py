"""Reusable alarm state machines."""


class WindowHysteresis:
    """Sliding-window on threshold with consecutive low rows to clear."""
    def __init__(self, high, low, window_n=6, window_on=2, window_off=2):
        self.high, self.low = high, low
        self.window_n, self.window_on, self.window_off = window_n, window_on, window_off
        self.recent, self.consecutive_low, self.on = [], 0, False

    def update(self, value):
        if value is None:
            return self.on
        self.recent.append(value)
        if len(self.recent) > self.window_n:
            self.recent.pop(0)
        self.consecutive_low = self.consecutive_low + 1 if value <= self.low else 0
        if not self.on and sum(v >= self.high for v in self.recent) >= self.window_on:
            self.on, self.consecutive_low = True, 0
        elif self.on and self.consecutive_low >= self.window_off:
            self.on = False
            self.recent.clear()
        return self.on


class StepLatch:
    def __init__(self, threshold):
        self.threshold = threshold
        self.on = False

    def update(self, value):
        if value is not None:
            if not self.on and value <= -self.threshold:
                self.on = True
            elif self.on and value >= self.threshold:
                self.on = False
        return self.on


class PhLatch:
    """pH latch with its own short dosing history and clear confirmation."""
    def __init__(self, onset_threshold, clear_threshold, cfg):
        self.onset_threshold, self.clear_threshold, self.cfg = onset_threshold, clear_threshold, cfg
        self.on, self.pending, self.net_history = False, 0, []

    def clear_decision(self, net, error):
        from .stats_utils import is_nan
        recent = [v for v in self.net_history if not is_nan(v)]
        if not is_nan(net):
            recent.append(net)
        burst = bool(recent) and max(recent) >= self.cfg.heavy_base
        if is_nan(error):
            return ("immediate" if not burst else "none")
        if burst:
            return "candidate" if error >= self.cfg.heavy_clear_err else "none"
        positive = error >= self.cfg.clear_positive_dose_err and not is_nan(net) and net >= self.cfg.clear_positive_dose_gate
        quiet = error >= self.cfg.clear_ph_guard or (error >= self.cfg.clear_weak_err and not is_nan(net) and net <= 0.0)
        if positive:
            return "immediate"
        return "candidate" if quiet else "none"

    def update(self, step, net, error, onset_ok):
        from .stats_utils import is_nan
        cfg = self.cfg
        candidate = False
        if step is not None:
            if not self.on and onset_ok and step <= -self.onset_threshold:
                self.on, self.pending = True, 0
            elif self.on and step >= self.clear_threshold:
                decision = self.clear_decision(net, error)
                if decision == "immediate":
                    self.on, self.pending = False, 0
                elif decision == "candidate":
                    candidate = True
        confirm = not is_nan(error) and error >= cfg.clear_confirm_err
        if self.on and (candidate or self.pending > 0):
            if candidate:
                self.pending = 1
            elif confirm:
                self.pending += 1
            else:
                self.pending = 0
            if self.pending >= cfg.clear_confirm_rows:
                self.on, self.pending = False, 0
        elif not self.on:
            self.pending = 0
        self.net_history.append(net)
        if len(self.net_history) > 2:
            self.net_history.pop(0)
        return self.on
