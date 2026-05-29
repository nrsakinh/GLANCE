# one_euro_filter.py
# Simple implementation of the One Euro Filter:
# https://cristal.univ-lille.fr/~casiez/1euro/

import math


class LowPassFilter:
    def __init__(self, initial_value: float, alpha: float):
        self.y = float(initial_value)
        self.alpha = float(alpha)
        self.initialized = False

    def reset(self, value: float, alpha: float = None):
        self.y = float(value)
        if alpha is not None:
            self.alpha = float(alpha)
        self.initialized = False

    def filter(self, value: float, alpha: float = None) -> float:
        if alpha is not None:
            self.alpha = float(alpha)

        if not self.initialized:
            # First value, just set and mark initialized
            self.y = float(value)
            self.initialized = True
        else:
            self.y = self.alpha * float(value) + (1.0 - self.alpha) * self.y

        return self.y


def _alpha(cutoff: float, dt: float) -> float:
    """
    Compute smoothing factor alpha given cutoff frequency and time step.
    """
    if cutoff <= 0.0:
        return 1.0
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """
    One Euro filter for smoothing noisy 1D signals with low latency.

    Typical usage:

        f = OneEuroFilter(t0, x0, min_cutoff=0.1, beta=0.01)
        ...
        x_smooth = f.filter(t, x)

    Parameters
    ----------
    t0 : float
        Initial time (seconds).
    x0 : float
        Initial signal value.
    min_cutoff : float
        Minimum cutoff frequency. Smaller -> more smoothing, more lag.
    beta : float
        Speed coefficient. Larger -> less smoothing when movement is fast.
    d_cutoff : float
        Cutoff frequency for the derivative filter.
    """

    def __init__(
        self,
        t0: float,
        x0: float,
        min_cutoff: float = 0.1,
        beta: float = 0.01,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

        # time
        self.t_prev = float(t0)

        # filters for signal and derivative
        # init with alpha=1.0 (no smoothing) for the first step
        self.x_filter = LowPassFilter(initial_value=x0, alpha=1.0)
        self.dx_filter = LowPassFilter(initial_value=0.0, alpha=1.0)

        # last filtered value (for derivative)
        self.x_prev = float(x0)
        self.initialized = False

    def filter(self, t: float, x: float) -> float:
        """
        Filter new value x at time t, return smoothed value.
        """
        t = float(t)
        x = float(x)

        # handle dt
        dt = t - self.t_prev
        if dt <= 0.0:
            # no time passed or invalid, just return last value
            return self.x_filter.y

        # estimate derivative of signal
        if not self.initialized:
            dx = 0.0
            self.initialized = True
        else:
            dx = (x - self.x_prev) / dt

        self.x_prev = x
        self.t_prev = t

        # filter derivative
        alpha_d = _alpha(self.d_cutoff, dt)
        dx_hat = self.dx_filter.filter(dx, alpha_d)

        # compute cutoff based on speed
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)

        # filter signal
        alpha_x = _alpha(cutoff, dt)
        x_hat = self.x_filter.filter(x, alpha_x)

        return x_hat
