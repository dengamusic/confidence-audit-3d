"""Post-hoc corrections of the native uncertainty.

Every fit uses the calibration scenes only. Most fits take their sums ``n`` and
``sum_z`` per confidence bin and return the logarithm of the factor on the
native uncertainty in each bin. The power law also exists as a function of the
uncertainty, which is the form to apply to the pixels of a model. The two
quantile corrections change the interval instead. They take the histogram of
ln z and return a nominal rate or a threshold on ln z per bin.
"""

from dataclasses import dataclass

import numpy as np

from .confidence import BIN_LOG_SIGMA, N_BINS
from .measurement import LN_Z_CENTRES
from .statistics import MIN_PIXELS, line_fit, log_half_width, scene_coverage

MIN_EXPONENT = 0.05


def scalar(n, sum_z):
    """One factor, the mean z over all pixels."""
    return np.full(N_BINS, np.log(sum_z.sum() / n.sum()))


def per_bin(n, sum_z):
    """One factor per bin. A bin with few pixels takes the mean z over all pixels."""
    pooled = sum_z.sum() / n.sum()
    return np.log(np.where(n >= MIN_PIXELS, sum_z / np.maximum(n, 1), pooled))


def _isotonic(y, weights):
    """Weighted least-squares fit of a non-increasing sequence."""
    blocks = []
    for value, weight in zip(y, weights):
        blocks.append([value, weight, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v, w, k = blocks.pop()
            v0, w0, k0 = blocks.pop()
            blocks.append([(v0 * w0 + v * w) / (w0 + w), w0 + w, k0 + k])
    return np.concatenate([[v] * k for v, _, k in blocks])


def rank_preserving(n, sum_z):
    """The factors per bin, projected onto factors that fall with the confidence."""
    factor, ok = per_bin(n, sum_z), n >= MIN_PIXELS
    if ok.sum() > 1:
        factor[ok] = _isotonic(factor[ok], n[ok])
    return factor


def monotone_map(n, sum_z):
    """An increasing map of the uncertainty, linear between the bins on a log-log scale."""
    factor, ok = per_bin(n, sum_z), n >= MIN_PIXELS
    if ok.sum() < 2:
        return factor
    x = BIN_LOG_SIGMA[ok]
    y = _isotonic(x + factor[ok], n[ok])
    inner = np.interp(-BIN_LOG_SIGMA, -x, y) - BIN_LOG_SIGMA
    bins, first, last = np.arange(N_BINS), *np.flatnonzero(ok)[[0, -1]]
    return np.where(bins < first, y[0] - x[0], np.where(bins > last, y[-1] - x[-1], inner))


@dataclass
class PowerLaw:
    """sigma' = exp(c) * sigma ** b"""

    c: float
    b: float

    def __call__(self, sigma):
        return np.exp(self.c) * np.asarray(sigma) ** self.b

    def log_factor(self, alpha, log_sigma=BIN_LOG_SIGMA):
        """ln(sigma' / sigma) at ln(sigma / alpha), by default at the midpoints of the bins."""
        return self.c + (self.b - 1.0) * (log_sigma + np.log(alpha))

    def clamped(self, alpha):
        """The same law with an exponent of at least 0.05, and the same value at sigma = alpha."""
        b = max(self.b, MIN_EXPONENT)
        return PowerLaw(self.c + (self.b - b) * np.log(alpha), b)


def power_law(n, sum_z, alpha):
    """Line of ln(mean error) on ln(sigma) over the bins, weighted by their pixels.

    The exponent is not clamped. ``power_law(...).clamped(alpha)`` is the correction of the paper.
    """
    ok = n >= MIN_PIXELS
    log_sigma = BIN_LOG_SIGMA[ok] + np.log(alpha)
    intercept, slope = line_fit(log_sigma, np.log(sum_z[ok] / n[ok]) + log_sigma, n[ok])
    return PowerLaw(float(intercept), float(slope))


def median_power_law(laws, alpha, log_sigma0):
    """The power law for a new dataset, from the fits on other datasets.

    Takes the median exponent and the median factor at a typical uncertainty
    sigma0 of the model, where ``log_sigma0`` is ln(sigma0 / alpha).
    """
    b = max(float(np.median([law.b for law in laws])), MIN_EXPONENT)
    factor = float(np.median([law.log_factor(alpha, log_sigma0) for law in laws]))
    return PowerLaw(factor - (b - 1.0) * (log_sigma0 + np.log(alpha)), b)


def typical_log_sigma(n):
    """Median of ln(sigma / alpha) over the pixels of a model, interpolated between the bins."""
    order = np.argsort(BIN_LOG_SIGMA)
    share = np.cumsum(n[order]) / n.sum()
    return float(np.interp(0.5, share, BIN_LOG_SIGMA[order]))


def quantile_rate(counts, shape, rate=0.90, whole_cell=False):
    """Smallest nominal rate whose intervals cover at least ``rate`` of the calibration pixels."""
    pooled = counts.sum(0, keepdims=True)
    low, high = 1e-4, 1.0 - 1e-6
    for _ in range(50):
        middle = 0.5 * (low + high)
        if scene_coverage(pooled, log_half_width(shape, middle), whole_cell)[0] < rate:
            low = middle
        else:
            high = middle
    return high


def quantile_per_bin(counts, rate=0.90):
    """The value of ln z in every bin that ``rate`` of its calibration pixels do not exceed.

    An empty bin takes the value of all pixels together.
    """
    counts = counts.sum(0)
    counts = np.where(counts.sum(1, keepdims=True) > 0, counts, counts.sum(0))
    cumulative = np.cumsum(counts, axis=1)
    return LN_Z_CENTRES[(cumulative >= rate * cumulative[:, -1:]).argmax(1)]
