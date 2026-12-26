"""Ranking, level, slope and coverage of an uncertainty.

Arguments ``n``, ``sum_z`` and ``sum_ln_z`` are sums over pixels per confidence
bin. A correction enters as ``log_factor``, the logarithm of the factor on the
native uncertainty in each bin.
"""

import numpy as np
from scipy.special import digamma
from scipy.stats import gamma, rankdata

from .confidence import BIN_LOG_SIGMA, N_BINS, X_FLOOR, bin_index, log_excess
from .measurement import LN_Z_CELLS, LN_Z_MIN, LN_Z_STEP

MIN_PIXELS = 5000  # a bin with fewer pixels does not enter L, the slope or the failing bins
MIN_SCENES = 3  # scenes a bin needs for an interval
MIN_FIT_BINS = 4  # bins a setting needs for a slope
MIN_IMAGE_PIXELS = 100  # an image with fewer pixels has no correlation
MIN_SCENE_PIXELS = 50  # a scene with fewer pixels has no coverage
NOMINAL_RATES = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)


# Ranking


def spearman(a, b):
    """Spearman correlation with average ranks for ties."""
    a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    norm = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / norm) if norm > 0 else np.nan


def pooled_ranking(conf, error):
    """Correlation of uncertainty and error over every scored pixel of a setting."""
    scored = np.isfinite(error)
    return spearman(-np.maximum(log_excess(conf[scored]), X_FLOOR), error[scored])


def image_ranking(conf, error):
    """Correlation over the binned pixels of one image. A setting is summarized by the median over its images."""
    used = np.isfinite(error) & (bin_index(conf) >= 0)
    return spearman(-conf[used], error[used]) if used.sum() >= MIN_IMAGE_PIXELS else np.nan


# Level


def bin_levels(n, sum_z):
    """Level of every bin, which is its mean z. NaN for an empty bin."""
    return np.divide(sum_z, n, out=np.full(np.shape(n), np.nan), where=np.asarray(n) > 0)


def overall_level(n, sum_z, log_factor=0.0):
    """Mean z over all pixels after a correction."""
    return float((sum_z * np.exp(-np.broadcast_to(log_factor, N_BINS))).sum() / n.sum())


def _supported(n, sum_z, min_pixels):
    return (np.asarray(n) >= max(min_pixels, 1)) & (np.asarray(sum_z) > 0)


def setting_level(n, sum_z, min_pixels=MIN_PIXELS):
    """L, the geometric mean of the bin levels weighted by their pixels."""
    ok = _supported(n, sum_z, min_pixels)
    return float(np.exp(np.average(np.log(sum_z[ok] / n[ok]), weights=n[ok]))) if ok.any() else np.nan


def spread(n, sum_z, log_factor=0.0):
    """Standard deviation of the log level over the bins, weighted by their pixels."""
    ok = _supported(n, sum_z, 1)
    log_level = (np.log(np.where(ok, sum_z, 1) / np.where(ok, n, 1)) - log_factor)[ok]
    mean = np.average(log_level, weights=n[ok])
    return float(np.sqrt(np.average((log_level - mean) ** 2, weights=n[ok])))


def level_interval(n, sum_z, seed, resamples=1000):
    """95 % interval of every bin level from resampled scenes. n and sum_z have one row per scene."""
    n_scenes = len(n)
    draws = np.random.default_rng(seed).integers(0, n_scenes, size=(resamples, n_scenes))
    levels = bin_levels(n[draws].sum(1), sum_z[draws].sum(1))
    low, high = np.full(N_BINS, np.nan), np.full(N_BINS, np.nan)
    for j in range(N_BINS):
        values = levels[np.isfinite(levels[:, j]), j]
        if len(values) >= resamples / 2:
            low[j], high[j] = np.quantile(values, [0.025, 0.975])
    return low, high


def failing_bins(n, sum_z, seed, log_factor=0.0, exclude=()):
    """Bins whose interval lies above 1.10 (over) or below 0.90 (under), and the bins that were tested."""
    low, high = level_interval(n, sum_z, seed)
    tested = (n.sum(0) >= MIN_PIXELS) & ((n > 0).sum(0) >= MIN_SCENES) & (high > low)
    tested[list(exclude)] = False
    scale = np.exp(-np.broadcast_to(log_factor, N_BINS))
    return tested & (low * scale > 1.10), tested & (high * scale < 0.90), tested


# Slope


def line_fit(x, y, weights):
    """Weighted least-squares line. Returns intercept and slope."""
    mx, my = np.average(x, weights=weights), np.average(y, weights=weights)
    variance = np.average((x - mx) ** 2, weights=weights)
    if not variance > 0:
        return np.nan, np.nan
    slope = np.average((x - mx) * (y - my), weights=weights) / variance
    return my - slope * mx, slope


def slope(n, sum_z, log_factor=0.0, min_pixels=MIN_PIXELS):
    """b in ln(mean error) = c + b ln(sigma), fitted over the bins."""
    ok = _supported(n, sum_z, min_pixels)
    if ok.sum() < MIN_FIT_BINS:
        return np.nan
    log_level = np.log(sum_z[ok] / n[ok]) - np.broadcast_to(log_factor, N_BINS)[ok]
    return float(1.0 + line_fit(BIN_LOG_SIGMA[ok], log_level, n[ok])[1])


# Coverage


def solve_gamma_shape(mean_log):
    """Maximum-likelihood shape of a Gamma distribution with mean one, given the mean of ln z."""
    if not mean_log < 0:
        return np.nan
    low, high = 1e-3, 1e5
    for _ in range(80):
        middle = np.sqrt(low * high)
        if digamma(middle) - np.log(middle) < mean_log:
            low = middle
        else:
            high = middle
    return float(np.sqrt(low * high))


def gamma_shape(n, sum_z, sum_ln_z, min_pixels=1):
    """One shape for a setting, fitted to z divided by the level of its bin."""
    ok = _supported(n, sum_z, min_pixels)
    centred = sum_ln_z[ok] - n[ok] * np.log(sum_z[ok] / n[ok])
    return solve_gamma_shape(centred.sum() / n[ok].sum())


def gamma_shape_per_bin(n, sum_z, sum_ln_z, min_pixels=100):
    """One shape per bin. A bin with few pixels takes the shape of all pixels together."""

    def fit(count, total, total_log):
        return solve_gamma_shape(total_log / count - np.log(total / count)) if count > 1 and total > 0 else np.nan

    pooled = fit(n.sum(), sum_z.sum(), sum_ln_z.sum())
    shapes = [fit(*s) if s[0] >= min_pixels else np.nan for s in zip(n, sum_z, sum_ln_z)]
    return np.where(np.isfinite(shapes), shapes, pooled)


def log_half_width(shape, rate=0.90):
    """ln m_p, where the interval with nominal rate p reaches m_p times the uncertainty."""
    return np.log(gamma.ppf(rate, a=shape, scale=1.0 / np.asarray(shape)))


def scene_coverage(counts, log_threshold, whole_cell=False):
    """Share of the pixels of every scene with ln z up to a threshold.

    ``log_threshold`` is one number, one value per bin, or one row per scene.
    The histogram is interpolated inside the cell of the threshold, or counted
    up to the upper edge of this cell. Scenes with too few pixels give NaN.
    """
    position = (np.broadcast_to(log_threshold, counts.shape[:2]) - LN_Z_MIN) / LN_Z_STEP
    position = np.clip(np.floor(position) + 1 if whole_cell else position, 0, LN_Z_CELLS)
    cell = np.minimum(position.astype(np.int64), LN_Z_CELLS - 1)
    cumulative = np.cumsum(counts, axis=2, dtype=np.int64)
    up_to_cell = np.take_along_axis(cumulative, cell[..., None], axis=2)[..., 0]
    in_cell = np.take_along_axis(counts, cell[..., None], axis=2)[..., 0]
    inside = (up_to_cell - (1.0 - (position - cell)) * in_cell).sum(1)
    total = cumulative[..., -1].sum(1)
    return np.divide(inside, total, out=np.full(len(counts), np.nan), where=total >= MIN_SCENE_PIXELS)


def coverage(counts, log_threshold, whole_cell=False):
    """Coverage averaged over scenes, and the fraction of scenes within 0.05 of a nominal 0.90."""
    per_scene = scene_coverage(counts, log_threshold, whole_cell)
    per_scene = per_scene[np.isfinite(per_scene)]
    return float(per_scene.mean()), float((np.abs(per_scene - 0.90) <= 0.05).mean())


# Likelihood


def nll_change(n, sum_z, log_factor):
    """Change of the exponential negative log-likelihood by a correction, in nats per pixel."""
    log_factor = np.broadcast_to(log_factor, N_BINS)
    return float((n * log_factor + sum_z * np.expm1(-log_factor)).sum() / n.sum())


# Summary


def summary(m, seed=0, exclude=()):
    """Level, slope and coverage of a measurement, as in the audit table of the paper.

    The intervals of the bins use all scenes. The shape of the reference
    distribution comes from the calibration scenes and the coverage from the
    held-out scenes.
    """
    n, sum_z, calibration = m.n.sum(0), m.sum_z.sum(0), m.calibration
    over, under, tested = failing_bins(m.n, m.sum_z, seed, exclude=exclude)
    shape = gamma_shape(calibration.n.sum(0), calibration.sum_z.sum(0), calibration.sum_ln_z.sum(0))
    return {
        "level": setting_level(n, sum_z),
        "bins_over": int(over.sum()),
        "bins_under": int(under.sum()),
        "bins_tested": int(tested.sum()),
        "slope": slope(n, sum_z),
        "gamma_shape": shape,
        "coverage": coverage(m.holdout.counts, log_half_width(shape))[0],
    }
