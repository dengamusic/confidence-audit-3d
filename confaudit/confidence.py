"""Conversion of a confidence into an uncertainty, and the confidence bins.

A head trained with the confidence loss ``C * e - alpha * log(C)`` is optimal
when ``C = alpha / E[e | C]``. ``alpha / C`` is therefore the mean error that a
confidence implies. The paper calls it the native uncertainty and writes
``z = e / sigma`` for the error in units of it. A calibrated confidence has
``E[z | C] = 1``.
"""

import numpy as np

# 14 bins of width 0.5 on x = ln(C - 1), the inverse of the activation C = 1 + exp(x).
BIN_EDGES = np.linspace(-3.0, 4.0, 15)
N_BINS = len(BIN_EDGES) - 1

# ln(sigma / alpha) = -ln(1 + exp(x)) at the midpoint of each bin. It falls with the bin index.
BIN_LOG_SIGMA = -np.logaddexp(0.0, 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:]))

# Below x = -5 the uncertainty is alpha within 0.7 %, and the pooled ranking treats these pixels as ties.
X_FLOOR = -5.0


def native_uncertainty(conf, alpha):
    """Mean error implied by the confidence, in the unit of the training residual."""
    return alpha / np.asarray(conf, dtype=np.float64)


def log_excess(conf):
    """x = ln(C - 1), and minus infinity for a confidence of one or less."""
    excess = np.asarray(conf, dtype=np.float64) - 1.0
    with np.errstate(divide="ignore"):
        return np.log(np.maximum(excess, 0.0))


def bin_index(conf):
    """Confidence bin of every pixel, or -1 outside the binned range."""
    x = log_excess(conf)
    index = np.searchsorted(BIN_EDGES, x, side="right") - 1
    return np.where((x >= BIN_EDGES[0]) & (x < BIN_EDGES[-1]), index, -1)
