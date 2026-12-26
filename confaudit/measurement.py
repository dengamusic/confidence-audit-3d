"""Error of one setting in units of the uncertainty, per scene and confidence bin.

A setting is a combination of model, dataset and confidence output. The level,
the slope and the coverage follow from the sum of z and a histogram of ln z in
each scene and bin. Scenes stay separate because the pixels of a scene are not
independent, so that intervals can resample scenes.
"""

from dataclasses import dataclass

import numpy as np

from .confidence import N_BINS, bin_index, native_uncertainty

# Cells of the histogram of ln z. Values outside the range are counted in the first or last cell.
LN_Z_MIN, LN_Z_STEP, LN_Z_CELLS = -12.0, 0.01, 2200
LN_Z_CENTRES = LN_Z_MIN + (np.arange(LN_Z_CELLS) + 0.5) * LN_Z_STEP


@dataclass
class Measurement:
    scenes: np.ndarray  # (S,) scene names
    held_out: np.ndarray  # (S,) False for the calibration scenes
    sum_z: np.ndarray  # (S, 14) sum of z
    counts: np.ndarray  # (S, 14, 2200) histogram of ln z

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            return cls(data["scenes"], data["held_out"], data["sum_z"], data["counts"])

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    def part(self, mask):
        """The measurement of some of the scenes."""
        return Measurement(*(array[mask] for array in vars(self).values()))

    @property
    def calibration(self):
        return self.part(~self.held_out)

    @property
    def holdout(self):
        return self.part(self.held_out)

    @property
    def n(self):
        """(S, 14) number of pixels."""
        return self.counts.sum(2, dtype=np.int64)

    @property
    def sum_ln_z(self):
        """(S, 14) sum of ln z, from the histogram."""
        return self.counts @ LN_Z_CENTRES


def split_scenes(n_scenes, seed):
    """Assign a random half of the scenes, rounded up, to calibration. Returns the held-out mask."""
    n_calibration = min((n_scenes + 1) // 2, n_scenes - 1)
    held_out = np.ones(n_scenes, dtype=bool)
    held_out[np.random.default_rng(seed).permutation(n_scenes)[:n_calibration]] = False
    return held_out


def measure(images, alpha, seed=0):
    """Measure one setting.

    ``images`` yields a triple (scene, conf, error) per image, where conf and
    error hold the scored pixels of the image. The error has to be the residual
    of the training loss, in its normalization. Pixels with a NaN error are
    left out.
    """
    sums = {}
    for scene, conf, error in images:
        index = bin_index(conf)
        binned = (index >= 0) & np.isfinite(error)
        index = index[binned]
        z = np.asarray(error, np.float64)[binned] / native_uncertainty(conf, alpha)[binned]
        ln_z = np.log(np.maximum(z, np.exp(LN_Z_MIN)))
        cell = np.clip(np.floor((ln_z - LN_Z_MIN) / LN_Z_STEP), 0, LN_Z_CELLS - 1).astype(np.int64)
        sum_z = np.bincount(index, weights=z, minlength=N_BINS)
        counts = np.bincount(index * LN_Z_CELLS + cell, minlength=N_BINS * LN_Z_CELLS)
        old_sum, old_counts = sums.get(scene, (0, 0))
        sums[scene] = old_sum + sum_z, old_counts + counts.reshape(N_BINS, LN_Z_CELLS)
    scenes = sorted(sums)
    sum_z, counts = (np.stack(arrays) for arrays in zip(*(sums[scene] for scene in scenes)))
    return Measurement(np.array(scenes), split_scenes(len(scenes), seed), sum_z, counts)
