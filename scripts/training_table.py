"""Level and slope on training and on unseen scenes (Table 2 of the paper).

Reads measurements/training.npz, which holds the number of pixels and the sum
of z per scene and confidence bin. Brackets are 95 % intervals from resampled
scenes, with the seeds of the paper.
"""

import zlib

import numpy as np

from common import ROOT
from confaudit import statistics

# Row of the first part: model, weights and dataset, with views and files as in the training of the model.
CONDITIONS = {
    "DUSt3R, released, BlendedMVS": ("dust3r", "released", "blendedmvs"),
    "MASt3R, released, BlendedMVS": ("mast3r", "released", "blendedmvs"),
    "DUSt3R, released, CO3Dv2": ("dust3r", "released", "co3dv2"),
    "MASt3R, released, CO3Dv2": ("mast3r", "released", "co3dv2"),
    "DUSt3R, cosine rate, BlendedMVS": ("dust3r", "retrained, cosine rate", "blendedmvs"),
    "DUSt3R, cosine rate, CO3Dv2": ("dust3r", "retrained, cosine rate", "co3dv2"),
    "DUSt3R, constant rate, BlendedMVS": ("dust3r", "retrained, constant rate", "blendedmvs"),
    "DUSt3R, constant rate, CO3Dv2": ("dust3r", "retrained, constant rate", "co3dv2"),
    "St4RTrack, released": ("st4rtrack", "released", "pointodyssey"),
    "MonST3R, released": ("monst3r", "released", "pointodyssey"),
    "MonST3R, one more epoch": ("monst3r", "one more epoch", "pointodyssey"),
    "MonST3R, ten more epochs": ("monst3r", "ten more epochs", "pointodyssey"),
    "CUT3R, released": ("cut3r", "released", "scannet"),
}
# Row of the second part: model, dataset, sampling of the views and preparation of the image files.
FILES = {
    "CUT3R, sampling of training, files as for training": ("cut3r", "scannet", "training", "training"),
    "CUT3R, sampling of training, resized": ("cut3r", "scannet", "training", "resized"),
    "CUT3R, our clips, files as for training": ("cut3r", "scannet", "clips", "training"),
    "CUT3R, our clips, resized": ("cut3r", "scannet", "clips", "resized"),
    "CUT3R, our clips, original files": ("cut3r", "scannet", "clips", "original"),
    "DUSt3R, files as for training": ("dust3r", "blendedmvs", "training", "training"),
    "DUSt3R, redistributed copy": ("dust3r", "blendedmvs", "training", "redistributed"),
    "MASt3R, files as for training": ("mast3r", "blendedmvs", "training", "training"),
    "MASt3R, redistributed copy": ("mast3r", "blendedmvs", "training", "redistributed"),
}


def load():
    with np.load(ROOT / "measurements/training.npz") as file:
        return {key: file[key] for key in file.files}


def resampling(model, weights, scenes):
    """Seed and number of resamples."""
    if model == "cut3r":
        return [20261220, zlib.crc32("|".join(scenes).encode())], 2000
    return (20260805, 10000) if weights == "released" and model in ("dust3r", "mast3r") else (0, 2000)


def level_and_slope(data, model, weights, dataset, split, sampling="training", files="training"):
    """L and b over the scenes of one split, each with its 95 % interval."""
    condition = dict(model=model, weights=weights, dataset=dataset, split=split, sampling=sampling, files=files)
    rows = np.all([data[key] == value for key, value in condition.items()], axis=0)
    n, sum_z = data["n"][rows], data["sum_z"][rows]

    def both(scenes):
        total = n[scenes].sum(0), sum_z[scenes].sum(0)
        return statistics.setting_level(*total), statistics.slope(*total)

    seed, resamples = resampling(model, weights, data["scene"][rows])
    draws = np.random.default_rng(seed).integers(0, len(n), size=(resamples, len(n)))
    intervals = np.percentile([both(draw) for draw in draws], [2.5, 97.5], axis=0)
    return [(value, *interval) for value, interval in zip(both(slice(None)), intervals.T)]


def is_tested(data, model, weights, dataset, split):
    condition = dict(model=model, weights=weights, dataset=dataset, split=split)
    return np.all([data[key] == value for key, value in condition.items()], axis=0).any()


def text(value, low, high):
    return f"{value:.2f} [{low:.2f}, {high:.2f}]"


def main():
    data = load()
    print(f"{'Table 2':35s}  {'training scenes: L':20s}{'b':20s}{'unseen scenes: L':20s}b")
    for name, condition in CONDITIONS.items():
        splits = [split for split in ("training", "unseen") if is_tested(data, *condition, split)]
        cells = [text(*c) for split in splits for c in level_and_slope(data, *condition, split)]
        print(f"{name:35s}  " + "".join(f"{c:20s}" for c in cells).rstrip())

    print(f"\n{'Table 2, image files, level L':52s}  {'training scenes':20s}unseen scenes")
    for name, (model, dataset, sampling, files) in FILES.items():
        cells = [
            text(*level_and_slope(data, model, "released", dataset, split, sampling, files)[0])
            for split in ("training", "unseen")
        ]
        print(f"{name:52s}  " + "".join(f"{c:20s}" for c in cells).rstrip())


if __name__ == "__main__":
    main()
