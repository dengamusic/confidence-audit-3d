"""Reading the released files."""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from confaudit.measurement import Measurement  # noqa: E402

CORE_MODELS = {
    "dust3r": "DUSt3R",
    "monst3r": "MonST3R",
    "mast3r": "MASt3R",
    "cut3r": "CUT3R",
    "st4rtrack": "St4RTrack",
    "pow3r": "Pow3R",
    "streamvggt": "StreamVGGT",
    "vggt": "VGGT",
    "wint3r": "WinT3R",
    "da3": "Depth Anything 3",
}
OTHER_MODELS = {
    "mapanything": "MapAnything",
    "geo4d": "Geo4D",
    "marigold": "Marigold",
    "unidepthv2": "UniDepth v2",
    "metric3dv2": "Metric3D v2",
    "trust3r": "Trust3R",
    "pi3": "Pi3",
}
MODELS = {**CORE_MODELS, **OTHER_MODELS}
DATASETS = {
    "blendedmvs": "BlendedMVS",
    "co3dv2": "CO3Dv2",
    "dtu": "DTU",
    "eth3d": "ETH3D",
    "kitti": "KITTI",
    "megadepth": "MegaDepth-X",
    "pointodyssey": "PointOdyssey",
    "scannet": "ScanNet",
    "tum": "TUM",
    "vkitti2": "VKITTI 2",
}

TEXT_COLUMNS = ("scene", "frames", "calibration", "held_out", "excluded_bins", "commit")


def read_csv(path):
    """Rows of a CSV file as dictionaries, with numbers where a value is one and None where it is empty."""

    def convert(key, value):
        for kind in () if key in TEXT_COLUMNS else (int, float):
            try:
                return kind(value)
            except ValueError:
                pass
        return value or None

    with open(ROOT / path, newline="") as file:
        return [{key: convert(key, value) for key, value in row.items()} for row in csv.DictReader(file)]


def write_csv(path, rows):
    with open(ROOT / path, "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def core_settings():
    """The 220 settings of the ten core models.

    StreamVGGT is scored against its teacher, and MASt3R and CUT3R on the branch of their loss that training
    applied to the dataset.
    """
    return [s for s in read_csv("measurements/settings.csv") if s["model"] in CORE_MODELS and not s["variant"]]


def load_measurement(setting):
    name = "_".join(filter(None, (setting[key] for key in ("model", "dataset", "output", "variant"))))
    return Measurement.load(ROOT / f"measurements/scenes/{name}.npz")


def end_bins(settings, has_pixels):
    """Lowest and top bin of every setting, as an array of shape (settings, 2).

    They are chosen per model, as the least and the most confident bin with pixels in at least half of the
    settings of the model. ``has_pixels`` has one row per setting and one column per bin.
    """
    models, ends = np.array([s["model"] for s in settings]), np.empty((len(settings), 2), int)
    for model in set(models):
        mine = models == model
        ends[mine] = np.flatnonzero(has_pixels[mine].sum(0) >= mine.sum() / 2)[[0, -1]]
    return ends


def excluded_bins(setting):
    """Bins of KITTI that are not tested, because the noise of the poses is large against the error."""
    return [int(j) for j in (setting["excluded_bins"] or "").split()]
