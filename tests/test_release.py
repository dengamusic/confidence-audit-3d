"""The released tables follow from the released measurements."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common import CORE_MODELS, core_settings, excluded_bins, load_measurement, read_csv  # noqa: E402
from confaudit import corrections, statistics  # noqa: E402

SETTINGS = [s for s in read_csv("measurements/settings.csv") if s["model"] in CORE_MODELS]
SAMPLE = [s for s in SETTINGS if s["dataset"] in ("bonn", "kitti", "blendedmvs")]


@pytest.mark.parametrize("setting", SAMPLE, ids=lambda s: f"{s['model']}-{s['dataset']}-{s['output']}-{s['variant']}")
def test_settings(setting):
    summary = statistics.summary(load_measurement(setting), setting["seed"], excluded_bins(setting))
    for key, value in summary.items():
        assert np.isclose(value, setting[key], rtol=1e-5), key


def test_constants():
    constants = {(r["model"], r["dataset"], r["output"]): r for r in read_csv("constants/per_dataset.csv")}
    for s in SAMPLE:
        if s["variant"]:
            continue
        calibration = load_measurement(s).calibration
        n, sum_z, row = calibration.n.sum(0), calibration.sum_z.sum(0), constants[s["model"], s["dataset"], s["output"]]
        law = corrections.power_law(n, sum_z, s["alpha"]).clamped(s["alpha"])
        assert np.allclose([law.c, law.b], [row["c"], row["b"]], atol=1e-5)
        assert np.isclose(np.exp(corrections.scalar(n, sum_z)[0]), row["scalar"], atol=1e-5)


def test_branches():
    """The metric variant holds the same scenes, pixels and split as the main setting, which is on the training branch."""
    main = {(s["model"], s["dataset"], s["output"]): s for s in core_settings()}
    metric = [s for s in SETTINGS if s["variant"] == "metric"]
    assert len(main) == 220
    assert {(s["model"], s["dataset"]) for s in metric} == {
        (m, d) for m in ("mast3r", "cut3r") for d in ("dl3dv", "co3dv2", "blendedmvs")
    }
    assert len(metric) == 12
    for s in metric:
        trained = main[s["model"], s["dataset"], s["output"]]
        a, b = load_measurement(trained), load_measurement(s)
        assert np.array_equal(a.scenes, b.scenes) and np.array_equal(a.held_out, b.held_out)
        assert np.array_equal(a.n, b.n)
        assert trained["level"] < s["level"]  # the metric branch also counts the arbitrary scale of the ground truth


def test_splits():
    splits = {(r["model"], r["dataset"], r["output"]): r for r in read_csv("protocol/splits.csv")}
    for s in SAMPLE:
        if not s["variant"]:
            m, row = load_measurement(s), splits[s["model"], s["dataset"], s["output"]]
            assert row["held_out"].split() == list(m.scenes[m.held_out])
            assert row["calibration"].split() == list(m.scenes[~m.held_out])


def test_clips():
    clips = read_csv("protocol/clips.csv")
    assert len(clips) == 1105
    scenes = {}
    for clip in clips:
        assert len(clip["frames"].split()) == 8
        scenes.setdefault(clip["dataset"], set()).add(clip["scene"])
    for s in SAMPLE:
        assert set(load_measurement(s).scenes) <= scenes[s["dataset"]]
