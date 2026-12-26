import numpy as np

from confaudit import corrections, residuals, statistics
from confaudit.confidence import native_uncertainty
from confaudit.measurement import measure

ALPHA = 0.2


def synthetic_images(mean_error):
    """Scenes of a head whose mean error at an uncertainty sigma is ``mean_error(sigma)``."""
    rng = np.random.default_rng(0)
    for scene in range(20):
        conf = 1 + np.exp(rng.normal(0.5, 1.2, 50000))
        error = mean_error(native_uncertainty(conf, ALPHA)) * rng.gamma(2.0, 0.5, len(conf))
        yield f"scene{scene:02d}", conf, error


def test_calibrated_confidence():
    summary = statistics.summary(measure(synthetic_images(lambda sigma: sigma), ALPHA))
    assert abs(summary["level"] - 1) < 0.02
    assert abs(summary["slope"] - 1) < 0.02
    assert abs(summary["coverage"] - 0.90) < 0.01
    assert summary["bins_over"] == summary["bins_under"] == 0


def test_power_law():
    m = measure(synthetic_images(lambda sigma: np.exp(0.3) * sigma**0.6), ALPHA)
    assert statistics.summary(m)["bins_over"] > 0
    law = corrections.power_law(m.calibration.n.sum(0), m.calibration.sum_z.sum(0), ALPHA)
    assert abs(law.c - 0.3) < 0.05 and abs(law.b - 0.6) < 0.02
    n, sum_z, log_factor = m.holdout.n.sum(0), m.holdout.sum_z.sum(0), law.log_factor(ALPHA)
    assert abs(statistics.overall_level(n, sum_z, log_factor) - 1) < 0.02
    assert abs(statistics.slope(n, sum_z, log_factor) - 1) < 0.02


def test_quantile_per_bin():
    m = measure(synthetic_images(lambda sigma: np.exp(0.3) * sigma**0.6), ALPHA)
    log_threshold = corrections.quantile_per_bin(m.calibration.counts)
    coverage, _ = statistics.coverage(m.holdout.counts, log_threshold, whole_cell=True)
    assert abs(coverage - 0.90) < 0.01


def test_missing_errors_are_left_out():
    images = [(s, c, np.where(np.arange(len(c)) % 2, e, np.nan)) for s, c, e in synthetic_images(lambda sigma: sigma)]
    assert measure(images, ALPHA).n.sum() < 0.51 * 20 * 50000


def wall():
    """Two views of a wall, and the true points of both in the first camera."""
    v, u = np.mgrid[:48, :64]
    K = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]])
    grid = residuals.Grid(image=(64, 48), scale=(1.0, 1.0), crop=(0, 0), size=(64, 48))
    views = []
    for x in (0.0, 0.3):
        pose = np.eye(4)
        pose[0, 3] = x
        depth = 2 + 0.01 * u + 0.02 * v
        views.append(residuals.View.from_depth(depth, depth > 0, K, pose, grid, max_depth=10))
    return views, [view.points_in(views[0]).reshape(48, 64, 3) for view in views]


def test_perfect_predictions_have_no_error():
    views, cross = wall()
    own = [view.points.reshape(48, 64, 3) for view in views]
    depth = [points[..., 2] for points in own]
    conf = [np.full((48, 64), 3.0)] * 2
    factor = residuals.mean_distance(cross)
    first = views[0]

    def zero(errors):
        return all(np.abs(e).max() < 1e-9 for e in errors)

    assert zero(residuals.pair_errors(3 * cross[0], 3 * cross[1], *views))
    assert zero(residuals.pair_errors(*cross, *views, metric=True))
    assert not zero(residuals.pair_errors(3 * cross[0], 3 * cross[1], *views, metric=True))
    assert zero([residuals.frame_errors(3 * own[1], views[1])])
    assert zero([residuals.frame_errors(3 * cross[1], views[1], camera=first, divisor=3)])
    for errors in residuals.cut3r_errors({"self": own, "cross": cross}, {"self": conf, "cross": conf}, views).values():
        assert zero(errors)
    assert zero(residuals.vggt_errors([points / factor for points in cross], views))
    assert zero(residuals.vggt_errors([d / factor for d in depth], views))
    assert zero([residuals.streamvggt_errors(3 * cross[1] + 1, views[1], first)])
    assert zero([residuals.streamvggt_errors(3 * depth[1] + 1, views[1], first)])
    assert zero([residuals.streamvggt_teacher_errors(3 * cross[1] + 1, cross[1], views[1])])
    assert zero(residuals.wint3r_errors([3 * points for points in own], conf, views))
    assert zero(residuals.da3_errors([d / factor for d in depth], views, 0))
    assert not zero(residuals.da3_errors([3 * d / factor for d in depth], views, 0))
    assert zero(residuals.da3_scaled_errors([3 * d for d in depth], views))
