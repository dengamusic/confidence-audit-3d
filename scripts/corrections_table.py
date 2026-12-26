"""Post-hoc corrections on the core settings (Table 3 of the paper).

Each correction is fitted on the calibration scenes of a setting and scored on
the held-out scenes. The lowest and the top bin are chosen per model. The rows
of the table that use the predicted depth, and the constant per dataset, need
the pixels and are not computed here.
"""

import argparse

import numpy as np

from common import core_settings, end_bins, excluded_bins, load_measurement
from confaudit import corrections, statistics
from confaudit.confidence import N_BINS


def fit(setting):
    m = load_measurement(setting)
    n, sum_z = m.calibration.n.sum(0), m.calibration.sum_z.sum(0)
    return {
        **setting,
        "n": n,
        "sum_z": sum_z,
        "n_all": m.n.sum(0),
        "scalar": corrections.scalar(n, sum_z),
        "law": corrections.power_law(n, sum_z, setting["alpha"]),
    }


def log_factors(f, fits):
    """Log factor per bin of every correction. ``fits`` holds the fits of all settings."""
    model = [g for g in fits if g["model"] == f["model"]]
    others = [g for g in model if g["dataset"] != f["dataset"]]
    n, sum_z, alpha = f["n"], f["sum_z"], f["alpha"]
    typical = corrections.typical_log_sigma(sum(g["n_all"] for g in model))
    transferred = corrections.median_power_law([g["law"] for g in others], alpha, typical)
    return {
        "none, native": np.zeros(N_BINS),
        "one scalar per model": corrections.scalar(sum(g["n"] for g in model), sum(g["sum_z"] for g in model)),
        "one scalar per dataset": f["scalar"],
        "  fitted on the other datasets": np.median([g["scalar"] for g in others], axis=0),
        "one per confidence bin": corrections.per_bin(n, sum_z),
        "  factors not rising": corrections.rank_preserving(n, sum_z),
        "  monotone map": corrections.monotone_map(n, sum_z),
        "power law, two constants": f["law"].clamped(alpha).log_factor(alpha),
        "  fitted on the other datasets ": transferred.log_factor(alpha),
    }


def score(f, fits):
    m = load_measurement(f)
    calibration, holdout = m.calibration, m.holdout.part(m.holdout.n.sum(1) > 0)
    n, sum_z = holdout.n.sum(0), holdout.sum_z.sum(0)
    shape = statistics.gamma_shape_per_bin(f["n"], f["sum_z"], calibration.sum_ln_z.sum(0))
    half_width = statistics.log_half_width(shape)

    def cover(log_threshold):
        # The paper counts the histogram cell of the threshold in full, which adds about 0.001 to the coverage.
        cov, scenes = statistics.coverage(holdout.counts, log_threshold, whole_cell=True)
        return {"coverage": cov, "scenes": scenes}

    rows = {}
    for name, factor in log_factors(f, fits).items():
        over, under, _ = statistics.failing_bins(
            holdout.n, holdout.sum_z, f["held_out_seed"], factor, excluded_bins(f)
        )
        rows[name] = {
            "bins": statistics.bin_levels(n, sum_z) * np.exp(-factor),
            "level": statistics.overall_level(n, sum_z, factor),
            "spread": statistics.spread(n, sum_z, factor),
            "over": over.sum(),
            "under": under.sum(),
            "slope": statistics.slope(n, sum_z, factor),
            "nll": statistics.nll_change(n, sum_z, factor),
            **cover(factor + half_width),
        }
    rate = corrections.quantile_rate(calibration.counts, shape, whole_cell=True)
    rows["quantile recalibration"] = cover(statistics.log_half_width(shape, rate))
    rows["  quantile per confidence bin"] = cover(corrections.quantile_per_bin(calibration.counts))

    # Every held-out scene divided by its own mean z.
    own = np.log(holdout.sum_z.sum(1) / holdout.n.sum(1))
    sum_z_own = (holdout.sum_z * np.exp(-own)[:, None]).sum(0)
    rows["one scalar per scene"] = {
        "bins": statistics.bin_levels(n, sum_z_own),
        "level": statistics.overall_level(n, sum_z_own),
        "spread": statistics.spread(n, sum_z_own),
        "slope": statistics.slope(n, sum_z_own),
        "nll": (holdout.n.sum(1) * own + holdout.sum_z.sum(1) * np.expm1(-own)).sum() / n.sum(),
        **cover(own[:, None] + half_width),
    }
    return {**f, "n": n, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without", nargs="*", default=[], help="models to leave out")
    without = parser.parse_args().without

    fits = [fit(setting) for setting in core_settings()]
    scores = [score(f, fits) for f in fits if f["model"] not in without]

    ends = end_bins(scores, np.array([s["n"] > 0 for s in scores]))
    print(f"{len(scores)} settings\n")
    print(f"{'Correction':32s}  level  IQR          low    top    spread  over  under  slope  cover  scenes  NLL")
    for name in scores[0]["rows"]:
        rows = [s["rows"][name] for s in scores]
        column = {key: np.array([row[key] for row in rows], float) for key in rows[0]}
        cells = [f"{name:32s}"]
        if "level" in column:
            factor = np.exp(np.abs(np.log(column["level"])))
            low, top = np.nanmedian(np.take_along_axis(column["bins"], ends, axis=1), axis=0)
            cells.append("{:5.2f}  {:.2f}-{:.2f}".format(np.median(factor), *np.percentile(factor, [25, 75])))
            cells.append(f" {low:5.2f}  {top:5.2f}  {np.median(column['spread']):6.3f}")
            failing = [f"{int(column[key].sum()):5d}" if key in column else "    -" for key in ("over", "under")]
            cells.append("  ".join(failing) + f"  {np.median(column['slope']):5.2f}")
        else:
            cells.append(" " * 55)
        cells.append(f"{np.median(column['coverage']):.3f}  {np.median(column['scenes']):5.3f}")
        if "nll" in column:
            cells.append(f"{np.median(column['nll']):5.2f}")
        print("  ".join(cells))

    print("\nRanking, pooled and in an image. Scalars per dataset and power laws keep the native order.")
    for name, suffix in (("none, native", ""), ("one per confidence bin", "_per_bin")):
        pooled, image = (np.median([s[key + suffix] for s in scores]) for key in ("rho_pooled", "rho_image"))
        print(f"{name:32s}  {pooled:5.2f}  {image:.3f}")


if __name__ == "__main__":
    main()
