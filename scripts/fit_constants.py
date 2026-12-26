"""Fit the released constants (Table B.1 of the paper).

Writes constants/per_dataset.csv, with one power law and one scalar per
setting, and constants/released.csv, with one of each per model for data
without labels. Prints the table.
"""

import numpy as np

from common import CORE_MODELS, core_settings, load_measurement, write_csv
from confaudit import corrections, statistics
from confaudit.corrections import MIN_EXPONENT


def fit(setting):
    m = load_measurement(setting)
    n, sum_z, alpha = m.calibration.n.sum(0), m.calibration.sum_z.sum(0), setting["alpha"]
    return {
        **setting,
        "n_all": m.n.sum(0),
        "holdout": (m.holdout.n.sum(0), m.holdout.sum_z.sum(0)),
        "law": corrections.power_law(n, sum_z, alpha),
        "scalar": corrections.scalar(n, sum_z)[0],
    }


def transfer(fits, typical):
    """Power law and log scalar for new data from the fits of a model."""
    law = corrections.median_power_law([f["law"] for f in fits], fits[0]["alpha"], typical)
    return law, float(np.median([f["scalar"] for f in fits]))


def off_by(levels):
    """Factor by which the level is off in the median setting, in either direction."""
    return float(np.exp(np.median(np.abs(np.log(levels)))))


def main():
    fits = [fit(setting) for setting in core_settings()]
    datasets = list(dict.fromkeys(f["dataset"] for f in fits))
    per_dataset, released = [], []
    for f in fits:
        law = f["law"].clamped(f["alpha"])
        per_dataset.append(
            {
                **{key: f[key] for key in ("model", "dataset", "output", "alpha")},
                "c": round(law.c, 6),
                "b": round(law.b, 6),
                "b_clamped": int(f["law"].b < MIN_EXPONENT),
                "scalar": round(float(np.exp(f["scalar"])), 6),
            }
        )

    for model in CORE_MODELS:
        mine = [f for f in fits if f["model"] == model]
        alpha = mine[0]["alpha"]
        typical = corrections.typical_log_sigma(sum(f["n_all"] for f in mine))
        law, scalar = transfer(mine, typical)
        levels = {"native": [], "power_law_held_out": [], "scalar_held_out": [], "power_law_fitted": []}
        for f in mine:
            other_law, other_scalar = transfer([g for g in mine if g["dataset"] != f["dataset"]], typical)
            factors = 0.0, other_law.log_factor(alpha), other_scalar, f["law"].clamped(alpha).log_factor(alpha)
            for values, factor in zip(levels.values(), factors):
                values.append(statistics.overall_level(*f["holdout"], factor))
        released.append(
            {
                "model": model,
                "alpha": alpha,
                "c": round(law.c, 6),
                "b": round(law.b, 6),
                "scalar": round(float(np.exp(scalar)), 6),
                "typical_sigma": round(float(alpha * np.exp(typical)), 6),
                **{f"level_{name}": round(off_by(values), 6) for name, values in levels.items()},
            }
        )
    write_csv("constants/per_dataset.csv", per_dataset)
    write_csv("constants/released.csv", released)

    for row in released:
        model = row["model"]
        print(f"\n{CORE_MODELS[model]}, alpha {row['alpha']}")
        for dataset in datasets:
            cells = [r for r in per_dataset if (r["model"], r["dataset"]) == (model, dataset)]
            if cells:
                c, b = (np.median([r[key] for r in cells]) for key in "cb")
                print(f"  {dataset:26s} c {c:+.2f}  b {b:.2f}" + " clamped" * any(r["b_clamped"] for r in cells))
        print(f"  {'new dataset':26s} c {row['c']:+.2f}  b {row['b']:.2f}  or scalar {row['scalar']:.2f}")
        for key in list(row)[-4:]:
            print(f"  {key.replace('_', ' '):26s} {row[key]:.2f}")


if __name__ == "__main__":
    main()
