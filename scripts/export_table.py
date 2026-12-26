"""Point export, each view scored on its own (Table 5 of the paper, and the results per model).

Reads measurements/export.csv. The value of a model is the mean over the scenes,
and Table 5 gives the median over the models. "=" marks a correction that keeps
the native order and therefore also the points of a fixed share.
"""

import numpy as np

from common import DATASETS, MODELS, read_csv

UNCERTAINTIES = {
    "nearest_first": "nearest first",
    "native": "native",
    "mean_scalar": "  one scalar, mean",
    "rms_scalar": "  one scalar, RMS",
    "power_law": "  power law",
    "monotone_map": "  monotone map",
    "released": "  released constants",
    "tuned_threshold": "tuned threshold",
    "pass_oracle": "pass oracle",
    "order_oracle": "order oracle",
    "perfect_filter": "perfect filter",
}
NATIVE_ORDER = ("mean_scalar", "rms_scalar", "power_law", "monotone_map", "released", "tuned_threshold")
SHARES = np.array([0.5, 0.7, 0.9])  # the fixed share averages over keeping these shares
COLUMNS = {  # of the table per model: rule, uncertainty and value
    "all": ("all_points", None, "f_score"),
    "native": ("threshold", "native", "f_score"),
    "kept": ("threshold", "native", "kept"),
    "tuned": ("threshold", "tuned_threshold", "f_score"),
    "shipped": ("shipped", "native", "f_score"),
}


def load():
    """{(rule, uncertainty, dataset): {model: rows of its scenes}}"""
    table = {}
    for r in read_csv("measurements/export.csv"):
        table.setdefault((r["rule"], r["uncertainty"], r["dataset"]), {}).setdefault(r["model"], []).append(r)
    return table


def value(table, rule, uncertainty, dataset, column="f_score", models=None):
    """Median over the models of the mean over the scenes, or None if the file has no value."""
    rows = table.get((rule, uncertainty, dataset), {})
    selected = [rows[m] for m in models or rows if m in rows and rows[m][0][column] is not None]
    return np.median([np.mean([r[column] for r in scenes]) for scenes in selected]) if selected else None


def summary(table, dataset):
    """Rows of Table 5: F-score at a fixed share, F-score at the threshold and share of kept points."""
    everything = value(table, "all_points", None, dataset)
    rows = {"all points": (everything, everything, value(table, "all_points", None, dataset, "kept"))}
    # A random share f has the precision of all points and f times their recall, which are equal here.
    rows["random share"] = everything * np.mean(2 * SHARES / (1 + SHARES)), None, None
    for key, name in UNCERTAINTIES.items():
        share = "=" if key in NATIVE_ORDER else value(table, "share", key, dataset)
        rows[name] = share, *(value(table, "threshold", key, dataset, column) for column in ("f_score", "kept"))
    return rows


def model_summary(table, model, dataset):
    """Row of the table per model."""
    level = np.median([r["level"] for r in table["threshold", "native", dataset][model]])
    return *(value(table, rule, key, dataset, column, [model]) for rule, key, column in COLUMNS.values()), level


def text(x, digits):
    return x if isinstance(x, str) else "--" if x is None else f"{x:.{digits}f}"


def main():
    table, datasets = load(), ("eth3d", "tum")
    names = [DATASETS[d] for d in datasets]

    print("Table 5, medians over the models\n")
    print(f"{'':22s}{'fixed share, F':17s}{'threshold, F':17s}kept")
    print(f"{'':22s}" + " ".join(["".join(f"{name:8s}" for name in names)] * 3).rstrip())
    eth3d, tum = (summary(table, d) for d in datasets)
    for name in eth3d:
        cells = ("".join(f"{text(x, d):8s}" for x in pair) for *pair, d in zip(eth3d[name], tum[name], (3, 3, 2)))
        print(f"{name:22s}" + " ".join(cells).rstrip())

    print("\nAbsolute threshold per model\n")
    print(f"{'':18s}{names[0]:49s}{names[1]}")
    print(f"{'':18s}" + " ".join(["".join(f"{name:8s}" for name in (*COLUMNS, "level"))] * 2).rstrip())
    for model in table["all_points", None, "eth3d"]:
        rows = (model_summary(table, model, d) for d in datasets)
        cells = ("".join(f"{text(x, d):8s}" for x, d in zip(row, (3, 3, 3, 3, 3, 2))) for row in rows)
        print(f"{MODELS[model]:18s}" + " ".join(cells).rstrip())


if __name__ == "__main__":
    main()
