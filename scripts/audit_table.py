"""Audit results per model (Table 1 of the paper).

Reads measurements/settings.csv and measurements/bins.csv. Values are medians
over the settings of a row, and failing bins are summed. The lowest and the top
bin are chosen per model, as the least and the most confident bin with pixels
in at least half of its settings, also in the rows over several models.

MASt3R and CUT3R are scored on the branch of their loss that training applied
to the dataset. The row "metric branch" scores them on the metric branch on
every dataset.
"""

import numpy as np

from common import CORE_MODELS, OTHER_MODELS, end_bins, read_csv

CONFIRMED_ALPHA = ("dust3r", "monst3r", "mast3r", "cut3r", "st4rtrack", "pow3r")
MEDIANS = ("rho_pooled", "rho_image", "level", "slope", "coverage")
COLUMNS = ("rho_pooled", "rho_image", "level", "bins_over", "bins_under", "lowest", "top", "slope", "coverage")


def key(row):
    return row["model"], row["dataset"], row["output"], row["variant"]


def values(settings, name):
    return [s[name] for s in settings if s[name] is not None]


def summarize(settings, levels):
    """The cells of a row. ``levels`` maps a setting to its levels from the least to the most confident bin."""
    row = {name: np.median(values(settings, name)) for name in MEDIANS if values(settings, name)}
    if len(values(settings, "rho_pooled")) < len(settings):
        del row["rho_pooled"], row["rho_image"]
    row |= {name: sum(values(settings, name)) for name in ("bins_over", "bins_under") if values(settings, name)}
    if all(key(s) in levels for s in settings):
        table = np.array([levels[key(s)] for s in settings])
        ends = np.take_along_axis(table, end_bins(settings, np.isfinite(table)), axis=1)
        row["lowest"], row["top"] = np.nanmedian(ends, axis=0)
    return row


def text(value, column):
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    ratio = column in ("level", "lowest", "top")
    return f"{value:.2g}" if ratio and not 0.1 <= value < 1000 else f"{value:.2f}"


def main():
    settings, bins = read_csv("measurements/settings.csv"), read_csv("measurements/bins.csv")
    levels = {}
    for b in bins:
        levels.setdefault(key(b), np.full(1 + max(b["bin"] for b in bins), np.nan))[b["bin"]] = b["level"]

    def select(model, variant=None):
        return [s for s in settings if s["model"] == model and s["variant"] == variant]

    core = [s for s in settings if s["model"] in CORE_MODELS and not s["variant"]]
    confirmed = [s for s in core if s["model"] in CONFIRMED_ALPHA]
    metric = {key(s)[:3]: s for s in settings if s["variant"] == "metric"}

    rows = {CORE_MODELS[model]: select(model) for model in CONFIRMED_ALPHA}
    rows["  median, these six"] = confirmed
    rows["  metric branch"] = [metric.get(key(s)[:3], s) for s in confirmed]
    rows["StreamVGGT, teacher"] = select("streamvggt")
    rows["  ground truth"] = select("streamvggt", "ground_truth")
    rows |= {CORE_MODELS[model]: select(model) for model in ("vggt", "wint3r", "da3")}
    rows["  median, all ten"] = core
    rows["  without StreamVGGT"] = [s for s in core if s["model"] != "streamvggt"]
    for model, name in OTHER_MODELS.items():
        rows[name] = select(model)
    rows["Geo4D, alpha 3"] = select("geo4d", "alpha_3")

    print(f"{'':20s}  alpha  settings  pooled   image   level    over   under  lowest     top   slope   cover")
    for name, selected in rows.items():
        row, alpha = summarize(selected, levels), set(values(selected, "alpha"))
        cells = [f"{name:20s}", f"{alpha.pop() if len(alpha) == 1 else '':>5}", f"{len(selected):8d}"]
        print("  ".join(cells + [f"{text(row.get(column), column):>6s}" for column in COLUMNS]))
        if selected is confirmed:
            quartiles = {c: np.percentile(values(selected, c), [25, 75]) for c in MEDIANS}
            print("  interquartile range:", ", ".join(f"{c} {a:.2f}-{b:.2f}" for c, (a, b) in quartiles.items()))


if __name__ == "__main__":
    main()
