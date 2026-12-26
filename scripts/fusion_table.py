"""Fusion with a second source (Table 4 of the paper, and pairwise comparisons).

Reads measurements/fusion.csv, which holds the RMS error of both sources and of
every weighting per scene. A cell is the fused error in percent of the more
accurate source. A star marks values above 100, which are bold in the paper, and
parentheses mark values whose 95 % interval contains 100. A cell is a
Hodges-Lehmann estimate over the scenes with its exact interval, and with stereo
the median over models and scenes with an interval from resampled scenes.
"""

import argparse

import numpy as np

from common import DATASETS, MODELS, read_csv

COLUMNS = {
    "native": "native",
    "rms_scalar": "scalar",
    "power_law": "law",
    "released": "released",
    "no_confidence": "no conf",
    "tuned_factor": "factor",
    "tuned_power_law": "law",
    "tuned_confidence_and_depth": "conf+depth",
    "tuned_no_confidence": "no conf",
    "pass_oracle": "pass",
}
SOURCES = {**MODELS, "simulated_sensor": "simulated sensor", "stereo": "stereo"}
RESAMPLES = 10000
# Seeds of the resampled scenes with stereo, one per column.
SEEDS = {
    "kitti": (
        1394304747, 658092197, 3802305555, 1392538577, 864194119,
        3704419764, 2857432123, 1250442294, 1102730465, 3774545622,
    ),
    "vkitti2": (
        3623751517, 4280442026, 3905200930, 3368246671, 1845870066,
        3795567195, 2140508035, 2569398059, 3768332492, 2641127165,
    ),
}  # fmt: skip
# Weights A and B of the pairwise comparisons, with the seed for KITTI.
# On VKITTI 2 with five scenes, all seeds give the same interval.
PAIRS = (
    ("tuned_factor", "tuned_no_confidence", 2345151084),
    ("rms_scalar", "no_confidence", 509723145),
    ("rms_scalar", "tuned_no_confidence", 1506259332),
    ("tuned_confidence_and_depth", "tuned_factor", 1557125307),
    ("tuned_confidence_and_depth", "tuned_no_confidence", 1508070993),
)


def load():
    """Rows per case, which is a network, a second source and a dataset. The models fused with stereo form one case."""
    cases = {}
    for r in read_csv("measurements/fusion.csv"):
        network = "eight models" if r["second_source"] == "stereo" else SOURCES[r["network"]]
        cases.setdefault((network, SOURCES[r["second_source"]], DATASETS[r["dataset"]]), []).append(r)
    return cases


def by_scene(rows, column):
    """Errors of a case with one row per scene and one column per network."""
    cells = {(r["scene"], r["network"]): r[column] for r in rows}
    scenes, networks = (sorted(set(names)) for names in zip(*cells))
    return np.array([[cells[s, n] for n in networks] for s in scenes])


def hodges_lehmann(x):
    """Median of the pairwise means of x, with the exact interval of the signed-rank test."""
    i, j = np.triu_indices(len(x))
    means = np.sort((x[i] + x[j]) / 2)
    ways = np.ones(1)  # number of sign patterns per rank sum
    for rank in range(1, len(x) + 1):
        ways = np.concatenate([ways, np.zeros(rank)]) + np.concatenate([np.zeros(rank), ways])
    cut = np.searchsorted(np.cumsum(ways) / 2.0 ** len(x), 0.025, side="right")
    return np.median(means), means[cut - 1], means[-cut]


def percent(errors, reference, seed=0):
    """Errors in percent of a reference, with the 95 % interval over the scenes."""
    ratio = errors / reference
    if ratio.shape[1] == 1:
        return 100 * np.exp(hodges_lehmann(np.log(ratio[:, 0])))
    draws = np.random.default_rng(seed).integers(0, len(ratio), size=(RESAMPLES, len(ratio)))
    medians = np.median(ratio[draws].reshape(RESAMPLES, -1), axis=1)
    return 100 * np.array([np.median(ratio), *np.percentile(medians, [2.5, 97.5])])


def fused_errors(rows):
    """One row of Table 4, as {column: (estimate, low, high)}."""
    network, second = by_scene(rows, "network_alone"), by_scene(rows, "second_source_alone")
    better = second if percent(second, network)[0] < 100 else network
    seeds = SEEDS.get(rows[0]["dataset"], [0] * len(COLUMNS))
    return {column: percent(by_scene(rows, column), better, seed) for column, seed in zip(COLUMNS, seeds)}


def clear_cases(cases, a, b, seed):
    """Number of cases in which the error with a is clearly lower than with b, and the reverse."""
    intervals = [percent(by_scene(rows, a), by_scene(rows, b), seed)[1:] for rows in cases]
    return sum(high < 100 for _, high in intervals), sum(low > 100 for low, _ in intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--intervals", action="store_true", help="print the 95 %% intervals")
    intervals = parser.parse_args().intervals
    width = 22 if intervals else 11

    def text(value, low, high):
        cell = f"{value:.1f}" + "*" * bool(value > 100)
        if intervals:
            return f"{cell} [{low:.1f}, {high:.1f}]"
        return f"({cell})" if low <= 100 <= high else cell

    cases = load()
    print(f"{'Table 4':43s}{'':{width}s}{'calibrated':{4 * width}s}{'tuned on the fused error':{4 * width}s}oracle")
    print(f"{'':43s}" + "".join(f"{name:{width}s}" for name in COLUMNS.values()).rstrip())
    for (network, second, dataset), rows in cases.items():
        cells = "".join(f"{text(*cell):{width}s}" for cell in fused_errors(rows).values())
        print(f"{network + ' + ' + second:31s}{dataset:12s}{cells.rstrip()}")

    sensor = [rows for case, rows in cases.items() if case[1] == "simulated sensor"]
    real = [rows for case, rows in cases.items() if case[1] != "simulated sensor"]
    print("\nNumber of cases in which weight A or weight B has a clearly lower fused error")
    print(f"{'':58s}{f'sensor, {len(sensor)} cases':22s}real source, {len(real)} cases")
    print(f"{'A':29s}{'B':29s}{'A':5s}{'B':17s}{'A':5s}B")
    for a, b, seed in PAIRS:
        counts = "".join("{:<5d}{:<17d}".format(*clear_cases(group, a, b, seed)) for group in (sensor, real))
        print(f"{a:29s}{b:29s}".replace("_", " ") + counts.rstrip())


if __name__ == "__main__":
    main()
