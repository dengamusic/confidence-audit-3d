"""Pose estimation with MP-SfM and the global alignment of DUSt3R (Table 6 of the paper).

Reads the AUC@5 per scene and repeat from measurements/pose.csv and prints every
uncertainty that the file holds. Repeats are averaged first, then scenes, and
brackets are 95 % intervals from resampled scenes. The two oracles of MP-SfM
cover ETH3D only. The last block keeps the factor of 3.33 of MP-SfM in place.
"""

import numpy as np

from common import DATASETS, MODELS, read_csv

PIPELINES = {
    "mpsfm": "MP-SfM, prior from the model",
    "mpsfm_own_configuration": "MP-SfM, its own configurations",
    "global_alignment": "DUSt3R global alignment",
}
MAIN = ("no_confidence", "native", "calibrated")
DIFFERENCES = (
    ("native", "no_confidence"),
    ("calibrated", "native"),
    ("calibrated", "no_confidence"),
    ("calibrated_x1024", "calibrated"),
)
WITH_FACTOR = (
    ("ideal_x3.33", "no_confidence_x3.33"),
    ("calibrated_x3.33", "no_confidence_x3.33"),
)
SEED, RESAMPLES = 20261022, 4000


def load():
    """{(pipeline, fixed cut or None): {system: {uncertainty: AUC@5 per scene}}}, with the scenes sorted by name."""
    repeats = {}
    for r in read_csv("measurements/pose.csv"):
        key = (r["pipeline"], r["cut"]), f"{MODELS[r['model']]}, {DATASETS[r['dataset']]}", r["uncertainty"]
        repeats.setdefault(key, {}).setdefault(r["scene"], []).append(r["auc5"])
    order = list(PIPELINES)
    blocks = {b: {} for b in sorted({key[0] for key in repeats}, key=lambda b: (order.index(b[0]), -(b[1] or np.inf)))}
    for (block, system, uncertainty), scenes in repeats.items():
        blocks[block].setdefault(system, {})[uncertainty] = np.array([np.mean(scenes[s]) for s in sorted(scenes)])

    systems = blocks["mpsfm", None]
    for dataset in ("ETH3D", "TUM"):
        models = [values for system, values in systems.items() if system.endswith(dataset)]
        shared = [u for u in models[0] if all(u in values for values in models)]
        systems[f"mean of the models, {dataset}"] = {u: np.mean([v[u] for v in models], axis=0) for u in shared}
    return blocks


def difference(a, b):
    """Mean difference over the scenes with its 95 % interval."""
    d = a - b
    draws = np.random.default_rng(SEED).integers(0, len(d), size=(RESAMPLES, len(d)))
    return d.mean(), *np.percentile(d[draws].mean(1), [2.5, 97.5])


def heading(block):
    pipeline, cut = block
    return PIPELINES[pipeline] + (f", cut of the robust loss fixed at {cut:g}" if cut else "")


def text(value, low, high):
    return f"{value:.3f} [{low:.3f}, {high:.3f}]"


def print_line(name, cells, widths):
    print((f"{name:49s}" + "".join(f"{c:{w}s}" for c, w in zip(cells, widths))).rstrip().replace("_", " "))


def print_differences(block, systems, pairs, width):
    print(f"\n{heading(block)}")
    print_line("", [f"{a} - {b}" for a, b in pairs], [width] * len(pairs))
    for system, values in systems.items():
        cells = [text(*difference(values[a], values[b])) for a, b in pairs]
        print_line(f"  {system}", cells, [width] * len(pairs))


def main():
    blocks = load()
    names = {b: list(dict.fromkeys(u for values in systems.values() for u in values)) for b, systems in blocks.items()}

    print("AUC@5 (Table 6)")
    for block, systems in blocks.items():
        widths = [len(u) + 2 for u in names[block]]
        print(f"\n{heading(block)}")
        print_line("", names[block], widths)
        for system, values in systems.items():
            cells = [f"{values[u].mean():.3f}" if u in values else "--" for u in names[block]]
            print_line(f"  {system}", cells, widths)

    print("\nDifferences in AUC@5")
    for block, systems in blocks.items():
        print_differences(block, systems, [(a, b) for a, b in DIFFERENCES if a in names[block]], 28)

    print("\nDifferences in AUC@5, other uncertainties")
    for block, systems in blocks.items():
        others = [u for u in names[block] if u not in MAIN]
        if others:
            print(f"\n{heading(block)}")
            print_line("", [f"minus {b}" for b in MAIN], [28] * 3)
        for u in others:
            for system, values in systems.items():
                if u in values:
                    print_line(f"  {u}, {system}", [text(*difference(values[u], values[b])) for b in MAIN], [28] * 3)

    print("\nDifferences in AUC@5 with the factor of 3.33 in place")
    block = "mpsfm", None
    print_differences(block, {s: v for s, v in blocks[block].items() if "ideal_x3.33" in v}, WITH_FACTOR, 42)


if __name__ == "__main__":
    main()
