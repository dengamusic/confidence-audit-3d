# Is the Confidence of Feed-Forward 3D Reconstruction Models an Error Estimate?

Nanxing Nick Deng\*, Qing Cheng\*, Niclas Zeller, Daniel Cremers (\*equal contribution)

arXiv: TODO

Code and data for our paper. We check whether the per-pixel confidence of 17 models such as DUSt3R, MASt3R
and VGGT says how large the error is, and fit constants that correct it for ten of them.

![Image, uncertainty, error, and their ratio before and after our correction](assets/frames.png)

Two frames of CUT3R on ScanNet. Red: the error is larger than the uncertainty. Blue: it is smaller. Right: after
our correction.

## Install

```
git clone https://github.com/dengamusic/confidence-audit-3d.git
cd confidence-audit-3d
pip install -e ".[test]"
pytest
```

## Correct a confidence

A confidence C implies the uncertainty σ = α / C. We correct it with two constants, σ′ = exp(c) · σ^b.

```python
from confaudit.confidence import native_uncertainty
from confaudit.corrections import PowerLaw

sigma = native_uncertainty(conf, alpha=0.2)
sigma = PowerLaw(c=-0.30, b=0.78)(sigma)  # DUSt3R
```

The constants of ten models are in `constants/released.csv`. Before you use them:

- σ has the unit of the training loss, not metres. For DUSt3R, it is a fraction of the mean distance of the
  points. `protocol/models.csv` lists the unit of each model.
- On a new dataset, the constants are only roughly right (typically off by a factor of 1.3), and single scenes
  differ more.
- They hold for the error of the training loss. If you measure the error differently, fit them again.
- If you can label a few scenes of your own data, fit new constants. They are usually better.

## Audit a model

```python
from confaudit import corrections, statistics
from confaudit.measurement import measure

m = measure(images, alpha=0.2)  # one (scene, conf, error) per image
print(statistics.summary(m))    # level, failing bins, slope, coverage
law = corrections.power_law(m.calibration.n.sum(0), m.calibration.sum_z.sum(0), alpha=0.2)
```

`confaudit/residuals.py` computes the errors of the ten core models as their training losses do.

## Reproduce the tables

```
python scripts/audit_table.py          # Table 1
python scripts/training_table.py       # Table 2
python scripts/corrections_table.py    # Table 3
python scripts/fusion_table.py         # Table 4
python scripts/export_table.py         # Table 5
python scripts/pose_table.py           # Table 6
python scripts/fit_constants.py        # constants in Table B.1, rewrites constants/
```

The scripts print some rows that are not in the paper. Some values need data that we do not
include:

- Table 3: the two rows that ignore the confidence
- Table 6: the order oracle of the global alignment
- Table B.1: the correlations

## Files

- `confaudit/`: the code
- `constants/`: fitted constants, per model and per dataset
- `measurements/`: our results per setting, bin and scene, [described here](measurements/README.md)
- `protocol/`: models, datasets, frames and scoring rules, [described here](protocol/README.md)

The models and datasets themselves are not included. `protocol/` links to them.

## Citation

TODO: BibTeX

## Acknowledgements

TODO

## License

The code is under the MIT license (`LICENSE`). The files in `protocol/`, `measurements/` and `constants/` are
under CC BY 4.0 (`LICENSE-DATA`). Models and datasets keep their own licenses, and
so do the ScanNet photos in `assets/`.
