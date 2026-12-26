# Measurements

A setting is one model on one dataset with one of its confidence outputs.
An uncertainty is overconfident when it is smaller than the error.

## settings.csv

One row per setting.

- `rho_pooled`, `rho_image`: rank correlation of uncertainty and error, over all pixels and within an image
- `rho_pooled_per_bin`, `rho_image_per_bin`: the same after a correction per confidence bin
- `level`: error divided by uncertainty, 1 is right
- `slope`: exponent b, 1 is right
- `coverage`: share of the points inside the 90 % interval, on held-out scenes
- `bins_over`, `bins_under`, `bins_tested`: overconfident, underconfident and tested bins
- `gamma_shape`: shape of the distribution behind the interval
- `mean_probability`, `mean_target`: only for Pi3
- `excluded_bins`: bins on KITTI that we do not test because of noisy poses
- `seed`, `held_out_seed`: random seeds of the intervals

The main result has an empty `variant`. The others are:

- `ground_truth`: StreamVGGT against ground truth instead of its teacher
- `metric`: MASt3R and CUT3R with their metric loss on BlendedMVS, CO3Dv2 and DL3DV
- `scaled`: Depth Anything 3 after one scale per clip
- `alpha_3`: Geo4D with α = 3

## bins.csv

Level of every confidence bin with its 95 % interval, from the least to the most confident bin. `ln_sigma` is
the log uncertainty in the middle of the bin. Bins with `tested` = 0 do not count as failing. Marigold and Pi3
have no bins.

## scenes/

One file per setting of the ten core models, with the sum and a histogram of z = error / uncertainty for each scene and bin. Read them
with `confaudit.measurement.Measurement.load`.

## training.npz

Pixels (`n`) and sum of z (`sum_z`) per scene and bin, on training and unseen scenes of five models.

- `weights`: `released`, or the weights after we trained further
- `split`: `training` or `unseen`. For DUSt3R and MASt3R on CO3Dv2, we take the split from the released list,
  which may differ from the one used in training.
- `sampling`: views sampled as in `training`, or our eight-frame `clips`
- `files`: how the images were prepared
  - `training`: as for training
  - `resized`: the same without saving as JPEG
  - `original`: the original files
  - `redistributed`: a copy of BlendedMVS at 746 × 560 pixels

## Uncertainties in the downstream files

- `native`: as the model states it, converted to an error in depth for Pi3, MapAnything and UniDepth v2
- `no_confidence`: proportional to the predicted depth, or constant in the global alignment
- `rms_scalar`, `mean_scalar`: native times one factor, fitted to the RMS or the mean error
- `power_law`, `monotone_map`: corrections fitted on other scenes of the dataset
- `released`: the power law in `constants/released.csv`, or `native` for UniDepth v2 and Metric3D v2, which have none
- `pass_oracle`: the true level of each forward pass
- `order_oracle`: the true order of the 16 × 16 pixel blocks in a view

## fusion.csv

RMS error per scene after fusing a network with a second source. Lower is better.

- `network_alone`, `second_source_alone`: error of each source by itself
- `native` to `no_confidence` and `pass_oracle`: error when this uncertainty sets the weights
- `tuned_...`: the same with one more factor, tuned on the fused error of other scenes. `tuned_factor` starts
  from `native`, `tuned_confidence_and_depth` from a fit of both.
- `image_sets`: number of image sets in the scene, empty for stereo

Two scenes of ETH3D show the same site and share a row.

## export.csv

Point clouds after filtering by uncertainty, per scene.

- `f_score`: F-score at 5 % of the median depth
- `kept`: share of the points that stay
- `level`: mean error divided by mean native uncertainty in this task

`kept` and `level` are empty where we did not compute them.

`rule` says how the points are filtered:

- `all_points`: no filter
- `share`: a fixed share of the points, averaged over 50, 70 and 90 %
- `threshold`: points with an uncertainty below 5 % of the median predicted depth. For the two oracles, the
  threshold is tuned as in `tuned_threshold`.
- `shipped`: the rule in the code of the model

`uncertainty` has three more values here: `nearest_first` keeps the nearest points, `tuned_threshold` tunes
the threshold on other scenes, and `perfect_filter` drops exactly the wrong points.

## pose.csv

`auc5` is the area under the curve of the relative pose error up to 5°. Each run of MP-SfM is repeated.

`pipeline` is one of:

- `mpsfm`: MP-SfM without its default factor of 3.33 on the uncertainty
- `mpsfm_own_configuration`: MP-SfM as shipped
- `global_alignment`: the global alignment of DUSt3R

`uncertainty` has more values here:

- `calibrated`: a monotone map fitted on other scenes
- `..._x4`, `..._x0.25`, …: the uncertainty times this number. With `x1024`, the depth prior has almost
  no weight.
- `..._x3.33`: with the default factor of MP-SfM
- `ideal_x3.33`: an uncertainty with the order and level of the true error
- `constant_depth_x1024`: every depth map replaced by its median
- `no_confidence_native_maps`: `no_confidence` on the depth maps that the native confidence selects

`cut` is the cut of the robust loss of MP-SfM where we fixed it.

## Datasets outside the audit

The training and downstream files also use PointOdyssey, ETH3D, DTU and 50 landmarks of
[MegaDepth-X](https://huggingface.co/datasets/y-u-a-n-l-i/MegaDepth-X). On ETH3D and DTU, images and depth
maps differ in lens distortion, so we read the depth through the lens model of the dataset. On TUM RGB-D,
fusion and export use depth maps that we moved to the time of the colour image.
