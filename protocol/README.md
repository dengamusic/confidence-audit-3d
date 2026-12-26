# Protocol

| File | Content |
|---|---|
| `models.csv` | code version, weights, input, α and error of the 17 models |
| `datasets.csv` | source, largest scored depth and particularities of the 13 datasets |
| `clips.csv` | the eight frames of all 1,105 clips, with paths inside each dataset |
| `clips_pi3.csv` | the same for Pi3 on the two ScanNet splits, where it is scored on 15 scenes that were drawn separately |
| `splits.csv` | calibration and held-out scenes of every setting |

A setting is a combination of model, dataset and confidence output.

## Clips

A clip has eight frames at a stride of four. Clips start every 64 frames, or every 8 on BlendedMVS and
Sintel, with at most five clips per scene. A clip is dropped in three cases.

- A pose is missing. KITTI is an exception. Its clips without a pose have `pose` = 0 in `clips.csv` and
  are used for the errors that need no pose.
- The 5th and 95th percentile of its depths are less than 0.5 apart.
- The 5th percentile of the depths of a frame, averaged over the frames, is below 0.4.

## Scored pixels

Errors are computed at the pixels of the ground-truth depth. A pixel is scored when its depth is valid,
at least 0.1 and at most `max_depth` in `datasets.csv`, and when the pixel lies inside the model input.
Prediction and confidence come from the nearest pixel of the model output, without interpolation.
Points that lie behind the camera in which they are compared are left out. No pixel is subsampled,
except for Pi3, which is scored on up to 1,000 random pixels per image.

The normalization factors of the ground truth use the same pixels. The factors of the prediction use the
model pixels whose nearest ground-truth pixel is scored. `confaudit/residuals.py` holds the errors of the
ten core models.

The loss of MASt3R and CUT3R has two branches. The metric branch divides the prediction by the factor of
the ground truth, and the scene-normalized branch divides it by its own factor. Both models are scored on
the branch that training applied to the dataset, which is the scene-normalized one on BlendedMVS, CO3Dv2
and DL3DV and the metric one elsewhere. For MASt3R on DL3DV the branch is inferred, because its loader is
not released. The variant `metric` in `measurements/` uses the metric branch on these three datasets, with
the same scenes, pixels and split.

## Corrections of the ground truth

The ground truth of two datasets is corrected before scoring.

- Bonn: the dataset page gives a matrix that converts the pose of the motion-capture marker into the pose of
  the camera. Its 3 × 3 part is a rotation times 1.0593. The poses use the rotation, and the depth is
  multiplied by 1.0593.
- 7-Scenes: the depth maps and the poses belong to the depth camera, and the dataset has no calibration
  between its two cameras. A point x of the depth camera (focal length 585) is moved to R₂(R₁x + t), and then
  projected to the nearest pixel of the colour camera (focal length 525). Both principal points are (320, 240).
  R₁ and t are the values that are commonly used for this dataset, from the calibration of another Kinect.
  R₂ turns by −0.24, 0.47 and 0.68 degrees about the x, y and z axes, in this order. We chose it so that the
  edges in depth and colour coincide.

```
R₁ =  0.999965180  0.002676513 -0.007904101      t = -0.025558943
     -0.002740931  0.999963028 -0.008150452           0.000101096
      0.007881994  0.008171833  0.999935546           0.002031832   (metres)
```

## Uncertainty

The native uncertainty is σ = α / C, and z is the error divided by σ. The bins are 14 intervals of
x = ln(C − 1) with edges from −3 to 4 in steps of 0.5. Pixels outside the bins enter the pooled ranking
only. UniDepth v2, Metric3D v2 and Trust3R have no such confidence and use bins of width 0.5 in ln σ.

The error is that of the training loss. Geo4D is an exception: its uncertainty was trained on the error with
which its autoencoder reconstructs ground-truth maps, and the rows score the error of the prediction.

The loss of Depth Anything 3 compares the raw depth with the ground truth divided by the mean distance of its
points. The raw depth therefore has to be on the right scale, and an error of this scale counts. The variant
`scaled` in `measurements/` leaves it out. It multiplies the depth of a clip by the median ratio of the true to
the predicted depth.

## Statistics

- Pooled ranking: Spearman correlation of σ and the error over all scored pixels of a setting. Pixels
  with x ≤ −5 count as ties.
- Ranking in an image: the same over the binned pixels of an image, with at least 100 of them. The value
  of a setting is the median over its images.
- Level of a bin: mean of z. The level L of a setting is the geometric mean of the bin levels, weighted
  by the pixels, over the bins with at least 5,000 pixels.
- Slope b: weighted least-squares fit of the log mean error on ln σ over the same bins, with at least
  four of them. The slope of a corrected uncertainty is fitted on the held-out scenes, over the bins with at
  least 5,000 pixels there.
- Lowest and top bin: the least and the most confident bin with pixels in at least half of the settings of
  a model.
- Failing bins: the 95 % interval of the level, from 1,000 resamples of the scenes, lies above 1.10 or
  below 0.90. A bin is tested when it has at least 5,000 pixels from at least three scenes.
- KITTI: where the error needs a pose, a bin is not tested when the error that the noise of the GPS/IMU
  poses can cause exceeds 20 % of the median error of the bin. For the self outputs of DUSt3R, MonST3R and
  CUT3R and the depth of VGGT and Depth Anything 3, the pose enters only through the normalization. The rule
  counts the noise in full there and therefore leaves out more bins than necessary. All these bins are in the column `excluded_bins` of
  `measurements/settings.csv`. Settings that also score the clips without a pose (13 scenes) have none. The
  files of the other KITTI settings hold all 13 scenes, and their intervals resample all 13.
- Coverage: the 90 % interval of a Gamma distribution with mean one, whose shape is fitted on the
  calibration scenes. It is the share of the covered pixels of a held-out scene, averaged over the
  held-out scenes with at least 50 pixels.
- Marigold: the level is the median of z divided by 0.9423, which is the value of a calibrated ensemble
  of ten samples. The interval of 90 % reaches 2.8476 times the spread. Both numbers hold for the median of
  the pipeline, which is the fifth smallest of the ten samples, for the depth and for the spread.

Half of the scenes of a setting calibrate and the rest are held out. The seeds of the intervals are in
`measurements/settings.csv`.
