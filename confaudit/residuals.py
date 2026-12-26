"""Errors of the ten core models, as their training losses measure them.

The error of a pixel is the distance between the predicted and the true point,
or the difference of the two depths, after the normalization of the training
loss. It is computed at the pixels of the ground truth. Each of them takes the
prediction and the confidence of the nearest pixel in the output of the model.

Outputs are arrays of shape (height, width) for a depth or a confidence and
(height, width, 3) for points. Every function returns one error per scored
ground-truth pixel of a view, in the order of ``View.points``, and NaN where a
pixel cannot be compared. ``View.read`` gives the confidence of the same pixels.

    DUSt3R, MonST3R   pair_errors
    MASt3R            pair_errors with metric=True, or False for the scene-normalized branch
    Pow3R             pair_errors, and frame_errors for the second view in its own camera
    CUT3R             cut3r_errors, with metric=False for the scene-normalized branch
    St4RTrack         frame_errors with camera=views[0] and divisor=3
    VGGT              vggt_errors
    StreamVGGT        streamvggt_errors, or streamvggt_teacher_errors against its teacher
    WinT3R            wint3r_errors
    Depth Anything 3  da3_errors, or da3_scaled_errors after one scale per clip

The scene-normalized branch applies to MASt3R and CUT3R on BlendedMVS, CO3Dv2 and DL3DV.
"""

from dataclasses import dataclass

import numpy as np

MIN_DEPTH = 0.1


@dataclass
class Grid:
    """Position of the model input in an image that is resized and then cropped."""

    image: tuple  # width and height of the image
    scale: tuple  # resize factor of the width and of the height
    crop: tuple  # left and top border of the crop in the resized image
    size: tuple  # width and height of the model input

    def nearest(self, u, v, width, height):
        """Nearest model pixel of the pixels (u, v) of a map that shows the whole image."""
        # Many pixels lie halfway between two model pixels, and the order of the operations decides the rounding.
        x = (u + 0.5) * (self.image[0] / width) - 0.5
        y = (v + 0.5) * (self.image[1] / height) - 0.5
        x = np.round((x + 0.5) * self.scale[0] - 0.5 - self.crop[0]).astype(np.int64)
        y = np.round((y + 0.5) * self.scale[1] - 0.5 - self.crop[1]).astype(np.int64)
        return x, y, (x >= 0) & (x < self.size[0]) & (y >= 0) & (y < self.size[1])

    def read_mask(self, mask):
        """A mask that shows the whole image, read at the nearest pixel of every model pixel."""
        height, width = mask.shape
        y, x = np.mgrid[0 : self.size[1], 0 : self.size[0]].astype(np.float64)
        x = (x + self.crop[0] + 0.5) / self.scale[0] - 0.5
        y = (y + self.crop[1] + 0.5) / self.scale[1] - 0.5
        inside = (x > -0.5) & (x < self.image[0] - 0.5) & (y > -0.5) & (y < self.image[1] - 0.5)
        u = np.clip(np.round((x + 0.5) * (width / self.image[0]) - 0.5), 0, width - 1).astype(np.int64)
        v = np.clip(np.round((y + 0.5) * (height / self.image[1]) - 0.5), 0, height - 1).astype(np.int64)
        return mask[v, u] & inside


@dataclass
class View:
    """Scored ground-truth pixels of one frame."""

    points: np.ndarray  # (N, 3) points in the camera of the frame, with x right, y down and z forward
    column: np.ndarray  # (N,) nearest model pixel
    row: np.ndarray  # (N,)
    mask: np.ndarray  # (height, width) model pixels with a scored ground-truth pixel
    pose: np.ndarray  # (4, 4) camera to world in the same axes, or None

    @classmethod
    def from_depth(cls, depth, valid, K, pose, grid, max_depth):
        """``depth`` is the distance along the optical axis, and integer pixel coordinates are pixel centres."""
        depth = np.asarray(depth, np.float64)
        v, u = np.nonzero(valid & (depth >= MIN_DEPTH) & (depth <= max_depth))
        column, row, inside = grid.nearest(u, v, *depth.shape[::-1])
        u, v, column, row = u[inside], v[inside], column[inside], row[inside]
        d = depth[v, u]
        points = np.stack([(u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d], axis=-1)
        scored = np.zeros(depth.shape, bool)
        scored[v, u] = True
        return cls(points, column, row, grid.read_mask(scored), pose)

    def read(self, output):
        """An output of the model at the nearest pixels."""
        return output[self.row, self.column].astype(np.float64)

    def points_in(self, camera):
        """The ground-truth points in the camera of another view."""
        if camera is self:
            return self.points
        transform = np.linalg.inv(camera.pose) @ self.pose
        return self.points @ transform[:3, :3].T + transform[:3, 3]


def mean_distance(clouds, weights=None):
    """Mean distance to the origin over the points of all clouds."""
    distance = np.concatenate([np.linalg.norm(cloud.astype(np.float64), axis=-1) for cloud in clouds])
    return np.average(distance, weights=None if weights is None else np.concatenate(weights))


def _distance(prediction, target, behind=None):
    """Distance per pixel. Pixels behind the camera in which the points are compared get NaN."""
    error = np.linalg.norm(prediction - target, axis=-1)
    return error if behind is None else np.where(behind, np.nan, error)


def pair_errors(points_a, points_b, a, b, metric=False):
    """Errors of both views of an image pair.

    ``points_a`` and ``points_b`` are the two pointmaps of one forward pass,
    both in the camera of view a. Prediction and ground truth are each divided
    by the mean distance of their points over the two views. On the metric
    branch both are divided by the factor of the ground truth.

    The self confidence of a frame belongs to view a and the cross confidence
    to view b. The audit takes the self error of a frame from the pair with the
    first frame of the clip as view b, or with the second frame for the first
    one, and the cross error from the pair with the first frame as view a.
    """
    target_b = b.points_in(a)
    truth = mean_distance([a.points, target_b])
    predicted = truth if metric else mean_distance([points_a[a.mask], points_b[b.mask]])
    return (
        _distance(a.read(points_a) / predicted, a.points / truth),
        _distance(b.read(points_b) / predicted, target_b / truth, target_b[:, 2] <= 0),
    )


def frame_errors(points, view, camera=None, divisor=1):
    """Errors of one frame whose factors use the points of this frame alone.

    St4RTrack divides the sum of the distances by the number of coordinates
    instead of the number of points, which makes its factor three times smaller.
    """
    target = view.points_in(camera or view)
    predicted = mean_distance([points[view.mask]]) / divisor
    truth = mean_distance([target]) / divisor
    return _distance(view.read(points) / predicted, target / truth, target[:, 2] <= 0)


def cut3r_errors(points, conf, views, metric=True):
    """Errors of CUT3R for all frames of a clip.

    ``points`` and ``conf`` are dictionaries with the keys "self", for points
    in the camera of their own frame, and "cross", for points in the camera of
    the first frame. Each holds a list over the frames. One factor per clip
    runs over both kinds of points and weights every point by ln C.
    """

    def weight(confidence):
        return np.maximum(np.log(np.maximum(confidence, 1.0)), 1e-3)

    outputs = [(name, k) for k in range(len(views)) for name in ("self", "cross")]
    target = {(name, k): views[k].points_in(views[k] if name == "self" else views[0]) for name, k in outputs}
    truth = mean_distance(target.values(), [weight(views[k].read(conf[name][k])) for name, k in outputs])
    predicted = truth
    if not metric:
        clouds = [points[name][k][views[k].mask] for name, k in outputs]
        predicted = mean_distance(clouds, [weight(conf[name][k][views[k].mask].astype(float)) for name, k in outputs])
    errors = {"self": [], "cross": []}
    for name, k in outputs:
        t = target[name, k]
        errors[name].append(_distance(views[k].read(points[name][k]) / predicted, t / truth, t[:, 2] <= 0))
    return errors


def vggt_errors(outputs, views):
    """Errors of VGGT for all frames of a clip, for its depths or its points in the first camera.

    Only the ground truth is normalized, by the mean distance of the points of
    the clip to the centre of the first camera.
    """
    targets = [view.points_in(views[0]) for view in views]
    factor = mean_distance(targets)
    errors = []
    for output, view, target in zip(outputs, views, targets):
        if output.ndim == 2:
            errors.append(np.abs(view.read(output) - view.points[:, 2] / factor))
        else:
            errors.append(_distance(view.read(output), target / factor, target[:, 2] <= 0))
    return errors


def _streamvggt_factor(points):
    return np.clip(np.linalg.norm(points, axis=-1).sum() / (len(points) + 1e-3), 1e-3, 1e3)


def _streamvggt_align(prediction, target, fitted):
    """Mean absolute error over the coordinates after a least-squares scale and shift."""
    p, t = prediction[fitted], target[fitted]
    p_mean, t_mean = p.mean(0), t.mean(0)
    scale = ((p - p_mean) * (t - t_mean)).sum() / max(((p - p_mean) ** 2).sum(), 1e-6)
    return np.abs(scale * (prediction - p_mean) + t_mean - target).mean(-1)


def streamvggt_errors(output, view, first):
    """Errors of StreamVGGT against ground truth for one frame, for its depth or its points in the first camera."""
    coordinates = 1 if output.ndim == 2 else 3
    output = output.astype(np.float64).reshape(*output.shape[:2], coordinates)
    target = view.points[:, 2:] if coordinates == 1 else view.points_in(first)
    prediction = view.read(output) / _streamvggt_factor(output[view.mask])
    scored = target[:, -1] > 0
    error = _streamvggt_align(prediction, target / _streamvggt_factor(target), scored)
    return np.where(scored, error, np.nan)


def streamvggt_teacher_errors(output, teacher, view):
    """Errors of StreamVGGT against the same output of VGGT for one frame.

    The two networks share a pixel grid, and the errors belong to the model
    pixels in ``view.mask``. The scale and the shift use all pixels of the frame.
    """
    coordinates = 1 if output.ndim == 2 else 3
    output, teacher = (a.astype(np.float64).reshape(*a.shape[:2], coordinates) for a in (output, teacher))
    prediction = output.reshape(-1, coordinates) / _streamvggt_factor(output[view.mask])
    target = teacher.reshape(-1, coordinates) / _streamvggt_factor(teacher[view.mask])
    return _streamvggt_align(prediction, target, slice(None))[view.mask.ravel()]


def wint3r_errors(points, conf, views):
    """Errors of WinT3R for all frames of a clip, for its points in the camera of each frame.

    One factor per clip on each side, which weights every point by ln C.
    """

    def weight(confidence):
        return np.maximum(np.log(np.maximum(confidence, 1.0)), 1e-8)

    predicted = mean_distance(
        [p[v.mask] for p, v in zip(points, views)],
        [weight(c[v.mask].astype(np.float64)) for c, v in zip(conf, views)],
    )
    truth = mean_distance([v.points for v in views], [weight(v.read(c)) for c, v in zip(conf, views)])
    return [_distance(v.read(p) / predicted, v.points / truth) for p, v in zip(points, views)]


def da3_errors(depths, views, reference):
    """Errors of Depth Anything 3 for all frames of a clip.

    Only the ground truth is normalized, by the mean distance of the points of
    the clip to the centre of the reference view. The model chooses this view,
    and ``reference`` is its index. Its predicted camera is the identity.
    """
    factor = mean_distance([view.points_in(views[reference]) for view in views])
    return [np.abs(view.read(depth) - view.points[:, 2] / factor) for depth, view in zip(depths, views)]


def da3_scaled_errors(depths, views):
    """The same after one scale per clip, the median ratio to the ground truth, which needs no poses.

    The error is divided by the mean distance of the points to their own camera.
    """
    prediction = [view.read(depth) for depth, view in zip(depths, views)]
    target = [view.points[:, 2] for view in views]
    ratio = np.concatenate([t / np.where(p > 1e-6, p, np.nan) for p, t in zip(prediction, target)])
    scale, factor = np.nanmedian(ratio), mean_distance([view.points for view in views])
    return [np.abs(scale * p - t) / factor for p, t in zip(prediction, target)]
