from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, FloatArray


@dataclass(frozen=True)
class ProjectionJacobians:
    """
    Derivatives of projected pixel coordinates at each point.

    Parameters
    ----------
    points : FloatArray
        d(pixel) / d(point) with shape (..., M, 2, 3), for points in the frame the
        projection was given them in.
    parameters : FloatArray
        d(pixel) / d(camera model parameters) with shape (..., M, 2, P), with the
        parameters in the order of ``CameraModel.parameter_names()``.
    is_valid : BoolArray
        Whether each point projects validly, together with the points the
        derivatives were sampled at, with shape (..., M). Derivatives of invalid
        points are unspecified.
    """

    points: FloatArray
    parameters: FloatArray
    is_valid: BoolArray
