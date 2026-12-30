from __future__ import annotations

from functools import cached_property
from typing import ClassVar, override

import numpy as np
from array_type import BoolArray, FloatArray

from .camera_model import CameraModel
from .lens import DistortedProjection, NormalizedDerivatives


class DistortedCameraModel(CameraModel):
    """
    Camera model whose map to normalized coordinates is a ``DistortedProjection``.

    Subclass this class to add a camera model that distorts the coordinates of a ray
    projection: set ``EXTRA_PARAMETER_NAMES`` and ``_LENS``, whose coefficient columns
    follow those names.
    """

    _LENS: ClassVar[DistortedProjection]
    """Ray projection and distortion of the model."""

    def distort(self, normalized: FloatArray) -> FloatArray:
        """
        Apply the distortion to the coordinates of the model's ray projection.

        Parameters
        ----------
        normalized : FloatArray
            Undistorted coordinates with shape (..., M, 2): normalized coordinates for
            perspective models, angle coordinates for fisheye models.

        Returns
        -------
        FloatArray
            Distorted coordinates with shape (..., M, 2).
        """
        return self._LENS.distortion.distort(normalized, self._coefficients)

    @cached_property
    def _radius_limit(self) -> FloatArray:
        """Return the radius limit of the invertible domain with shape (..., 1)."""
        return self._LENS.radius_limit(self.extra_parameters)[..., np.newaxis]

    @override
    def _normalize(
        self, points: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        return self._LENS.normalize(points, coefficients, self._radius_limit)

    @override
    def _differentiate(
        self, points: FloatArray, coefficients: FloatArray
    ) -> NormalizedDerivatives:
        return self._LENS.differentiate(points, coefficients, self._radius_limit)

    @override
    def _denormalize(
        self, normalized: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        return self._LENS.denormalize(normalized, coefficients, self._radius_limit)
