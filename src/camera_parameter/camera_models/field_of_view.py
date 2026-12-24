from __future__ import annotations

from functools import cached_property
from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel
from ..lens import (
    DistortedProjection,
    FieldOfViewDistortion,
    NormalizedDerivatives,
    RayProjection,
)


class FieldOfViewCameraModel(CameraModel):
    """
    Perspective projection with the field-of-view distortion of Devernay and Faugeras.

    Normalized coordinates at radius r move to radius ``atan(2·r·tan(ω/2)) / ω``
    along the same direction. This is COLMAP's FOV, and ``omega`` must lie in
    [0, π). Projection, unprojection, and their derivatives are closed-form and exact
    at the principal point and at ω = 0; radii at or beyond ``π / (2ω)`` are invalid.
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = ("omega",)
    EXTRA_PARAMETER_REQUIREMENT: ClassVar[str] = "omega must lie in [0, π)"

    _LENS: ClassVar[DistortedProjection] = DistortedProjection(
        RayProjection.PERSPECTIVE,
        FieldOfViewDistortion(omega=EXTRA_PARAMETER_NAMES.index("omega")),
    )
    """Perspective division followed by the field-of-view distortion."""

    @classmethod
    def create(
        cls,
        *,
        fx: npt.ArrayLike,
        fy: npt.ArrayLike,
        cx: npt.ArrayLike,
        cy: npt.ArrayLike,
        omega: npt.ArrayLike,
        skew: npt.ArrayLike = 0.0,
    ) -> Self:
        """
        Create the model from named parameters, which broadcast together.

        Parameters
        ----------
        fx, fy, cx, cy, skew : array_like
            Intrinsic matrix entries in pixels; ``skew`` defaults to 0.
        omega : array_like
            Field of view parameter ω in radians, in [0, π).

        Raises
        ------
        ValueError
            If a focal length is not positive or ``omega`` is out of range.
        """
        return cls.from_named_parameters(
            {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "skew": skew, "omega": omega}
        )

    @override
    @classmethod
    def _extra_parameter_validity(cls, extra_parameters: FloatArray) -> BoolArray:
        omega = extra_parameters[..., 0]
        return np.greater_equal(omega, 0.0) & np.less(omega, np.pi)

    def distort(self, normalized: FloatArray) -> FloatArray:
        """
        Apply the distortion to normalized coordinates.

        Parameters
        ----------
        normalized : FloatArray
            Undistorted normalized coordinates with shape (..., M, 2).

        Returns
        -------
        FloatArray
            Distorted normalized coordinates with shape (..., M, 2).
        """
        return self._LENS.distortion.distort(normalized, self._coefficients)

    def undistort(self, normalized: FloatArray) -> tuple[FloatArray, BoolArray]:
        """
        Invert the distortion in closed form.

        Parameters
        ----------
        normalized : FloatArray
            Distorted normalized coordinates with shape (..., M, 2).

        Returns
        -------
        tuple[FloatArray, BoolArray]
            Undistorted coordinates with shape (..., M, 2), and whether each radius
            lies below ``π / (2ω)``.
        """
        return self._LENS.distortion.undistort(
            normalized, self._coefficients, self._radius_limit
        )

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
