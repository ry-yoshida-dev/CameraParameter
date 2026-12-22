from __future__ import annotations

from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel

# Below this squared value, closed forms lose precision and their Taylor series are used.
_SERIES_THRESHOLD = 1e-4


class FieldOfViewCameraModel(CameraModel):
    """
    Perspective projection with the field-of-view distortion of Devernay and Faugeras.

    Normalized coordinates at radius r move to radius ``atan(2·r·tan(ω/2)) / ω``
    along the same direction. This is COLMAP's FOV, and ``omega`` must lie in
    [0, π). Unprojection is closed-form; radii at or beyond ``π / (2ω)`` are invalid.
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = ("omega",)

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
    def _validate_extra_parameters(self, extra_parameters: FloatArray) -> None:
        omega = extra_parameters[..., 0]
        if np.any(omega < 0.0) or np.any(omega >= np.pi):
            raise ValueError("Invalid omega: must lie in [0, π).")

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
        omega = self._column("omega")
        radius2 = np.sum(normalized * normalized, axis=-1)
        radius = np.sqrt(radius2)
        tangent = np.tan(omega / 2.0)
        safe_omega = np.where(omega > 0.0, omega, 1.0)
        safe_radius = np.where(radius > 0.0, radius, 1.0)
        exact = np.arctan(2.0 * safe_radius * tangent) / (safe_radius * safe_omega)
        small_radius = (
            2.0
            * tangent
            * (3.0 - 4.0 * radius2 * tangent * tangent)
            / (3.0 * safe_omega)
        )
        small_omega = 1.0 + omega * omega / 12.0 - omega * omega * radius2 / 3.0
        factor = np.where(
            omega * omega < _SERIES_THRESHOLD,
            small_omega,
            np.where(radius2 < _SERIES_THRESHOLD, small_radius, exact),
        )
        return normalized * factor[..., np.newaxis]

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
        omega = self._column("omega")
        radius2 = np.sum(normalized * normalized, axis=-1)
        radius = np.sqrt(radius2)
        tangent = np.tan(omega / 2.0)
        safe_tangent = np.where(tangent > 0.0, tangent, 1.0)
        safe_radius = np.where(radius > 0.0, radius, 1.0)
        exact = np.tan(safe_radius * omega) / (2.0 * safe_radius * safe_tangent)
        small_radius = (
            omega / (2.0 * safe_tangent) * (1.0 + radius2 * omega * omega / 3.0)
        )
        small_omega = 1.0 + omega * omega * (radius2 / 3.0 - 1.0 / 12.0)
        factor = np.where(
            omega * omega < _SERIES_THRESHOLD,
            small_omega,
            np.where(radius2 < _SERIES_THRESHOLD, small_radius, exact),
        )
        is_valid = radius * omega < np.pi / 2.0
        return normalized * factor[..., np.newaxis], is_valid

    @override
    def _normalize(self, points: FloatArray) -> tuple[FloatArray, BoolArray]:
        normalized, is_valid = self._perspective_from_camera(points)
        return self.distort(normalized), is_valid

    @override
    def _denormalize(self, normalized: FloatArray) -> tuple[FloatArray, BoolArray]:
        undistorted, is_valid = self.undistort(normalized)
        return self._camera_from_perspective(undistorted), is_valid
