from __future__ import annotations

from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel

_OPENCV_COEFFICIENT_COUNTS = (4, 5, 8, 12, 14)


class RadialTangentialCameraModel(CameraModel):
    """
    Perspective projection with OpenCV's rational radial, tangential, and thin prism distortion.

    For normalized coordinates (x, y) with ``r2 = x² + y²``, the distorted
    coordinates are

    - ``x' = x·q + 2·p1·x·y + p2·(r2 + 2x²) + s1·r2 + s2·r2²``
    - ``y' = y·q + p1·(r2 + 2y²) + 2·p2·x·y + s3·r2 + s4·r2²``

    with ``q = (1 + k1·r2 + k2·r2² + k3·r2³) / (1 + k4·r2 + k5·r2² + k6·r2³)``. The
    parameters after the linear ones follow OpenCV's order of distortion
    coefficients. This covers COLMAP's SIMPLE_RADIAL, RADIAL, OPENCV, and FULL_OPENCV
    with the unused coefficients at zero. Unprojection inverts the distortion by
    Newton's method; rays where it does not converge are invalid.
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = (
        "k1",
        "k2",
        "p1",
        "p2",
        "k3",
        "k4",
        "k5",
        "k6",
        "s1",
        "s2",
        "s3",
        "s4",
    )

    @classmethod
    def create(
        cls,
        *,
        fx: npt.ArrayLike,
        fy: npt.ArrayLike,
        cx: npt.ArrayLike,
        cy: npt.ArrayLike,
        skew: npt.ArrayLike = 0.0,
        k1: npt.ArrayLike = 0.0,
        k2: npt.ArrayLike = 0.0,
        p1: npt.ArrayLike = 0.0,
        p2: npt.ArrayLike = 0.0,
        k3: npt.ArrayLike = 0.0,
        k4: npt.ArrayLike = 0.0,
        k5: npt.ArrayLike = 0.0,
        k6: npt.ArrayLike = 0.0,
        s1: npt.ArrayLike = 0.0,
        s2: npt.ArrayLike = 0.0,
        s3: npt.ArrayLike = 0.0,
        s4: npt.ArrayLike = 0.0,
    ) -> Self:
        """
        Create the model from named parameters, which broadcast together.

        Parameters
        ----------
        fx, fy, cx, cy, skew : array_like
            Intrinsic matrix entries in pixels; ``skew`` defaults to 0.
        k1, k2, k3, k4, k5, k6 : array_like
            Radial coefficients of the numerator (k1-k3) and denominator (k4-k6).
        p1, p2 : array_like
            Tangential coefficients.
        s1, s2, s3, s4 : array_like
            Thin prism coefficients.

        Raises
        ------
        ValueError
            If a focal length is not positive.
        """
        return cls.from_named_parameters(
            {
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "skew": skew,
                "k1": k1,
                "k2": k2,
                "p1": p1,
                "p2": p2,
                "k3": k3,
                "k4": k4,
                "k5": k5,
                "k6": k6,
                "s1": s1,
                "s2": s2,
                "s3": s3,
                "s4": s4,
            }
        )

    @classmethod
    def from_opencv(
        cls, camera_matrix: npt.ArrayLike, distortion_coefficients: npt.ArrayLike
    ) -> Self:
        """
        Create the model from OpenCV's camera matrix and distortion coefficients.

        Parameters
        ----------
        camera_matrix : array_like
            Camera matrices with shape (..., 3, 3).
        distortion_coefficients : array_like
            Coefficients with shape (..., C), where C is 4, 5, 8, 12, or 14 in
            OpenCV's order. The tilt coefficients of C = 14 must be zero.

        Raises
        ------
        ValueError
            If the shapes are invalid, the matrix is not upper triangular with a
            unit bottom row, or a tilt coefficient is not zero.
        """
        matrix = np.asarray(camera_matrix, dtype=np.float64)
        coefficients = np.asarray(distortion_coefficients, dtype=np.float64)
        if (
            coefficients.ndim == 0
            or coefficients.shape[-1] not in _OPENCV_COEFFICIENT_COUNTS
        ):
            raise ValueError(
                f"Invalid distortion coefficients: must have {_OPENCV_COEFFICIENT_COUNTS} entries, got shape {coefficients.shape}."
            )
        if (
            coefficients.shape[-1] == 14
            and np.count_nonzero(coefficients[..., 12:]) > 0
        ):
            raise ValueError(
                "Invalid distortion coefficients: tilt coefficients are not supported."
            )
        linear = cls.linear_parameters_from_matrix(matrix)
        padded = np.zeros((*coefficients.shape[:-1], 12), dtype=np.float64)
        count = min(coefficients.shape[-1], 12)
        padded[..., :count] = coefficients[..., :count]
        return cls(parameters=cls._concatenate_parameters(linear, padded))

    @property
    def opencv_distortion_coefficients(self) -> FloatArray:
        """Return the 12 distortion coefficients in OpenCV's order, with shape (..., 12)."""
        return self.extra_parameters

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
        x = normalized[..., 0]
        y = normalized[..., 1]
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        numerator = (
            1.0
            + self._column("k1") * r2
            + self._column("k2") * r4
            + self._column("k3") * r6
        )
        denominator = (
            1.0
            + self._column("k4") * r2
            + self._column("k5") * r4
            + self._column("k6") * r6
        )
        radial = numerator / denominator
        p1 = self._column("p1")
        p2 = self._column("p2")
        distorted_x = (
            x * radial
            + 2.0 * p1 * x * y
            + p2 * (r2 + 2.0 * x * x)
            + self._column("s1") * r2
            + self._column("s2") * r4
        )
        distorted_y = (
            y * radial
            + p1 * (r2 + 2.0 * y * y)
            + 2.0 * p2 * x * y
            + self._column("s3") * r2
            + self._column("s4") * r4
        )
        return np.stack([distorted_x, distorted_y], axis=-1)

    @override
    def _normalize(self, points: FloatArray) -> tuple[FloatArray, BoolArray]:
        normalized, is_valid = self._perspective_from_camera(points)
        return self.distort(normalized), is_valid

    @override
    def _denormalize(self, normalized: FloatArray) -> tuple[FloatArray, BoolArray]:
        undistorted, is_converged = self._invert_distortion(normalized, self.distort)
        return self._camera_from_perspective(undistorted), is_converged
