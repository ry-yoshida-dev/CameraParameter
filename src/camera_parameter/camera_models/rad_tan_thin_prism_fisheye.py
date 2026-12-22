from __future__ import annotations

from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel


class RadTanThinPrismFisheyeCameraModel(CameraModel):
    """
    Fisheye projection with a polynomial in θ², then tangential and thin prism distortion.

    The point is first scaled to angle coordinates (u, v) whose length is its angle θ
    from the viewing direction. With ``q = 1 + k0·θ² + k1·θ⁴ + ... + k5·θ¹²``,
    ``(x, y) = q·(u, v)`` and ``r2 = x² + y²``, the distorted coordinates are

    - ``x' = x + 2·p1·x·y + p0·(r2 + 2x²) + s0·r2 + s1·r2²``
    - ``y' = y + 2·p0·x·y + p1·(r2 + 2y²) + s2·r2 + s3·r2²``

    This is COLMAP's RAD_TAN_THIN_PRISM_FISHEYE, with the parameters in its order.
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = (
        "k0",
        "k1",
        "k2",
        "k3",
        "k4",
        "k5",
        "p0",
        "p1",
        "s0",
        "s1",
        "s2",
        "s3",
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
        k0: npt.ArrayLike = 0.0,
        k1: npt.ArrayLike = 0.0,
        k2: npt.ArrayLike = 0.0,
        k3: npt.ArrayLike = 0.0,
        k4: npt.ArrayLike = 0.0,
        k5: npt.ArrayLike = 0.0,
        p0: npt.ArrayLike = 0.0,
        p1: npt.ArrayLike = 0.0,
        s0: npt.ArrayLike = 0.0,
        s1: npt.ArrayLike = 0.0,
        s2: npt.ArrayLike = 0.0,
        s3: npt.ArrayLike = 0.0,
    ) -> Self:
        """
        Create the model from named parameters, which broadcast together.

        Parameters
        ----------
        fx, fy, cx, cy, skew : array_like
            Intrinsic matrix entries in pixels; ``skew`` defaults to 0.
        k0, k1, k2, k3, k4, k5 : array_like
            Coefficients of θ² to θ¹².
        p0, p1 : array_like
            Tangential coefficients.
        s0, s1, s2, s3 : array_like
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
                "k0": k0,
                "k1": k1,
                "k2": k2,
                "k3": k3,
                "k4": k4,
                "k5": k5,
                "p0": p0,
                "p1": p1,
                "s0": s0,
                "s1": s1,
                "s2": s2,
                "s3": s3,
            }
        )

    def distort(self, normalized: FloatArray) -> FloatArray:
        """
        Apply the distortion to angle coordinates.

        Parameters
        ----------
        normalized : FloatArray
            Undistorted angle coordinates with shape (..., M, 2).

        Returns
        -------
        FloatArray
            Distorted coordinates with shape (..., M, 2).
        """
        theta2 = np.sum(normalized * normalized, axis=-1)
        polynomial = np.zeros_like(theta2)
        for name in ("k5", "k4", "k3", "k2", "k1", "k0"):
            polynomial = theta2 * (self._column(name) + polynomial)
        x = normalized[..., 0] * (1.0 + polynomial)
        y = normalized[..., 1] * (1.0 + polynomial)
        r2 = x * x + y * y
        p0 = self._column("p0")
        p1 = self._column("p1")
        distorted_x = (
            x
            + 2.0 * p1 * x * y
            + p0 * (r2 + 2.0 * x * x)
            + self._column("s0") * r2
            + self._column("s1") * r2 * r2
        )
        distorted_y = (
            y
            + 2.0 * p0 * x * y
            + p1 * (r2 + 2.0 * y * y)
            + self._column("s2") * r2
            + self._column("s3") * r2 * r2
        )
        return np.stack([distorted_x, distorted_y], axis=-1)

    @override
    def _normalize(self, points: FloatArray) -> tuple[FloatArray, BoolArray]:
        angles, is_valid = self._fisheye_from_camera(points)
        return self.distort(angles), is_valid

    @override
    def _denormalize(self, normalized: FloatArray) -> tuple[FloatArray, BoolArray]:
        angles, is_converged = self._invert_distortion(normalized, self.distort)
        directions, is_in_range = self._camera_from_fisheye(angles)
        return directions, is_converged & is_in_range
