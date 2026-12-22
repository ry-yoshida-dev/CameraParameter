from __future__ import annotations

from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel


class ThinPrismFisheyeCameraModel(CameraModel):
    """
    Fisheye projection with radial, tangential, and thin prism distortion, as in COLMAP.

    The point is first scaled to angle coordinates (u, v) whose length is its angle θ
    from the viewing direction. With ``r2 = u² + v²``, the distorted coordinates are

    - ``u' = u·(1 + k1·r2 + k2·r2² + k3·r2³ + k4·r2⁴) + 2·p1·u·v + p2·(r2 + 2u²) + sx1·r2``
    - ``v' = v·(1 + k1·r2 + k2·r2² + k3·r2³ + k4·r2⁴) + 2·p2·u·v + p1·(r2 + 2v²) + sy1·r2``

    This is COLMAP's THIN_PRISM_FISHEYE, with the parameters in its order.
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = (
        "k1",
        "k2",
        "p1",
        "p2",
        "k3",
        "k4",
        "sx1",
        "sy1",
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
        sx1: npt.ArrayLike = 0.0,
        sy1: npt.ArrayLike = 0.0,
    ) -> Self:
        """
        Create the model from named parameters, which broadcast together.

        Parameters
        ----------
        fx, fy, cx, cy, skew : array_like
            Intrinsic matrix entries in pixels; ``skew`` defaults to 0.
        k1, k2, k3, k4 : array_like
            Radial coefficients.
        p1, p2 : array_like
            Tangential coefficients.
        sx1, sy1 : array_like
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
                "sx1": sx1,
                "sy1": sy1,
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
        u = normalized[..., 0]
        v = normalized[..., 1]
        r2 = u * u + v * v
        radial = r2 * (
            self._column("k1")
            + r2
            * (self._column("k2") + r2 * (self._column("k3") + r2 * self._column("k4")))
        )
        p1 = self._column("p1")
        p2 = self._column("p2")
        distorted_u = (
            u
            + u * radial
            + 2.0 * p1 * u * v
            + p2 * (r2 + 2.0 * u * u)
            + self._column("sx1") * r2
        )
        distorted_v = (
            v
            + v * radial
            + 2.0 * p2 * u * v
            + p1 * (r2 + 2.0 * v * v)
            + self._column("sy1") * r2
        )
        return np.stack([distorted_u, distorted_v], axis=-1)

    @override
    def _normalize(self, points: FloatArray) -> tuple[FloatArray, BoolArray]:
        angles, is_valid = self._fisheye_from_camera(points)
        return self.distort(angles), is_valid

    @override
    def _denormalize(self, normalized: FloatArray) -> tuple[FloatArray, BoolArray]:
        angles, is_converged = self._invert_distortion(normalized, self.distort)
        directions, is_in_range = self._camera_from_fisheye(angles)
        return directions, is_converged & is_in_range
