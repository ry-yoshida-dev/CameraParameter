from __future__ import annotations

from functools import cached_property
from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel
from ..lens import (
    DistortedProjection,
    NormalizedDerivatives,
    RadialTangentialDistortion,
    RayProjection,
)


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

    _LENS: ClassVar[DistortedProjection] = DistortedProjection(
        RayProjection.EQUIDISTANT,
        RadialTangentialDistortion.from_names(
            EXTRA_PARAMETER_NAMES,
            numerator=("k1", "k2", "k3", "k4"),
            tangential=("p1", "p2"),
            prism_x=("sx1",),
            prism_y=("sy1",),
        ),
    )
    """Equidistant angle coordinates followed by Brown-Conrady terms on them."""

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
