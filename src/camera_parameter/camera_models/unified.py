from __future__ import annotations

from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel


class UnifiedCameraModel(CameraModel):
    """
    The enhanced unified camera model (EUCM) of Khomchenko et al.

    A point (X, Y, Z) maps to normalized coordinates ``(X, Y) / (α·ρ + (1 - α)·Z)``
    with ``ρ = sqrt(β·(X² + Y²) + Z²)``. ``alpha`` must lie in [0, 1] and ``beta``
    must be positive; α = 0 is the pinhole model. This is COLMAP's EUCM.
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = ("alpha", "beta")

    @classmethod
    def create(
        cls,
        *,
        fx: npt.ArrayLike,
        fy: npt.ArrayLike,
        cx: npt.ArrayLike,
        cy: npt.ArrayLike,
        alpha: npt.ArrayLike,
        beta: npt.ArrayLike,
        skew: npt.ArrayLike = 0.0,
    ) -> Self:
        """
        Create the model from named parameters, which broadcast together.

        Parameters
        ----------
        fx, fy, cx, cy, skew : array_like
            Intrinsic matrix entries in pixels; ``skew`` defaults to 0.
        alpha : array_like
            Weight of the projection onto the ellipsoid, in [0, 1].
        beta : array_like
            Shape of the ellipsoid, positive.

        Raises
        ------
        ValueError
            If a focal length is not positive or alpha or beta is out of range.
        """
        return cls.from_named_parameters(
            {
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "skew": skew,
                "alpha": alpha,
                "beta": beta,
            }
        )

    @override
    def _validate_extra_parameters(self, extra_parameters: FloatArray) -> None:
        alpha = extra_parameters[..., 0]
        beta = extra_parameters[..., 1]
        if np.any(alpha < 0.0) or np.any(alpha > 1.0):
            raise ValueError("Invalid alpha: must lie in [0, 1].")
        if np.any(beta <= 0.0):
            raise ValueError("Invalid beta: must be positive.")

    @override
    def _normalize(self, points: FloatArray) -> tuple[FloatArray, BoolArray]:
        alpha = self._column("alpha")
        rho = np.sqrt(
            self._column("beta") * (points[..., 0] ** 2 + points[..., 1] ** 2)
            + points[..., 2] ** 2
        )
        denominator = alpha * rho + (1.0 - alpha) * points[..., 2]
        is_valid = denominator > 0.0
        factor = 1.0 / np.where(is_valid, denominator, 1.0)
        return points[..., :2] * factor[..., np.newaxis], is_valid

    @override
    def _denormalize(self, normalized: FloatArray) -> tuple[FloatArray, BoolArray]:
        alpha = self._column("alpha")
        beta = self._column("beta")
        radius2 = np.sum(normalized * normalized, axis=-1)
        radicand = 1.0 - (2.0 * alpha - 1.0) * beta * radius2
        helper_denominator = alpha * np.sqrt(np.maximum(radicand, 0.0)) + 1.0 - alpha
        is_valid = (radicand >= 0.0) & (helper_denominator > 0.0)
        depth = (1.0 - alpha * alpha * beta * radius2) / np.where(
            is_valid, helper_denominator, 1.0
        )
        directions = np.concatenate([normalized, depth[..., np.newaxis]], axis=-1)
        return self._unit_vectors(directions), is_valid
