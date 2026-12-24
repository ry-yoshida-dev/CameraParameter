from __future__ import annotations

from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel
from ..lens import NormalizedDerivatives


class UnifiedCameraModel(CameraModel):
    """
    The enhanced unified camera model (EUCM) of Khomchenko et al.

    A point (X, Y, Z) maps to normalized coordinates ``(X, Y) / d`` with
    ``d = α·ρ + (1 - α)·Z`` and ``ρ = sqrt(β·(X² + Y²) + Z²)``. ``alpha`` must lie in
    [0, 1] and ``beta`` must be positive; α = 0 is the pinhole model. This is
    COLMAP's EUCM.

    Points need ``d > 0``. For α > 1/2 the normalized radius also stops increasing,
    and folds back, at ``Z / d = (α - 1) / (2α - 1)``, so only points with a larger
    ratio are valid, and unprojection accepts radii up to the fold,
    ``β·(2α - 1)·r² ≤ 1``.
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = ("alpha", "beta")
    EXTRA_PARAMETER_REQUIREMENT: ClassVar[str] = (
        "alpha must lie in [0, 1] and beta must be positive"
    )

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
    @classmethod
    def _extra_parameter_validity(cls, extra_parameters: FloatArray) -> BoolArray:
        alpha = extra_parameters[..., 0]
        beta = extra_parameters[..., 1]
        return (
            np.greater_equal(alpha, 0.0)
            & np.less_equal(alpha, 1.0)
            & np.greater(beta, 0.0)
        )

    @override
    def _normalize(
        self, points: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        _, denominator, is_valid = self._denominator(points, coefficients)
        factor = 1.0 / np.where(is_valid, denominator, 1.0)
        return points[..., :2] * factor[..., np.newaxis], is_valid

    @override
    def _differentiate(
        self, points: FloatArray, coefficients: FloatArray
    ) -> NormalizedDerivatives:
        alpha = coefficients[..., 0]
        beta = coefficients[..., 1]
        x = points[..., 0]
        y = points[..., 1]
        z = points[..., 2]
        rho, denominator, is_valid = self._denominator(points, coefficients)
        inverse = 1.0 / np.where(is_valid, denominator, 1.0)
        inverse_rho = 1.0 / np.where(rho > 0.0, rho, 1.0)
        normalized_x = x * inverse
        normalized_y = y * inverse
        # n = (X, Y) / d, so dn/dq = (δ - n·∂d/∂q) / d for each argument q.
        lateral = alpha * beta * inverse_rho * inverse
        axial = (alpha * z * inverse_rho + 1.0 - alpha) * inverse
        shape = normalized_x.shape
        point_jacobian = np.empty((*shape, 2, 3), dtype=np.float64)
        point_jacobian[..., 0, 0] = inverse - normalized_x * lateral * x
        point_jacobian[..., 0, 1] = -normalized_x * lateral * y
        point_jacobian[..., 0, 2] = -normalized_x * axial
        point_jacobian[..., 1, 0] = -normalized_y * lateral * x
        point_jacobian[..., 1, 1] = inverse - normalized_y * lateral * y
        point_jacobian[..., 1, 2] = -normalized_y * axial
        # ρ - Z cancels in front of the camera; β·r² / (ρ + Z) does not.
        squared_lateral = x * x + y * y
        rho_excess = np.where(
            z > 0.0,
            beta * squared_lateral / np.where(z > 0.0, rho + z, 1.0),
            rho - z,
        )
        alpha_rate = rho_excess * inverse
        beta_rate = 0.5 * alpha * squared_lateral * inverse_rho * inverse
        parameter_jacobian = np.empty((*shape, 2, 2), dtype=np.float64)
        parameter_jacobian[..., 0, 0] = -normalized_x * alpha_rate
        parameter_jacobian[..., 1, 0] = -normalized_y * alpha_rate
        parameter_jacobian[..., 0, 1] = -normalized_x * beta_rate
        parameter_jacobian[..., 1, 1] = -normalized_y * beta_rate
        normalized = np.empty((*shape, 2), dtype=np.float64)
        normalized[..., 0] = normalized_x
        normalized[..., 1] = normalized_y
        return NormalizedDerivatives(
            normalized=normalized,
            points=point_jacobian,
            parameters=parameter_jacobian,
            is_valid=is_valid,
        )

    @override
    def _denormalize(
        self, normalized: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        alpha = coefficients[..., 0]
        beta = coefficients[..., 1]
        radius2 = np.sum(normalized * normalized, axis=-1)
        radicand = 1.0 - (2.0 * alpha - 1.0) * beta * radius2
        helper_denominator = alpha * np.sqrt(np.maximum(radicand, 0.0)) + 1.0 - alpha
        is_valid = (radicand >= 0.0) & (helper_denominator > 0.0)
        depth = (1.0 - alpha * alpha * beta * radius2) / np.where(
            is_valid, helper_denominator, 1.0
        )
        directions = np.empty((*depth.shape, 3), dtype=np.float64)
        directions[..., :2] = normalized
        directions[..., 2] = depth
        return self._unit_vectors(directions), is_valid

    @staticmethod
    def _denominator(
        points: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, FloatArray, BoolArray]:
        """Return ρ, d = α·ρ + (1 - α)·Z, and whether the point lies before the fold."""
        alpha = coefficients[..., 0]
        z = points[..., 2]
        rho = np.sqrt(
            coefficients[..., 1] * (points[..., 0] ** 2 + points[..., 1] ** 2) + z * z
        )
        denominator = alpha * rho + (1.0 - alpha) * z
        # Beyond Z / d = (α - 1) / (2α - 1) the radius decreases again for α > 1/2.
        is_before_fold = (alpha <= 0.5) | (
            (2.0 * alpha - 1.0) * z > (alpha - 1.0) * denominator
        )
        return rho, denominator, (denominator > 0.0) & is_before_fold
