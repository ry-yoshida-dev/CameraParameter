from __future__ import annotations

from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel
from ..lens import NormalizedDerivatives


class DivisionCameraModel(CameraModel):
    """
    The one-parameter division model of Fitzgibbon.

    Normalized coordinates (x, y) with ``r2 = x² + y²`` correspond to the ray
    ``(x, y, 1 + k·r2)``, which can lie beyond 90 degrees from the viewing direction.
    Projection solves this in closed form; points for which no solution exists are
    invalid. For k > 0 the rays of radii beyond ``k·r2 = 1`` repeat those inside, so
    unprojection accepts only ``k·r2 ≤ 1``. This is COLMAP's SIMPLE_DIVISION and
    DIVISION.
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = ("k",)

    @classmethod
    def create(
        cls,
        *,
        fx: npt.ArrayLike,
        fy: npt.ArrayLike,
        cx: npt.ArrayLike,
        cy: npt.ArrayLike,
        k: npt.ArrayLike,
        skew: npt.ArrayLike = 0.0,
    ) -> Self:
        """
        Create the model from named parameters, which broadcast together.

        Parameters
        ----------
        fx, fy, cx, cy, skew : array_like
            Intrinsic matrix entries in pixels; ``skew`` defaults to 0.
        k : array_like
            Division coefficient.

        Raises
        ------
        ValueError
            If a focal length is not positive.
        """
        return cls.from_named_parameters(
            {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "skew": skew, "k": k}
        )

    @override
    def _normalize(
        self, points: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        _, denominator, is_valid = self._denominator(points, coefficients)
        factor = 2.0 / np.where(is_valid, denominator, 1.0)
        return points[..., :2] * factor[..., np.newaxis], is_valid

    @override
    def _differentiate(
        self, points: FloatArray, coefficients: FloatArray
    ) -> NormalizedDerivatives:
        k = coefficients[..., 0]
        x = points[..., 0]
        y = points[..., 1]
        z = points[..., 2]
        root, denominator, is_valid = self._denominator(points, coefficients)
        is_differentiable = is_valid & (root > 0.0)
        inverse = 1.0 / np.where(is_differentiable, denominator, 1.0)
        inverse_root = 1.0 / np.where(is_differentiable, root, 1.0)
        normalized_x = 2.0 * x * inverse
        normalized_y = 2.0 * y * inverse
        # n = 2·(X, Y) / d with d = Z + sqrt(Z² - 4k·r²): dn/dq = (2δ - n·∂d/∂q) / d.
        lateral = -4.0 * k * inverse_root * inverse
        axial = (1.0 + z * inverse_root) * inverse
        shape = normalized_x.shape
        point_jacobian = np.empty((*shape, 2, 3), dtype=np.float64)
        point_jacobian[..., 0, 0] = 2.0 * inverse - normalized_x * lateral * x
        point_jacobian[..., 0, 1] = -normalized_x * lateral * y
        point_jacobian[..., 0, 2] = -normalized_x * axial
        point_jacobian[..., 1, 0] = -normalized_y * lateral * x
        point_jacobian[..., 1, 1] = 2.0 * inverse - normalized_y * lateral * y
        point_jacobian[..., 1, 2] = -normalized_y * axial
        k_rate = -2.0 * (x * x + y * y) * inverse_root * inverse
        parameter_jacobian = np.empty((*shape, 2, 1), dtype=np.float64)
        parameter_jacobian[..., 0, 0] = -normalized_x * k_rate
        parameter_jacobian[..., 1, 0] = -normalized_y * k_rate
        normalized = np.empty((*shape, 2), dtype=np.float64)
        normalized[..., 0] = normalized_x
        normalized[..., 1] = normalized_y
        return NormalizedDerivatives(
            normalized=normalized,
            points=point_jacobian,
            parameters=parameter_jacobian,
            is_valid=is_differentiable,
        )

    @override
    def _denormalize(
        self, normalized: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        k = coefficients[..., 0]
        radius2 = np.sum(normalized * normalized, axis=-1)
        scaled = k * radius2
        directions = np.empty((*scaled.shape, 3), dtype=np.float64)
        directions[..., :2] = normalized
        directions[..., 2] = 1.0 + scaled
        return self._unit_vectors(directions), scaled <= 1.0

    @staticmethod
    def _denominator(
        points: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, FloatArray, BoolArray]:
        """Return sqrt(Z² - 4k·r²), d = Z + sqrt(Z² - 4k·r²), and whether d is real and positive."""
        k = coefficients[..., 0]
        z = points[..., 2]
        radius2 = points[..., 0] ** 2 + points[..., 1] ** 2
        discriminant = z * z - 4.0 * k * radius2
        root = np.sqrt(np.maximum(discriminant, 0.0))
        # Behind the camera Z + root cancels; (root² - Z²) / (root - Z) does not.
        difference = root - z
        denominator = np.where(
            z >= 0.0,
            z + root,
            -4.0 * k * radius2 / np.where(difference > 0.0, difference, 1.0),
        )
        return root, denominator, (discriminant >= 0.0) & (denominator > 0.0)
