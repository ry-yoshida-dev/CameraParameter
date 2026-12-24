from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, FloatArray

from ..distortion import Distortion
from ..distortion_derivatives import DistortionDerivatives

# (x - sin x) / x² = Σ (-1)^(k+1) x^(2k-1) / (2k+1)!; 12 terms are exact below |x| = 2.
_SINE_DEFECT_LIMIT = 2.0
_SINE_DEFECT_SERIES = tuple(
    (-1.0) ** (k + 1) / float(np.prod(np.arange(1.0, 2.0 * k + 2.0)))
    for k in range(1, 13)
)
# ((1 + a²)·atan(a) - a) / a² = Σ (-1)^(k+1) 2a^(2k-1) / ((2k-1)(2k+1)); 27 terms below 0.5.
_ARCTANGENT_DEFECT_LIMIT = 0.5
_ARCTANGENT_DEFECT_SERIES = tuple(
    (-1.0) ** (k + 1) * 2.0 / ((2.0 * k - 1.0) * (2.0 * k + 1.0)) for k in range(1, 28)
)


@dataclass(frozen=True)
class FieldOfViewDistortion(Distortion):
    """
    Field-of-view distortion of Devernay and Faugeras.

    Coordinates m at radius r move to ``m·F`` with ``F = atan(2·r·tan(ω/2)) / (r·ω)``.
    Writing ``F = T·P(a)`` with ``T = 2·tan(ω/2) / ω``, ``a = 2·r·tan(ω/2)``, and
    ``P(a) = atan(a) / a`` keeps every value, derivative, and inverse in closed forms
    that are exact at r = 0 and ω = 0, without cancellation.

    Parameters
    ----------
    omega : int
        Column of ω in the coefficient arrays.
    """

    omega: int

    @override
    def distort(self, coordinates: FloatArray, coefficients: FloatArray) -> FloatArray:
        omega = coefficients[..., self.omega]
        radius = np.hypot(coordinates[..., 0], coordinates[..., 1])
        tangent = np.tan(0.5 * omega)
        factor = self._half_angle_ratio(omega) * self._arctangent_ratio(
            2.0 * radius * tangent
        )
        return coordinates * factor[..., np.newaxis]

    @override
    def jacobian(
        self, coordinates: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        values, jacobian, _ = self._values_and_jacobian(coordinates, coefficients)
        return values, jacobian

    @override
    def differentiate(
        self, coordinates: FloatArray, coefficients: FloatArray
    ) -> DistortionDerivatives:
        values, jacobian, (radius, half_ratio, scaled, ratio) = (
            self._values_and_jacobian(coordinates, coefficients)
        )
        omega = coefficients[..., self.omega]
        # dF/dω = (Q1(ω) - T²·r·Q2(a)) / (1 + a²), with the defects Q1 and Q2 of sine
        # and arctangent, so that no difference of nearly equal terms is formed.
        cosine = np.cos(0.5 * omega)
        factor_derivative = (
            self._sine_defect(omega) / (cosine * cosine)
            - half_ratio * half_ratio * radius * self._arctangent_defect(scaled, ratio)
        ) / (1.0 + scaled * scaled)
        derivatives = np.zeros(
            (*values.shape, coefficients.shape[-1]), dtype=np.float64
        )
        derivatives[..., self.omega] = coordinates * factor_derivative[..., np.newaxis]
        return DistortionDerivatives(
            values=values, coordinates=jacobian, coefficients=derivatives
        )

    @override
    def radial_map(
        self, radius: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        omega = coefficients[..., self.omega]
        half_ratio = self._half_angle_ratio(omega)
        scaled = 2.0 * radius * np.tan(0.5 * omega)
        return (
            radius * half_ratio * self._arctangent_ratio(scaled),
            half_ratio / (1.0 + scaled * scaled),
        )

    @override
    def radius_limit(self, coefficients: FloatArray) -> FloatArray:
        return np.full(coefficients.shape[:-1], np.inf)

    @override
    def has_non_radial_terms(self, coefficients: FloatArray) -> BoolArray:
        return np.zeros(coefficients.shape[:-1], dtype=np.bool_)

    @override
    def undistort(
        self,
        distorted: FloatArray,
        coefficients: FloatArray,
        radius_limit: FloatArray,
    ) -> tuple[FloatArray, BoolArray]:
        """
        Invert the distortion in closed form: ``m = m_d·tan(r_d·ω) / (2·r_d·tan(ω/2))``.

        Parameters
        ----------
        distorted : FloatArray
            Distorted coordinates with shape (..., M, 2).
        coefficients : FloatArray
            Coefficients with shape (..., E), broadcasting with (..., M).
        radius_limit : FloatArray
            Unused: the distortion increases everywhere.

        Returns
        -------
        tuple[FloatArray, BoolArray]
            Undistorted coordinates with shape (..., M, 2), and whether each distorted
            radius lies below ``π / (2ω)``, the image of infinitely distant radii.
        """
        del radius_limit
        omega = coefficients[..., self.omega]
        angle = np.hypot(distorted[..., 0], distorted[..., 1]) * omega
        is_valid = angle < 0.5 * np.pi
        factor = self._tangent_ratio(np.where(is_valid, angle, 0.0)) / (
            self._half_angle_ratio(omega)
        )
        return distorted * factor[..., np.newaxis], is_valid

    def _values_and_jacobian(
        self, coordinates: FloatArray, coefficients: FloatArray
    ) -> tuple[
        FloatArray, FloatArray, tuple[FloatArray, FloatArray, FloatArray, FloatArray]
    ]:
        """Return values, d(values)/d(coordinates), and r, T, a, and P(a)."""
        omega = coefficients[..., self.omega]
        x = coordinates[..., 0]
        y = coordinates[..., 1]
        squared_radius = x * x + y * y
        radius = np.sqrt(squared_radius)
        tangent = np.tan(0.5 * omega)
        half_ratio = self._half_angle_ratio(omega)
        scaled = 2.0 * radius * tangent
        squared_scaled = scaled * scaled
        ratio = self._arctangent_ratio(scaled)
        factor = half_ratio * ratio
        # (dF/dr) / r = 4·tan²(ω/2)·T·K(a) with K(a) = (1 / (1 + a²) - P(a)) / a²,
        # which tends to -2/3; it only enters multiplied by x·x, x·y, or y·y.
        is_off_center = squared_scaled > 0.0
        curvature_ratio = np.where(
            is_off_center,
            (1.0 / (1.0 + squared_scaled) - ratio)
            / np.where(is_off_center, squared_scaled, 1.0),
            -2.0 / 3.0,
        )
        curvature = 4.0 * tangent * tangent * half_ratio * curvature_ratio
        values = np.empty((*factor.shape, 2), dtype=np.float64)
        values[..., 0] = factor * x
        values[..., 1] = factor * y
        jacobian = np.empty((*factor.shape, 2, 2), dtype=np.float64)
        cross = curvature * x * y
        jacobian[..., 0, 0] = factor + curvature * x * x
        jacobian[..., 0, 1] = cross
        jacobian[..., 1, 0] = cross
        jacobian[..., 1, 1] = factor + curvature * y * y
        return values, jacobian, (radius, half_ratio, scaled, ratio)

    @staticmethod
    def _half_angle_ratio(omega: FloatArray) -> FloatArray:
        """Return T = 2·tan(ω/2) / ω, which is 1 at ω = 0."""
        is_nonzero = np.not_equal(omega, 0.0)
        safe = np.where(is_nonzero, omega, 1.0)
        return np.where(is_nonzero, 2.0 * np.tan(0.5 * safe) / safe, 1.0)

    @staticmethod
    def _arctangent_ratio(value: FloatArray) -> FloatArray:
        """Return P(a) = atan(a) / a, which is 1 at a = 0."""
        is_nonzero = np.not_equal(value, 0.0)
        safe = np.where(is_nonzero, value, 1.0)
        return np.where(is_nonzero, np.arctan(safe) / safe, 1.0)

    @staticmethod
    def _tangent_ratio(value: FloatArray) -> FloatArray:
        """Return tan(b) / b, which is 1 at b = 0."""
        is_nonzero = np.not_equal(value, 0.0)
        safe = np.where(is_nonzero, value, 1.0)
        return np.where(is_nonzero, np.tan(safe) / safe, 1.0)

    @staticmethod
    def _sine_defect(value: FloatArray) -> FloatArray:
        """Return (x - sin x) / x², by its series where the closed form cancels."""
        is_small = np.abs(value) < _SINE_DEFECT_LIMIT
        safe = np.where(is_small, 1.0, value)
        return np.where(
            is_small,
            FieldOfViewDistortion._odd_series(value, _SINE_DEFECT_SERIES),
            (safe - np.sin(safe)) / (safe * safe),
        )

    @staticmethod
    def _arctangent_defect(value: FloatArray, ratio: FloatArray) -> FloatArray:
        """
        Return Q2(a) = ((1 + a²)·atan(a) - a) / a² given P(a) = atan(a) / a.

        The closed form ``((1 + a²)·P(a) - 1) / a`` cancels for small a, where the
        series is evaluated instead, on those points only.
        """
        is_small = np.abs(value) < _ARCTANGENT_DEFECT_LIMIT
        safe = np.where(is_small, 1.0, value)
        defect = ((1.0 + safe * safe) * ratio - 1.0) / safe
        if np.any(is_small):
            defect[is_small] = FieldOfViewDistortion._odd_series(
                value[is_small], _ARCTANGENT_DEFECT_SERIES
            )
        return defect

    @staticmethod
    def _odd_series(value: FloatArray, coefficients: tuple[float, ...]) -> FloatArray:
        """Return ``Σ c_k·x^(2k-1)`` for k = 1, 2, ... by Horner's scheme in x²."""
        squared = value * value
        accumulated = np.full_like(value, coefficients[-1])
        for coefficient in reversed(coefficients[:-1]):
            accumulated = accumulated * squared + coefficient
        return value * accumulated
