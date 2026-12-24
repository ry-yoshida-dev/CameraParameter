from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import FloatArray

# Companion eigenvalues of a double root split by about sqrt(eps); closer pairs count as real.
_REAL_ROOT_TOLERANCE = math.sqrt(float(np.finfo(np.float64).eps))
_POLISHING_STEPS = 2


@dataclass(frozen=True)
class RadialPolynomial:
    """
    Polynomial ``1 + c1·s + c2·s² + ... + cn·sⁿ`` in a squared radius s.

    The coefficients are not stored: ``indices`` names the columns of a parameter
    array that hold c1 to cn, so one layout evaluates any parameter array, whether
    it has one row per camera or one per point.

    Parameters
    ----------
    indices : tuple[int, ...]
        Columns of c1, ..., cn in the last axis of the parameter arrays.
    """

    indices: tuple[int, ...]

    @property
    def is_constant(self) -> bool:
        """Return whether the polynomial has no coefficients and is identically 1."""
        return not self.indices

    def value(self, squared_radius: FloatArray, parameters: FloatArray) -> FloatArray:
        """
        Evaluate the polynomial.

        Parameters
        ----------
        squared_radius : FloatArray
            Values of s with shape (...,).
        parameters : FloatArray
            Parameters with shape (..., E), whose leading shape broadcasts with s.

        Returns
        -------
        FloatArray
            Values with the broadcast shape.
        """
        return 1.0 + self.increment(squared_radius, parameters)

    def value_and_derivative(
        self, squared_radius: FloatArray, parameters: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """
        Evaluate the polynomial and its derivative with respect to s.

        Parameters
        ----------
        squared_radius : FloatArray
            Values of s with shape (...,).
        parameters : FloatArray
            Parameters with shape (..., E), whose leading shape broadcasts with s.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Values and derivatives with the broadcast shape.
        """
        increment, derivative = self.increment_and_derivative(
            squared_radius, parameters
        )
        return 1.0 + increment, derivative

    def increment(
        self, squared_radius: FloatArray, parameters: FloatArray
    ) -> FloatArray:
        """
        Evaluate ``c1·s + ... + cn·sⁿ``, the polynomial without its constant term.

        Evaluating it apart from the 1 keeps its full relative precision, which
        matters where it is used on its own, such as for thin prism terms.

        Parameters
        ----------
        squared_radius : FloatArray
            Values of s with shape (...,).
        parameters : FloatArray
            Parameters with shape (..., E), whose leading shape broadcasts with s.

        Returns
        -------
        FloatArray
            Values with the broadcast shape.
        """
        if self.is_constant:
            return np.zeros_like(squared_radius)
        accumulated = parameters[..., self.indices[-1]]
        for index in reversed(self.indices[:-1]):
            accumulated = accumulated * squared_radius + parameters[..., index]
        return squared_radius * accumulated

    def increment_and_derivative(
        self, squared_radius: FloatArray, parameters: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """
        Evaluate ``c1·s + ... + cn·sⁿ`` and its derivative with respect to s by Horner's scheme.

        Parameters
        ----------
        squared_radius : FloatArray
            Values of s with shape (...,).
        parameters : FloatArray
            Parameters with shape (..., E), whose leading shape broadcasts with s.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Values and derivatives with the broadcast shape.
        """
        if self.is_constant:
            return np.zeros_like(squared_radius), np.zeros_like(squared_radius)
        accumulated = parameters[..., self.indices[-1]]
        derivative: FloatArray | float = 0.0
        for index in reversed(self.indices[:-1]):
            derivative = derivative * squared_radius + accumulated
            accumulated = accumulated * squared_radius + parameters[..., index]
        return (
            squared_radius * accumulated,
            accumulated + squared_radius * derivative,
        )

    def coefficients(self, parameters: FloatArray) -> FloatArray:
        """
        Return ``1, c1, ..., cn`` with shape (..., n + 1).

        Parameters
        ----------
        parameters : FloatArray
            Parameters with shape (..., E).
        """
        coefficients = np.ones(
            (*parameters.shape[:-1], len(self.indices) + 1), dtype=np.float64
        )
        coefficients[..., 1:] = parameters[..., list(self.indices)]
        return coefficients

    @staticmethod
    def multiply(left: FloatArray, right: FloatArray) -> FloatArray:
        """
        Multiply polynomials given by coefficients in increasing degree.

        Parameters
        ----------
        left, right : FloatArray
            Coefficients with shapes (..., A) and (..., B), whose leading shapes
            broadcast.

        Returns
        -------
        FloatArray
            Coefficients of the product with shape (..., A + B - 1).
        """
        leading = np.broadcast_shapes(left.shape[:-1], right.shape[:-1])
        left_width = RadialPolynomial._width(left)
        width = RadialPolynomial._width(right)
        product = np.zeros((*leading, left_width + width - 1), dtype=np.float64)
        for degree in range(left_width):
            product[..., degree : degree + width] += (
                left[..., degree : degree + 1] * right
            )
        return product

    @staticmethod
    def first_positive_root(coefficients: FloatArray) -> FloatArray:
        """
        Return the smallest positive real root of ``1 + c1·s + ... + cn·sⁿ``.

        Because the constant term is 1, the reversed polynomial
        ``tⁿ + c1·tⁿ⁻¹ + ... + cn`` in ``t = 1 / s`` is monic of fixed degree, so the
        roots of every polynomial in the batch are the eigenvalues of one stack of
        companion matrices. The smallest positive s is the reciprocal of the largest
        positive real t. Two Newton steps then polish it to full precision.

        Parameters
        ----------
        coefficients : FloatArray
            Coefficients ``1, c1, ..., cn`` with shape (..., n + 1); the first column
            is assumed to be 1.

        Returns
        -------
        FloatArray
            Roots with shape (...,), infinite where no positive real root exists.
        """
        degree = RadialPolynomial._width(coefficients) - 1
        leading = coefficients.shape[:-1]
        if degree == 0:
            return np.full(leading, np.inf)
        companion = np.zeros((*leading, degree, degree), dtype=np.float64)
        companion[..., 0, :] = -coefficients[..., 1:]
        companion[..., np.arange(1, degree), np.arange(degree - 1)] = 1.0
        reversed_roots = np.linalg.eigvals(companion)
        is_positive_real = (
            np.abs(reversed_roots.imag) <= _REAL_ROOT_TOLERANCE * np.abs(reversed_roots)
        ) & (reversed_roots.real > 0.0)
        largest = np.max(np.where(is_positive_real, reversed_roots.real, 0.0), axis=-1)
        is_found = largest > 0.0
        root = np.where(is_found, 1.0 / np.where(is_found, largest, 1.0), np.inf)
        for _ in range(_POLISHING_STEPS):
            root = RadialPolynomial._newton_step(coefficients, root)
        return root

    @staticmethod
    def _newton_step(coefficients: FloatArray, root: FloatArray) -> FloatArray:
        """Return one Newton step from finite ``root``, kept only where it lowers |p|."""
        is_finite = np.isfinite(root)
        point = np.where(is_finite, root, 0.0)
        value, derivative = RadialPolynomial._evaluate(coefficients, point)
        is_usable = is_finite & np.not_equal(derivative, 0.0)
        candidate = point - value / np.where(is_usable, derivative, 1.0)
        candidate_value, _ = RadialPolynomial._evaluate(coefficients, candidate)
        is_better = (
            is_usable & (candidate > 0.0) & (np.abs(candidate_value) < np.abs(value))
        )
        return np.where(is_better, candidate, root)

    @staticmethod
    def _evaluate(
        coefficients: FloatArray, point: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Return the value and derivative of polynomials (..., n + 1) at points (...,)."""
        value = np.zeros_like(point)
        derivative = np.zeros_like(point)
        for degree in range(RadialPolynomial._width(coefficients) - 1, -1, -1):
            derivative = derivative * point + value
            value = value * point + coefficients[..., degree]
        return value, derivative

    @staticmethod
    def _width(coefficients: FloatArray) -> int:
        """Return the length of the last axis, which NumPy types as Any."""
        return cast(int, coefficients.shape[-1])
