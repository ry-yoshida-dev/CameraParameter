from __future__ import annotations

from dataclasses import dataclass
from typing import Self, override

import numpy as np
from array_type import BoolArray, FloatArray

from ..distortion import Distortion
from ..distortion_derivatives import DistortionDerivatives
from ..radial_polynomial import RadialPolynomial
from ..tangential_input import TangentialInput

type TangentialTerms = tuple[
    FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray
]
"""Offsets in x and y followed by their 2x2 Jacobian in row-major order."""

type _Partials = tuple[
    FloatArray, FloatArray | float, FloatArray, FloatArray, TangentialTerms | None
]
"""g, 1 / D, the coordinates the tangential terms take, and those terms if any."""


@dataclass(frozen=True)
class RadialTangentialDistortion(Distortion):
    """
    Rational radial distortion with tangential and thin prism terms.

    For coordinates (x, y) with ``s = x² + y²``, the radial part scales them by
    ``g(s) = N(s) / D(s)``, two polynomials with constant term 1. The tangential and
    thin prism terms, in OpenCV's convention, then add

    - ``2·p1·u·v + p2·(w + 2u²) + Px(w)`` to x
    - ``p1·(w + 2v²) + 2·p2·u·v + Py(w)`` to y

    where ``Px`` and ``Py`` are polynomials without constant term and (u, v) with
    ``w = u² + v²`` are the coordinates selected by ``tangential_input``. Each group of
    terms is optional, so this one class covers the polynomial models of OpenCV and
    COLMAP, including Kannala-Brandt fisheyes in angle coordinates.

    Parameters
    ----------
    numerator : RadialPolynomial
        Columns of the coefficients of N.
    denominator : RadialPolynomial
        Columns of the coefficients of D.
    tangential : tuple[int, int] | None
        Columns of p1 and p2, or None without tangential terms.
    prism_x : RadialPolynomial
        Columns of the coefficients of w, w², ... in ``Px``.
    prism_y : RadialPolynomial
        Columns of the coefficients of w, w², ... in ``Py``.
    tangential_input : TangentialInput
        Coordinates that the tangential and thin prism terms take.
    """

    numerator: RadialPolynomial
    denominator: RadialPolynomial
    tangential: tuple[int, int] | None
    prism_x: RadialPolynomial
    prism_y: RadialPolynomial
    tangential_input: TangentialInput

    @classmethod
    def from_names(
        cls,
        names: tuple[str, ...],
        *,
        numerator: tuple[str, ...] = (),
        denominator: tuple[str, ...] = (),
        tangential: tuple[str, str] | None = None,
        prism_x: tuple[str, ...] = (),
        prism_y: tuple[str, ...] = (),
        tangential_input: TangentialInput = TangentialInput.UNDISTORTED,
    ) -> Self:
        """
        Create the distortion from the coefficient names of a camera model.

        Parameters
        ----------
        names : tuple[str, ...]
            Names of the coefficient columns in order.
        numerator, denominator, prism_x, prism_y : tuple[str, ...], default ()
            Names of the coefficients of each polynomial in increasing degree.
        tangential : tuple[str, str] | None, default None
            Names of p1 and p2 in OpenCV's convention.
        tangential_input : TangentialInput, default TangentialInput.UNDISTORTED
            Coordinates that the tangential and thin prism terms take.

        Raises
        ------
        ValueError
            If a name is not in ``names``.
        """
        return cls(
            numerator=RadialPolynomial(tuple(names.index(name) for name in numerator)),
            denominator=RadialPolynomial(
                tuple(names.index(name) for name in denominator)
            ),
            tangential=None
            if tangential is None
            else (names.index(tangential[0]), names.index(tangential[1])),
            prism_x=RadialPolynomial(tuple(names.index(name) for name in prism_x)),
            prism_y=RadialPolynomial(tuple(names.index(name) for name in prism_y)),
            tangential_input=tangential_input,
        )

    @property
    def is_radial(self) -> bool:
        """Return whether the layout has neither tangential nor thin prism terms."""
        return (
            self.tangential is None
            and self.prism_x.is_constant
            and self.prism_y.is_constant
        )

    @override
    def distort(self, coordinates: FloatArray, coefficients: FloatArray) -> FloatArray:
        x = coordinates[..., 0]
        y = coordinates[..., 1]
        squared_radius = x * x + y * y
        factor = self.numerator.value(squared_radius, coefficients)
        if not self.denominator.is_constant:
            factor = factor / self.denominator.value(squared_radius, coefficients)
        radial_x = factor * x
        radial_y = factor * y
        distorted = np.empty((*radial_x.shape, 2), dtype=np.float64)
        if self.is_radial:
            distorted[..., 0] = radial_x
            distorted[..., 1] = radial_y
            return distorted
        input_x, input_y = self._tangential_coordinates(x, y, radial_x, radial_y)
        offset_x, offset_y = self._offsets(input_x, input_y, coefficients)
        distorted[..., 0] = radial_x + offset_x
        distorted[..., 1] = radial_y + offset_y
        return distorted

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
        values, jacobian, partials = self._values_and_jacobian(
            coordinates, coefficients
        )
        factor, inverse_denominator, input_x, input_y, tangential_terms = partials
        x = coordinates[..., 0]
        y = coordinates[..., 1]
        squared_radius = x * x + y * y
        derivatives = np.zeros(
            (*values.shape, coefficients.shape[-1]), dtype=np.float64
        )
        # A radial coefficient moves the point along d(radial)/d(coefficient) = (x, y)·∂g,
        # mapped through the tangential terms when they compose with the radial part.
        direction_x: FloatArray = x
        direction_y: FloatArray = y
        if (
            tangential_terms is not None
            and self.tangential_input is TangentialInput.RADIALLY_DISTORTED
        ):
            _, _, t00, t01, t10, t11 = tangential_terms
            direction_x = (1.0 + t00) * x + t01 * y
            direction_y = t10 * x + (1.0 + t11) * y
        power = squared_radius * inverse_denominator
        for index in self.numerator.indices:
            derivatives[..., 0, index] = direction_x * power
            derivatives[..., 1, index] = direction_y * power
            power = power * squared_radius
        power = -factor * squared_radius * inverse_denominator
        for index in self.denominator.indices:
            derivatives[..., 0, index] = direction_x * power
            derivatives[..., 1, index] = direction_y * power
            power = power * squared_radius
        if tangential_terms is not None:
            input_squared = input_x * input_x + input_y * input_y
            if self.tangential is not None:
                cross = 2.0 * input_x * input_y
                derivatives[..., 0, self.tangential[0]] = cross
                derivatives[..., 1, self.tangential[0]] = (
                    input_squared + 2.0 * input_y * input_y
                )
                derivatives[..., 0, self.tangential[1]] = (
                    input_squared + 2.0 * input_x * input_x
                )
                derivatives[..., 1, self.tangential[1]] = cross
            power = input_squared
            for index in self.prism_x.indices:
                derivatives[..., 0, index] = power
                power = power * input_squared
            power = input_squared
            for index in self.prism_y.indices:
                derivatives[..., 1, index] = power
                power = power * input_squared
        return DistortionDerivatives(
            values=values, coordinates=jacobian, coefficients=derivatives
        )

    @override
    def radial_map(
        self, radius: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        squared_radius = radius * radius
        factor, factor_derivative, _ = self._factor_and_derivative(
            squared_radius, coefficients
        )
        return radius * factor, factor + 2.0 * squared_radius * factor_derivative

    @override
    def radius_limit(self, coefficients: FloatArray) -> FloatArray:
        # d(r·N/D)/dr = (D·(N + 2sN') - 2sN·D') / D², whose numerator has constant term 1.
        numerator = self.numerator.coefficients(coefficients)
        denominator = self.denominator.coefficients(coefficients)
        numerator_degrees = np.arange(len(self.numerator.indices) + 1, dtype=np.float64)
        denominator_degrees = np.arange(
            len(self.denominator.indices) + 1, dtype=np.float64
        )
        slope = RadialPolynomial.multiply(
            denominator, numerator * (2.0 * numerator_degrees + 1.0)
        ) - RadialPolynomial.multiply(
            numerator, denominator * (2.0 * denominator_degrees)
        )
        squared_limit = RadialPolynomial.first_positive_root(slope)
        if not self.denominator.is_constant:
            squared_limit = np.minimum(
                squared_limit, RadialPolynomial.first_positive_root(denominator)
            )
        return np.sqrt(squared_limit)

    @override
    def has_non_radial_terms(self, coefficients: FloatArray) -> BoolArray:
        columns = [
            *(() if self.tangential is None else self.tangential),
            *self.prism_x.indices,
            *self.prism_y.indices,
        ]
        if not columns:
            return np.zeros(coefficients.shape[:-1], dtype=np.bool_)
        return np.any(np.not_equal(coefficients[..., columns], 0.0), axis=-1)

    def _factor_and_derivative(
        self, squared_radius: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray | float]:
        """Return g = N / D, dg/ds, and 1 / D."""
        numerator, numerator_derivative = self.numerator.value_and_derivative(
            squared_radius, coefficients
        )
        if self.denominator.is_constant:
            return numerator, numerator_derivative, 1.0
        denominator, denominator_derivative = self.denominator.value_and_derivative(
            squared_radius, coefficients
        )
        inverse_denominator = 1.0 / denominator
        factor = numerator * inverse_denominator
        return (
            factor,
            (numerator_derivative - factor * denominator_derivative)
            * inverse_denominator,
            inverse_denominator,
        )

    def _values_and_jacobian(
        self, coordinates: FloatArray, coefficients: FloatArray
    ) -> tuple[
        FloatArray,
        FloatArray,
        _Partials,
    ]:
        """Return values, d(values)/d(coordinates), and intermediates for the coefficients."""
        x = coordinates[..., 0]
        y = coordinates[..., 1]
        squared_radius = x * x + y * y
        factor, factor_derivative, inverse_denominator = self._factor_and_derivative(
            squared_radius, coefficients
        )
        radial_x = factor * x
        radial_y = factor * y
        twice_derivative = 2.0 * factor_derivative
        radial_00 = factor + twice_derivative * x * x
        radial_01 = twice_derivative * x * y
        radial_11 = factor + twice_derivative * y * y
        values = np.empty((*radial_x.shape, 2), dtype=np.float64)
        jacobian = np.empty((*radial_x.shape, 2, 2), dtype=np.float64)
        if self.is_radial:
            values[..., 0] = radial_x
            values[..., 1] = radial_y
            jacobian[..., 0, 0] = radial_00
            jacobian[..., 0, 1] = radial_01
            jacobian[..., 1, 0] = radial_01
            jacobian[..., 1, 1] = radial_11
            return (
                values,
                jacobian,
                (factor, inverse_denominator, x, y, None),
            )
        input_x, input_y = self._tangential_coordinates(x, y, radial_x, radial_y)
        terms = self._offsets_and_jacobian(input_x, input_y, coefficients)
        offset_x, offset_y, t00, t01, t10, t11 = terms
        values[..., 0] = radial_x + offset_x
        values[..., 1] = radial_y + offset_y
        match self.tangential_input:
            case TangentialInput.UNDISTORTED:
                jacobian[..., 0, 0] = radial_00 + t00
                jacobian[..., 0, 1] = radial_01 + t01
                jacobian[..., 1, 0] = radial_01 + t10
                jacobian[..., 1, 1] = radial_11 + t11
            case TangentialInput.RADIALLY_DISTORTED:
                jacobian[..., 0, 0] = (1.0 + t00) * radial_00 + t01 * radial_01
                jacobian[..., 0, 1] = (1.0 + t00) * radial_01 + t01 * radial_11
                jacobian[..., 1, 0] = t10 * radial_00 + (1.0 + t11) * radial_01
                jacobian[..., 1, 1] = t10 * radial_01 + (1.0 + t11) * radial_11
        return (
            values,
            jacobian,
            (factor, inverse_denominator, input_x, input_y, terms),
        )

    def _tangential_coordinates(
        self,
        x: FloatArray,
        y: FloatArray,
        radial_x: FloatArray,
        radial_y: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Return the coordinates the tangential and thin prism terms take."""
        match self.tangential_input:
            case TangentialInput.UNDISTORTED:
                return x, y
            case TangentialInput.RADIALLY_DISTORTED:
                return radial_x, radial_y

    def _offsets(
        self, x: FloatArray, y: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Return the tangential and thin prism offsets at (x, y)."""
        squared_radius = x * x + y * y
        offset_x = self.prism_x.increment(squared_radius, coefficients)
        offset_y = self.prism_y.increment(squared_radius, coefficients)
        if self.tangential is not None:
            p1 = coefficients[..., self.tangential[0]]
            p2 = coefficients[..., self.tangential[1]]
            cross = 2.0 * x * y
            offset_x = offset_x + p1 * cross + p2 * (squared_radius + 2.0 * x * x)
            offset_y = offset_y + p1 * (squared_radius + 2.0 * y * y) + p2 * cross
        return offset_x, offset_y

    def _offsets_and_jacobian(
        self, x: FloatArray, y: FloatArray, coefficients: FloatArray
    ) -> TangentialTerms:
        """Return the tangential and thin prism offsets at (x, y) with their Jacobian."""
        squared_radius = x * x + y * y
        offset_x, prism_x_derivative = self.prism_x.increment_and_derivative(
            squared_radius, coefficients
        )
        offset_y, prism_y_derivative = self.prism_y.increment_and_derivative(
            squared_radius, coefficients
        )
        twice_x = 2.0 * x
        twice_y = 2.0 * y
        t00 = twice_x * prism_x_derivative
        t01 = twice_y * prism_x_derivative
        t10 = twice_x * prism_y_derivative
        t11 = twice_y * prism_y_derivative
        if self.tangential is not None:
            p1 = coefficients[..., self.tangential[0]]
            p2 = coefficients[..., self.tangential[1]]
            cross = x * twice_y
            offset_x = offset_x + p1 * cross + p2 * (squared_radius + x * twice_x)
            offset_y = offset_y + p1 * (squared_radius + y * twice_y) + p2 * cross
            shear = p1 * twice_x + p2 * twice_y
            t00 = t00 + p1 * twice_y + 3.0 * p2 * twice_x
            t01 = t01 + shear
            t10 = t10 + shear
            t11 = t11 + 3.0 * p1 * twice_y + p2 * twice_x
        return offset_x, offset_y, t00, t01, t10, t11
