from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from .derivative_method import DerivativeMethod
from .lens import NormalizedDerivatives
from .projected_points import ProjectedPoints
from .projection_jacobians import ProjectionJacobians
from .rays import Rays

_LINEAR_COUNT = 5


@dataclass(frozen=True, eq=False)
class CameraModel(ABC):
    """
    Projection from camera coordinates to pixels, with its parameters in one array.

    Every model first maps a point of the camera frame to normalized coordinates,
    which is where the models differ (perspective division, lens distortion, angles
    of a fisheye or panorama), and then applies the intrinsic matrix
    ``K = [[fx, skew, cx], [0, fy, cy], [0, 0, 1]]`` to reach pixels. The camera
    frame follows the OpenCV convention for these maps: +Z is the viewing direction,
    +X points to the right of the image and +Y to its bottom.

    ``parameters`` stores ``fx, fy, cx, cy, skew`` followed by the model's own
    parameters, named by ``parameter_names``. Any leading shape is allowed, so one
    instance can describe one camera with shape (P,) or N cameras with shape (N, P);
    every operation broadcasts over the leading shape. Pixel coordinates follow the
    ``PixelOrigin`` chosen by the owner of the model, such as an ``Intrinsic``.

    Subclass this class to add a camera model: set ``EXTRA_PARAMETER_NAMES`` and
    implement the maps to and from normalized coordinates together with the exact
    derivatives of the forward map. The maps take the model's own parameters as an
    explicit array, so derivatives can be verified by differencing them with
    perturbed parameters without building new models.

    Parameters
    ----------
    parameters : FloatArray
        Parameters with shape (..., P) in the order of ``parameter_names()``.

    Raises
    ------
    ValueError
        If the last axis does not match the parameter names, a parameter is not
        finite, a focal length is not positive, or a model parameter is invalid.
    """

    LINEAR_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = ("fx", "fy", "cx", "cy", "skew")
    """Names of the parameters of the intrinsic matrix, stored first."""

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]]
    """Names of the model's own parameters, stored after the linear ones."""

    _PARAMETER_INDICES: ClassVar[dict[str, int]] = {}
    """Column of each parameter name, computed once per subclass."""

    EXTRA_PARAMETER_REQUIREMENT: ClassVar[str] = ""
    """Condition on the model's own parameters, stated in validation errors."""

    parameters: FloatArray
    """Parameters with shape (..., P) in the order of ``parameter_names``."""

    def __init_subclass__(cls) -> None:
        """Index the parameter names of a subclass that defines its own."""
        super().__init_subclass__()
        if "EXTRA_PARAMETER_NAMES" in cls.__dict__:
            cls._PARAMETER_INDICES = {
                name: index for index, name in enumerate(cls.parameter_names())
            }

    def __post_init__(self) -> None:
        """Validate the parameters and store a read-only float64 copy of them."""
        parameters = np.array(self.parameters, dtype=np.float64, copy=True)
        if not np.all(self.parameter_validity(parameters)):
            requirements = "every parameter must be finite and fx and fy positive"
            if self.EXTRA_PARAMETER_REQUIREMENT:
                requirements += f"; {self.EXTRA_PARAMETER_REQUIREMENT}"
            raise ValueError(
                f"Invalid parameters for {type(self).__name__}: {requirements}."
            )
        parameters.setflags(write=False)
        object.__setattr__(self, "parameters", parameters)

    @classmethod
    def parameter_validity(cls, parameters: npt.ArrayLike) -> BoolArray:
        """
        Return whether each camera's parameters are valid for this model.

        This checks what the constructor checks without raising, so a caller such
        as an optimizer can test a step before building a model from it.

        Parameters
        ----------
        parameters : array_like
            Parameters with shape (..., P) in the order of ``parameter_names()``.

        Returns
        -------
        BoolArray
            Validity with the leading shape (...).

        Raises
        ------
        ValueError
            If the last axis does not match the parameter names.
        """
        array = np.asarray(parameters, dtype=np.float64)
        expected = len(cls.parameter_names())
        if array.ndim == 0 or array.shape[-1] != expected:
            raise ValueError(
                f"Invalid parameters for {cls.__name__}: must have shape (..., {expected}) "
                + f"for {', '.join(cls.parameter_names())}, got shape {array.shape}."
            )
        with np.errstate(invalid="ignore"):
            return (
                np.all(np.isfinite(array), axis=-1)
                & np.greater(array[..., 0], 0.0)
                & np.greater(array[..., 1], 0.0)
                & cls._extra_parameter_validity(array[..., _LINEAR_COUNT:])
            )

    @classmethod
    def parameter_names(cls) -> tuple[str, ...]:
        """Return the names of all parameters in storage order."""
        return cls.LINEAR_PARAMETER_NAMES + cls.EXTRA_PARAMETER_NAMES

    @classmethod
    def from_named_parameters(cls, values: Mapping[str, npt.ArrayLike]) -> Self:
        """
        Create a model from parameters given by name, broadcasting them together.

        Raises
        ------
        ValueError
            If a name is missing or unknown, or the values do not broadcast.
        """
        names = cls.parameter_names()
        if set(values) != set(names):
            raise ValueError(
                f"Invalid parameter names for {cls.__name__}: expected {sorted(names)}, got {sorted(values)}."
            )
        arrays = np.broadcast_arrays(
            *[np.asarray(values[name], dtype=np.float64) for name in names]
        )
        return cls(parameters=np.stack(arrays, axis=-1))

    @classmethod
    def _extra_parameter_validity(cls, extra_parameters: FloatArray) -> BoolArray:
        """Return whether the model's own parameters (..., E) are valid, with shape (...)."""
        return np.ones(extra_parameters.shape[:-1], dtype=np.bool_)

    @abstractmethod
    def _normalize(
        self, points: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        """
        Map camera points to normalized coordinates.

        ``coefficients`` holds the model's own parameters with shape (..., 1, E) for
        the model's leading shape, or perturbed copies of them; implementations read
        every parameter from it and not from ``parameters``. Returns normalized
        coordinates (..., M, 2) and validity (..., M).
        """

    @abstractmethod
    def _differentiate(
        self, points: FloatArray, coefficients: FloatArray
    ) -> NormalizedDerivatives:
        """
        Map camera points to normalized coordinates with exact derivatives.

        Takes the same arguments as ``_normalize`` and returns its values together
        with d(normalized) / d(point) (..., M, 2, 3) and d(normalized) /
        d(coefficients) (..., M, 2, E).
        """

    @abstractmethod
    def _denormalize(
        self, normalized: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        """Map normalized coordinates (..., M, 2) to unit ray directions (..., M, 3)."""

    @property
    def leading_shape(self) -> tuple[int, ...]:
        """Return the shape of the parameters without the last axis: () or (N,)."""
        return self.parameters.shape[:-1]

    @property
    def fx(self) -> FloatArray:
        """Return the focal length along x in pixels, with the leading shape."""
        return self.parameters[..., 0]

    @property
    def fy(self) -> FloatArray:
        """Return the focal length along y in pixels, with the leading shape."""
        return self.parameters[..., 1]

    @property
    def cx(self) -> FloatArray:
        """Return the x coordinate of the principal point, with the leading shape."""
        return self.parameters[..., 2]

    @property
    def cy(self) -> FloatArray:
        """Return the y coordinate of the principal point, with the leading shape."""
        return self.parameters[..., 3]

    @property
    def skew(self) -> FloatArray:
        """Return the skew, the coefficient of normalized y in pixel x, with the leading shape."""
        return self.parameters[..., 4]

    @property
    def extra_parameters(self) -> FloatArray:
        """Return the model's own parameters with shape (..., E)."""
        return self.parameters[..., _LINEAR_COUNT:]

    @property
    def matrix(self) -> FloatArray:
        """Return the intrinsic matrix K with shape (..., 3, 3)."""
        matrix = np.zeros((*self.leading_shape, 3, 3), dtype=np.float64)
        matrix[..., 0, 0] = self.fx
        matrix[..., 0, 1] = self.skew
        matrix[..., 0, 2] = self.cx
        matrix[..., 1, 1] = self.fy
        matrix[..., 1, 2] = self.cy
        matrix[..., 2, 2] = 1.0
        return matrix

    def parameter(self, name: str) -> FloatArray:
        """
        Return one parameter by name, with the leading shape.

        Parameters
        ----------
        name : str
            One of ``parameter_names()``.

        Raises
        ------
        KeyError
            If the model has no parameter of that name.
        """
        if name not in self._PARAMETER_INDICES:
            raise KeyError(f"{type(self).__name__} has no parameter {name!r}.")
        return self.parameters[..., self._PARAMETER_INDICES[name]]

    def with_parameters(self, parameters: npt.ArrayLike) -> Self:
        """
        Return a model of the same type storing ``parameters``.

        Parameters
        ----------
        parameters : array_like
            Parameters with shape (..., P).

        Raises
        ------
        ValueError
            If the parameters are invalid for this model.
        """
        return replace(self, parameters=np.asarray(parameters, dtype=np.float64))

    def project(self, points: npt.ArrayLike) -> ProjectedPoints:
        """
        Project points of the camera frame to pixels.

        Parameters
        ----------
        points : array_like
            Camera points with shape (..., M, 3), whose leading shape broadcasts with
            the model's.

        Returns
        -------
        ProjectedPoints
            Pixels with shape (..., M, 2) and their validity.

        Raises
        ------
        ValueError
            If ``points`` does not have shape (..., M, 3).
        """
        point_array = self._as_points(points, 3)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            normalized, is_valid = self._normalize(point_array, self._coefficients)
        pixels = self._pixels_from_normalized(normalized)
        return ProjectedPoints(
            pixels=pixels, is_valid=is_valid & np.all(np.isfinite(pixels), axis=-1)
        )

    def unproject(self, pixels: npt.ArrayLike) -> Rays:
        """
        Return the rays of the camera frame that project to ``pixels``.

        Parameters
        ----------
        pixels : array_like
            Pixel coordinates with shape (..., M, 2), whose leading shape broadcasts
            with the model's.

        Returns
        -------
        Rays
            Rays from the camera center with unit directions of shape (..., M, 3).

        Raises
        ------
        ValueError
            If ``pixels`` does not have shape (..., M, 2).
        """
        pixel_array = self._as_points(pixels, 2)
        normalized = self._normalized_from_pixels(pixel_array)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            directions, is_valid = self._denormalize(normalized, self._coefficients)
        return Rays(
            origins=np.broadcast_to(np.zeros(3), directions.shape),
            directions=directions,
            is_valid=is_valid & np.all(np.isfinite(directions), axis=-1),
        )

    def jacobians(
        self,
        points: npt.ArrayLike,
        *,
        method: DerivativeMethod = DerivativeMethod.ANALYTIC,
        relative_step: float = 1e-6,
    ) -> ProjectionJacobians:
        """
        Return the derivatives of ``project`` at points of the camera frame.

        The intrinsic matrix is always differentiated exactly. The map to normalized
        coordinates is differentiated as ``method`` selects: in closed form, in the
        same pass as the projection, or by central differences for verification.

        Parameters
        ----------
        points : array_like
            Camera points with shape (..., M, 3), whose leading shape broadcasts with
            the model's.
        method : DerivativeMethod, default DerivativeMethod.ANALYTIC
            How the map to normalized coordinates is differentiated.
        relative_step : float, default 1e-6
            Step of the central differences relative to the distance of each point
            from the camera center and to the magnitude of each parameter, absolute
            for parameters below unit magnitude. Only ``CENTRAL_DIFFERENCE`` uses it.

        Returns
        -------
        ProjectionJacobians
            Derivatives with respect to the camera points and to ``parameters``.

        Raises
        ------
        ValueError
            If ``points`` does not have shape (..., M, 3) or ``relative_step`` is not
            positive and finite.
        """
        if not (np.isfinite(relative_step) and relative_step > 0.0):
            raise ValueError(
                f"Invalid relative step: must be positive and finite, got {relative_step}."
            )
        point_array = self._as_points(points, 3)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            match method:
                case DerivativeMethod.ANALYTIC:
                    derivatives = self._differentiate(point_array, self._coefficients)
                case DerivativeMethod.CENTRAL_DIFFERENCE:
                    derivatives = self._central_differences(point_array, relative_step)
            return self._pixel_jacobians(derivatives)

    def scale(self, x_factor: npt.ArrayLike, y_factor: npt.ArrayLike) -> Self:
        """
        Return the model for pixel coordinates multiplied by the factors.

        This resizes the image when pixel coordinates have their origin at the
        image's outer corner.

        Parameters
        ----------
        x_factor : array_like
            Factor of x coordinates, broadcastable to the leading shape.
        y_factor : array_like
            Factor of y coordinates, broadcastable to the leading shape.

        Raises
        ------
        ValueError
            If a factor is not positive.
        """
        x_array = np.asarray(x_factor, dtype=np.float64)
        y_array = np.asarray(y_factor, dtype=np.float64)
        if np.any(x_array <= 0.0) or np.any(y_array <= 0.0):
            raise ValueError("Invalid scale factors: must be positive.")
        parameters = np.array(self.parameters)
        for index in (0, 2, 4):
            parameters[..., index] *= x_array
        for index in (1, 3):
            parameters[..., index] *= y_array
        return self.with_parameters(parameters)

    def translate(self, x_offset: npt.ArrayLike, y_offset: npt.ArrayLike) -> Self:
        """
        Return the model for pixel coordinates shifted by the offsets.

        Parameters
        ----------
        x_offset : array_like
            Offset added to x coordinates, broadcastable to the leading shape.
        y_offset : array_like
            Offset added to y coordinates, broadcastable to the leading shape.
        """
        parameters = np.array(self.parameters)
        parameters[..., 2] += np.asarray(x_offset, dtype=np.float64)
        parameters[..., 3] += np.asarray(y_offset, dtype=np.float64)
        return self.with_parameters(parameters)

    @cached_property
    def _coefficients(self) -> FloatArray:
        """Return the model's own parameters with shape (..., 1, E), to broadcast over points."""
        return self.parameters[..., np.newaxis, _LINEAR_COUNT:]

    def _linear_column(self, index: int) -> FloatArray:
        """Return one linear parameter with shape (..., 1), to broadcast over points."""
        return self.parameters[..., np.newaxis, index]

    def _pixel_jacobians(
        self, derivatives: NormalizedDerivatives
    ) -> ProjectionJacobians:
        """
        Chain the derivatives of normalized coordinates with the intrinsic matrix.

        K is upper triangular, so each pixel row is a combination of at most two
        normalized rows, written directly into preallocated arrays.
        """
        normalized = derivatives.normalized
        normalized_points = derivatives.points
        normalized_parameters = derivatives.parameters
        fx = self._linear_column(0)[..., np.newaxis]
        fy = self._linear_column(1)[..., np.newaxis]
        skew = self._linear_column(4)[..., np.newaxis]
        is_skewed = bool(np.any(np.not_equal(self.skew, 0.0)))
        shape = np.broadcast_shapes(normalized.shape[:-1], fx.shape[:-1])
        point_jacobians = np.empty((*shape, 2, 3), dtype=np.float64)
        point_jacobians[..., 0, :] = fx * normalized_points[..., 0, :]
        if is_skewed:
            point_jacobians[..., 0, :] += skew * normalized_points[..., 1, :]
        point_jacobians[..., 1, :] = fy * normalized_points[..., 1, :]
        count = len(self.EXTRA_PARAMETER_NAMES)
        parameter_jacobians = np.zeros(
            (*shape, 2, _LINEAR_COUNT + count), dtype=np.float64
        )
        parameter_jacobians[..., 0, 0] = normalized[..., 0]
        parameter_jacobians[..., 0, 2] = 1.0
        parameter_jacobians[..., 0, 4] = normalized[..., 1]
        parameter_jacobians[..., 1, 1] = normalized[..., 1]
        parameter_jacobians[..., 1, 3] = 1.0
        if count > 0:
            parameter_jacobians[..., 0, _LINEAR_COUNT:] = (
                fx * normalized_parameters[..., 0, :]
            )
            if is_skewed:
                parameter_jacobians[..., 0, _LINEAR_COUNT:] += (
                    skew * normalized_parameters[..., 1, :]
                )
            parameter_jacobians[..., 1, _LINEAR_COUNT:] = (
                fy * normalized_parameters[..., 1, :]
            )
        is_valid = (
            derivatives.is_valid
            & np.isfinite(normalized).all(axis=-1)
            & np.isfinite(point_jacobians).all(axis=(-2, -1))
            & np.isfinite(parameter_jacobians[..., _LINEAR_COUNT:]).all(axis=(-2, -1))
        )
        return ProjectionJacobians(
            points=point_jacobians,
            parameters=parameter_jacobians,
            is_valid=is_valid,
        )

    def _central_differences(
        self, points: FloatArray, relative_step: float
    ) -> NormalizedDerivatives:
        """
        Differentiate ``_normalize`` by central differences of its pure math.

        Points and parameters are perturbed as arrays, so no model is built or
        validated per step. A point counts as valid only where every sample is.
        """
        coefficients = self._coefficients
        normalized, is_valid = self._normalize(points, coefficients)
        shape = normalized.shape[:-1]
        steps = relative_step * np.linalg.norm(points, axis=-1)
        point_derivatives = np.empty((*shape, 2, 3), dtype=np.float64)
        for axis in range(3):
            shifted = np.array(points)
            shifted[..., axis] += steps
            plus, is_plus_valid = self._normalize(shifted, coefficients)
            shifted[..., axis] = points[..., axis] - steps
            minus, is_minus_valid = self._normalize(shifted, coefficients)
            point_derivatives[..., axis] = self._normalized_difference(plus, minus) / (
                2.0 * steps[..., np.newaxis]
            )
            is_valid = is_valid & is_plus_valid & is_minus_valid
        count = len(self.EXTRA_PARAMETER_NAMES)
        parameter_derivatives = np.empty((*shape, 2, count), dtype=np.float64)
        for index in range(count):
            step = relative_step * np.maximum(np.abs(coefficients[..., index]), 1.0)
            shifted = np.array(coefficients)
            shifted[..., index] += step
            plus, is_plus_valid = self._normalize(points, shifted)
            shifted[..., index] = coefficients[..., index] - step
            minus, is_minus_valid = self._normalize(points, shifted)
            parameter_derivatives[..., index] = (plus - minus) / (
                2.0 * step[..., np.newaxis]
            )
            is_valid = is_valid & is_plus_valid & is_minus_valid
        return NormalizedDerivatives(
            normalized=normalized,
            points=point_derivatives,
            parameters=parameter_derivatives,
            is_valid=is_valid,
        )

    def _normalized_difference(self, plus: FloatArray, minus: FloatArray) -> FloatArray:
        """Return the change between normalized coordinates of close directions."""
        return plus - minus

    def _pixels_from_normalized(self, normalized: FloatArray) -> FloatArray:
        x = normalized[..., 0]
        y = normalized[..., 1]
        pixel_x = self._linear_column(0) * x + self._linear_column(2)
        if np.any(np.not_equal(self.skew, 0.0)):
            pixel_x = pixel_x + self._linear_column(4) * y
        pixels = np.empty((*pixel_x.shape, 2), dtype=np.float64)
        pixels[..., 0] = pixel_x
        pixels[..., 1] = self._linear_column(1) * y + self._linear_column(3)
        return pixels

    def _normalized_from_pixels(self, pixels: FloatArray) -> FloatArray:
        y = (pixels[..., 1] - self._linear_column(3)) / self._linear_column(1)
        shifted_x = pixels[..., 0] - self._linear_column(2)
        if np.any(np.not_equal(self.skew, 0.0)):
            shifted_x = shifted_x - self._linear_column(4) * y
        normalized = np.empty((*y.shape, 2), dtype=np.float64)
        normalized[..., 0] = shifted_x / self._linear_column(0)
        normalized[..., 1] = y
        return normalized

    @staticmethod
    def linear_parameters_from_matrix(matrix: npt.ArrayLike) -> FloatArray:
        """
        Return ``fx, fy, cx, cy, skew`` of intrinsic matrices with shape (..., 3, 3).

        Raises
        ------
        ValueError
            If a matrix does not have the form [[fx, skew, cx], [0, fy, cy], [0, 0, 1]].
        """
        array = np.asarray(matrix, dtype=np.float64)
        if array.ndim < 2 or array.shape[-2:] != (3, 3):
            raise ValueError(
                f"Invalid intrinsic matrix: must have shape (..., 3, 3), got shape {array.shape}."
            )
        if not (
            np.allclose(array[..., 1, 0], 0.0)
            and np.allclose(array[..., 2, :2], 0.0)
            and np.allclose(array[..., 2, 2], 1.0)
        ):
            raise ValueError(
                "Invalid intrinsic matrix: must be [[fx, skew, cx], [0, fy, cy], [0, 0, 1]]."
            )
        return np.stack(
            [
                array[..., 0, 0],
                array[..., 1, 1],
                array[..., 0, 2],
                array[..., 1, 2],
                array[..., 0, 1],
            ],
            axis=-1,
        )

    @staticmethod
    def _concatenate_parameters(linear: FloatArray, extra: FloatArray) -> FloatArray:
        """Join linear (..., 5) and extra (..., E) parameters, broadcasting their leading shapes."""
        leading = np.broadcast_shapes(linear.shape[:-1], extra.shape[:-1])
        return np.concatenate(
            [
                np.broadcast_to(linear, (*leading, linear.shape[-1])),
                np.broadcast_to(extra, (*leading, extra.shape[-1])),
            ],
            axis=-1,
        )

    @staticmethod
    def _as_points(points: npt.ArrayLike, dimension: int) -> FloatArray:
        array = np.asarray(points, dtype=np.float64)
        if array.ndim < 2 or array.shape[-1] != dimension:
            raise ValueError(
                f"Invalid points: must have shape (..., M, {dimension}), got shape {array.shape}."
            )
        return array

    @staticmethod
    def _unit_vectors(vectors: FloatArray) -> FloatArray:
        """Return ``vectors`` divided by their lengths along the last axis."""
        return vectors / np.sqrt(np.sum(vectors * vectors, axis=-1, keepdims=True))
