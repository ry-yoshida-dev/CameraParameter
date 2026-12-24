from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from .projected_points import ProjectedPoints
from .projection_jacobians import ProjectionJacobians
from .rays import Rays

_NEWTON_ITERATIONS = 100
_NEWTON_STEP_TOLERANCE = 1e-12
_NEWTON_RESIDUAL_TOLERANCE = 1e-9
_JACOBIAN_STEP = 1e-7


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
    implement the maps to and from normalized coordinates.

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

    parameters: FloatArray
    """Parameters with shape (..., P) in the order of ``parameter_names``."""

    def __post_init__(self) -> None:
        """Validate the parameters and store a read-only float64 copy of them."""
        parameters = np.array(self.parameters, dtype=np.float64, copy=True)
        expected = len(self.parameter_names())
        if parameters.ndim == 0 or parameters.shape[-1] != expected:
            raise ValueError(
                f"Invalid parameters for {type(self).__name__}: must have shape (..., {expected}) "
                + f"for {', '.join(self.parameter_names())}, got shape {parameters.shape}."
            )
        if not np.all(np.isfinite(parameters)):
            raise ValueError("Invalid parameters: must be finite.")
        if np.any(parameters[..., 0] <= 0.0) or np.any(parameters[..., 1] <= 0.0):
            raise ValueError("Invalid parameters: fx and fy must be positive.")
        self._validate_extra_parameters(
            parameters[..., len(self.LINEAR_PARAMETER_NAMES) :]
        )
        parameters.setflags(write=False)
        object.__setattr__(self, "parameters", parameters)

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

    def _validate_extra_parameters(self, extra_parameters: FloatArray) -> None:
        """Check the model's own parameters; subclasses raise ValueError when invalid."""
        del extra_parameters

    @abstractmethod
    def _normalize(self, points: FloatArray) -> tuple[FloatArray, BoolArray]:
        """Map camera points (..., M, 3) to normalized coordinates (..., M, 2)."""

    @abstractmethod
    def _denormalize(self, normalized: FloatArray) -> tuple[FloatArray, BoolArray]:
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
        return self.parameters[..., len(self.LINEAR_PARAMETER_NAMES) :]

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
        names = self.parameter_names()
        if name not in names:
            raise KeyError(f"{type(self).__name__} has no parameter {name!r}.")
        return self.parameters[..., names.index(name)]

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
        with np.errstate(divide="ignore", invalid="ignore"):
            normalized, is_valid = self._normalize(point_array)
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
        with np.errstate(divide="ignore", invalid="ignore"):
            directions, is_valid = self._denormalize(normalized)
        return Rays(
            origins=np.zeros_like(directions),
            directions=directions,
            is_valid=is_valid & np.all(np.isfinite(directions), axis=-1),
        )

    def jacobians(
        self, points: npt.ArrayLike, relative_step: float = 1e-6
    ) -> ProjectionJacobians:
        """
        Return the derivatives of ``project`` at points of the camera frame.

        The intrinsic matrix is differentiated exactly. The map to normalized
        coordinates is differentiated by ``_normalized_jacobians``, which takes
        central differences unless a model overrides it with exact derivatives.

        Parameters
        ----------
        points : array_like
            Camera points with shape (..., M, 3), whose leading shape broadcasts with
            the model's.
        relative_step : float, default 1e-6
            Step of the differences relative to the distance of each point from the
            camera center and to the magnitude of each parameter, and absolute below
            unit magnitude.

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
        with np.errstate(divide="ignore", invalid="ignore"):
            normalized, is_valid = self._normalize(point_array)
            point_derivatives, extra_derivatives, are_derivatives_valid = (
                self._normalized_jacobians(point_array, relative_step)
            )
        linear = self.matrix[..., np.newaxis, :2, :2]
        x = normalized[..., 0]
        y = normalized[..., 1]
        zeros = np.zeros_like(x)
        ones = np.ones_like(x)
        linear_parameters = np.stack(
            [
                np.stack([x, zeros, ones, zeros, y], axis=-1),
                np.stack([zeros, y, zeros, ones, zeros], axis=-1),
            ],
            axis=-2,
        )
        point_jacobians = linear @ point_derivatives
        extra_jacobians = linear @ extra_derivatives
        leading = np.broadcast_shapes(
            linear_parameters.shape[:-1], extra_jacobians.shape[:-1]
        )
        parameter_jacobians = np.concatenate(
            [
                np.broadcast_to(linear_parameters, (*leading, 5)),
                np.broadcast_to(extra_jacobians, (*leading, extra_jacobians.shape[-1])),
            ],
            axis=-1,
        )
        return ProjectionJacobians(
            points=point_jacobians,
            parameters=parameter_jacobians,
            is_valid=is_valid
            & are_derivatives_valid
            & np.all(np.isfinite(point_jacobians), axis=(-2, -1))
            & np.all(np.isfinite(parameter_jacobians), axis=(-2, -1)),
        )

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

    def _normalized_jacobians(
        self, points: FloatArray, relative_step: float
    ) -> tuple[FloatArray, FloatArray, BoolArray]:
        """
        Differentiate ``_normalize`` by central differences.

        Returns d(normalized) / d(point) with shape (..., M, 2, 3), d(normalized) /
        d(extra parameters) with shape (..., M, 2, E), and whether every sampled
        point was valid. A parameter whose step would leave the model's valid range
        is differenced on one side. Models override this with exact derivatives.
        """
        normalized, is_valid = self._normalize(points)
        steps = relative_step * np.maximum(np.linalg.norm(points, axis=-1), 1.0)
        point_columns: list[FloatArray] = []
        for axis in range(3):
            offset = np.zeros_like(points)
            offset[..., axis] = steps
            plus, is_plus_valid = self._normalize(points + offset)
            minus, is_minus_valid = self._normalize(points - offset)
            point_columns.append((plus - minus) / (2.0 * steps[..., np.newaxis]))
            is_valid = is_valid & is_plus_valid & is_minus_valid
        extra_columns: list[FloatArray] = []
        offset_index = len(self.LINEAR_PARAMETER_NAMES)
        for index in range(len(self.EXTRA_PARAMETER_NAMES)):
            column = offset_index + index
            step = relative_step * np.maximum(np.abs(self.parameters[..., column]), 1.0)
            plus_model = self._shifted(column, step)
            minus_model = self._shifted(column, -step)
            if plus_model is None and minus_model is None:
                raise ValueError(
                    f"Cannot differentiate {type(self).__name__} with respect to "
                    + f"{self.EXTRA_PARAMETER_NAMES[index]}: every step leaves its valid range."
                )
            plus, is_plus_valid = (
                (normalized, is_valid)
                if plus_model is None
                else plus_model._normalize(points)
            )
            minus, is_minus_valid = (
                (normalized, is_valid)
                if minus_model is None
                else minus_model._normalize(points)
            )
            width = step if plus_model is None or minus_model is None else 2.0 * step
            extra_columns.append((plus - minus) / width[..., np.newaxis, np.newaxis])
            is_valid = is_valid & is_plus_valid & is_minus_valid
        point_derivatives = np.stack(point_columns, axis=-1)
        extra_derivatives = (
            np.stack(extra_columns, axis=-1)
            if extra_columns
            else np.zeros((*normalized.shape, 0), dtype=np.float64)
        )
        return point_derivatives, extra_derivatives, is_valid

    def _shifted(self, column: int, step: FloatArray) -> Self | None:
        """Return the model with ``step`` added to one parameter, or None if invalid."""
        parameters = np.array(self.parameters)
        parameters[..., column] += step
        try:
            return self.with_parameters(parameters)
        except ValueError:
            return None

    def _column(self, name: str) -> FloatArray:
        """Return one parameter with a trailing axis, to broadcast over M points."""
        return self.parameter(name)[..., np.newaxis]

    def _pixels_from_normalized(self, normalized: FloatArray) -> FloatArray:
        x = normalized[..., 0]
        y = normalized[..., 1]
        pixel_x = self._column("fx") * x + self._column("skew") * y + self._column("cx")
        pixel_y = self._column("fy") * y + self._column("cy")
        return np.stack([pixel_x, pixel_y], axis=-1)

    def _normalized_from_pixels(self, pixels: FloatArray) -> FloatArray:
        y = (pixels[..., 1] - self._column("cy")) / self._column("fy")
        x = (
            pixels[..., 0] - self._column("cx") - self._column("skew") * y
        ) / self._column("fx")
        return np.stack([x, y], axis=-1)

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

    @staticmethod
    def _perspective_from_camera(points: FloatArray) -> tuple[FloatArray, BoolArray]:
        """Divide by depth; points at or behind the camera plane are invalid."""
        depth = points[..., 2]
        is_valid = depth > 0.0
        safe_depth = np.where(is_valid, depth, 1.0)
        return points[..., :2] / safe_depth[..., np.newaxis], is_valid

    @staticmethod
    def _camera_from_perspective(normalized: FloatArray) -> FloatArray:
        """Return unit directions through normalized coordinates on the plane z = 1."""
        directions = np.concatenate(
            [normalized, np.ones((*normalized.shape[:-1], 1), dtype=np.float64)],
            axis=-1,
        )
        return CameraModel._unit_vectors(directions)

    @staticmethod
    def _fisheye_from_camera(points: FloatArray) -> tuple[FloatArray, BoolArray]:
        """
        Scale the direction toward each point to the length of its angle from +Z.

        Unlike perspective division, this covers directions beyond 90 degrees from
        the viewing direction.
        """
        radius = np.hypot(points[..., 0], points[..., 1])
        theta = np.arctan2(radius, points[..., 2])
        is_off_axis = radius > np.finfo(np.float64).eps
        factor = np.where(is_off_axis, theta / np.where(is_off_axis, radius, 1.0), 0.0)
        is_valid = is_off_axis | (points[..., 2] > 0.0)
        return points[..., :2] * factor[..., np.newaxis], is_valid

    @staticmethod
    def _camera_from_fisheye(normalized: FloatArray) -> tuple[FloatArray, BoolArray]:
        """Invert ``_fisheye_from_camera``; angles beyond π are invalid."""
        theta = np.sqrt(np.sum(normalized * normalized, axis=-1))
        is_off_axis = theta > np.finfo(np.float64).eps
        factor = np.where(
            is_off_axis, np.sin(theta) / np.where(is_off_axis, theta, 1.0), 1.0
        )
        directions = np.concatenate(
            [normalized * factor[..., np.newaxis], np.cos(theta)[..., np.newaxis]],
            axis=-1,
        )
        return directions, theta <= np.pi

    @staticmethod
    def _invert_distortion(
        targets: FloatArray, distort: Callable[[FloatArray], FloatArray]
    ) -> tuple[FloatArray, BoolArray]:
        """
        Solve ``distort(x) = targets`` for x by Newton's method, starting at ``targets``.

        The Jacobian is taken by central differences, so any distortion function
        can be inverted. Returns the solutions and whether each one converged.
        """
        solutions = np.array(targets, dtype=np.float64)
        step_x = np.array([_JACOBIAN_STEP, 0.0])
        step_y = np.array([0.0, _JACOBIAN_STEP])
        for _ in range(_NEWTON_ITERATIONS):
            residuals = distort(solutions) - targets
            column_x = (distort(solutions + step_x) - distort(solutions - step_x)) / (
                2.0 * _JACOBIAN_STEP
            )
            column_y = (distort(solutions + step_y) - distort(solutions - step_y)) / (
                2.0 * _JACOBIAN_STEP
            )
            determinant = (
                column_x[..., 0] * column_y[..., 1]
                - column_y[..., 0] * column_x[..., 1]
            )
            safe_determinant = np.where(np.abs(determinant) > 0.0, determinant, 1.0)
            step = (
                np.stack(
                    [
                        column_y[..., 1] * residuals[..., 0]
                        - column_y[..., 0] * residuals[..., 1],
                        column_x[..., 0] * residuals[..., 1]
                        - column_x[..., 1] * residuals[..., 0],
                    ],
                    axis=-1,
                )
                / safe_determinant[..., np.newaxis]
            )
            solutions = solutions - step
            if not np.any(np.abs(step) > _NEWTON_STEP_TOLERANCE):
                break
        residuals = distort(solutions) - targets
        residual_norms = np.sqrt(np.sum(residuals * residuals, axis=-1))
        return solutions, residual_norms <= _NEWTON_RESIDUAL_TOLERANCE
