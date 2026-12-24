from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import BoolArray, FloatArray


class RayProjection(Enum):
    """
    Map from camera points to undistorted coordinates, before any lens distortion.

    The camera frame follows the OpenCV convention: +Z is the viewing direction. Both
    members keep the direction of ``(X, Y)`` and differ in the length they give it,
    a function of the angle θ between the point and +Z.

    Attributes
    ----------
    PERSPECTIVE : RayProjection
        Division by depth, ``(X, Y) / Z``, of length tan θ. Exact for straight-line
        lenses, but only points in front of the plane Z = 0 are valid.
    EQUIDISTANT : RayProjection
        Angle coordinates ``(X, Y) · θ / sqrt(X² + Y²)``, of length θ. Covers every
        direction except straight behind the camera, so fisheye lenses beyond 180
        degrees stay representable.
    """

    PERSPECTIVE = "perspective"
    EQUIDISTANT = "equidistant"

    @property
    def maximum_radius(self) -> float:
        """
        Supremum of the length of undistorted coordinates.

        Returns
        -------
        float
            Infinity for ``PERSPECTIVE``, π for ``EQUIDISTANT``.
        """
        match self:
            case RayProjection.PERSPECTIVE:
                return float("inf")
            case RayProjection.EQUIDISTANT:
                return float(np.pi)

    def project(self, points: FloatArray) -> tuple[FloatArray, BoolArray]:
        """
        Map camera points to undistorted coordinates.

        Parameters
        ----------
        points : FloatArray
            Camera points with shape (..., M, 3).

        Returns
        -------
        tuple[FloatArray, BoolArray]
            Coordinates with shape (..., M, 2), and whether each point lies in the
            projection's domain, with shape (..., M). Coordinates of invalid points
            are unspecified.
        """
        factor, is_valid = self._factor(points)
        return points[..., :2] * factor[..., np.newaxis], is_valid

    def differentiate(
        self, points: FloatArray
    ) -> tuple[FloatArray, FloatArray, BoolArray]:
        """
        Map camera points to undistorted coordinates together with their derivatives.

        Parameters
        ----------
        points : FloatArray
            Camera points with shape (..., M, 3).

        Returns
        -------
        tuple[FloatArray, FloatArray, BoolArray]
            Coordinates with shape (..., M, 2), d(coordinates) / d(point) with shape
            (..., M, 2, 3), and validity with shape (..., M). The derivatives are exact,
            including their limit on the optical axis.
        """
        x = points[..., 0]
        y = points[..., 1]
        z = points[..., 2]
        factor, is_valid = self._factor(points)
        jacobian = np.empty((*points.shape[:-1], 2, 3), dtype=np.float64)
        match self:
            case RayProjection.PERSPECTIVE:
                jacobian[..., 0, 0] = factor
                jacobian[..., 0, 1] = 0.0
                jacobian[..., 1, 0] = 0.0
                jacobian[..., 1, 1] = factor
                jacobian[..., 0, 2] = -x * factor * factor
                jacobian[..., 1, 2] = -y * factor * factor
            case RayProjection.EQUIDISTANT:
                squared_radius = x * x + y * y
                inverse_squared_norm = 1.0 / (squared_radius + z * z)
                is_off_axis = squared_radius > 0.0
                # d(θ/r)/dr / r: its cancellation for small r is bounded by eps·θ/r,
                # because it only enters multiplied by X·X, X·Y, or Y·Y.
                curvature = np.where(
                    is_off_axis,
                    (z * inverse_squared_norm - factor)
                    / np.where(is_off_axis, squared_radius, 1.0),
                    0.0,
                )
                cross = curvature * x * y
                jacobian[..., 0, 0] = factor + curvature * x * x
                jacobian[..., 0, 1] = cross
                jacobian[..., 1, 0] = cross
                jacobian[..., 1, 1] = factor + curvature * y * y
                jacobian[..., 0, 2] = -x * inverse_squared_norm
                jacobian[..., 1, 2] = -y * inverse_squared_norm
        coordinates = points[..., :2] * factor[..., np.newaxis]
        return coordinates, jacobian, is_valid

    def directions(self, coordinates: FloatArray) -> FloatArray:
        """
        Return the unit directions whose undistorted coordinates are ``coordinates``.

        Parameters
        ----------
        coordinates : FloatArray
            Undistorted coordinates with shape (..., M, 2). For ``EQUIDISTANT`` their
            length should not exceed π.

        Returns
        -------
        FloatArray
            Unit directions with shape (..., M, 3).
        """
        directions = np.empty((*coordinates.shape[:-1], 3), dtype=np.float64)
        squared_radius = np.sum(coordinates * coordinates, axis=-1)
        match self:
            case RayProjection.PERSPECTIVE:
                inverse_norm = 1.0 / np.sqrt(1.0 + squared_radius)
                directions[..., :2] = coordinates * inverse_norm[..., np.newaxis]
                directions[..., 2] = inverse_norm
            case RayProjection.EQUIDISTANT:
                theta = np.sqrt(squared_radius)
                # np.sinc is exactly 1 at 0, so the optical axis needs no branch.
                directions[..., :2] = (
                    coordinates * np.sinc(theta / np.pi)[..., np.newaxis]
                )
                directions[..., 2] = np.cos(theta)
        return directions

    def _factor(self, points: FloatArray) -> tuple[FloatArray, BoolArray]:
        """Return the scale from ``(X, Y)`` to coordinates, with exact limits on the axis."""
        x = points[..., 0]
        y = points[..., 1]
        z = points[..., 2]
        match self:
            case RayProjection.PERSPECTIVE:
                is_valid = z > 0.0
                return 1.0 / np.where(is_valid, z, 1.0), is_valid
            case RayProjection.EQUIDISTANT:
                radius = np.hypot(x, y)
                is_off_axis = radius > 0.0
                is_valid = is_off_axis | (z > 0.0)
                # θ / r tends to 1 / Z on the axis, for any scale of the point.
                factor = np.where(
                    is_off_axis,
                    np.arctan2(radius, z) / np.where(is_off_axis, radius, 1.0),
                    1.0 / np.where(is_valid, z, 1.0),
                )
                return factor, is_valid
