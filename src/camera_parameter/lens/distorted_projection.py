from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray

from .distortion import Distortion
from .normalized_derivatives import NormalizedDerivatives
from .ray_projection import RayProjection


@dataclass(frozen=True)
class DistortedProjection:
    """
    Ray projection followed by lens distortion, the map of most camera models.

    Camera points map to undistorted coordinates by ``projection`` and then to
    normalized coordinates by ``distortion``. Both stages are invertible only within
    a radius limit, the smaller of the projection's maximum radius and the first
    radius where the radial part of the distortion stops increasing; points beyond it
    are invalid in both directions.

    Parameters
    ----------
    projection : RayProjection
        Map from camera points to undistorted coordinates.
    distortion : Distortion
        Map from undistorted to normalized coordinates.
    """

    projection: RayProjection
    distortion: Distortion

    def radius_limit(self, coefficients: FloatArray) -> FloatArray:
        """
        Return the largest undistorted radius of the invertible domain.

        Parameters
        ----------
        coefficients : FloatArray
            Distortion coefficients with shape (..., E).

        Returns
        -------
        FloatArray
            Radii with shape (...,), possibly infinite.
        """
        return np.minimum(
            self.distortion.radius_limit(coefficients),
            self.projection.maximum_radius,
        )

    def normalize(
        self, points: FloatArray, coefficients: FloatArray, radius_limit: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        """
        Map camera points to normalized coordinates.

        Parameters
        ----------
        points : FloatArray
            Camera points with shape (..., M, 3).
        coefficients : FloatArray
            Distortion coefficients with shape (..., E), broadcasting with (..., M).
        radius_limit : FloatArray
            Radius limit broadcasting with (..., M).

        Returns
        -------
        tuple[FloatArray, BoolArray]
            Normalized coordinates with shape (..., M, 2), and whether each point lies
            strictly inside the radius limit.
        """
        undistorted, is_valid = self.projection.project(points)
        is_inside = (
            np.sum(undistorted * undistorted, axis=-1) < radius_limit * radius_limit
        )
        return self.distortion.distort(undistorted, coefficients), is_valid & is_inside

    def differentiate(
        self, points: FloatArray, coefficients: FloatArray, radius_limit: FloatArray
    ) -> NormalizedDerivatives:
        """
        Map camera points to normalized coordinates with exact derivatives.

        Parameters
        ----------
        points : FloatArray
            Camera points with shape (..., M, 3).
        coefficients : FloatArray
            Distortion coefficients with shape (..., E), broadcasting with (..., M).
        radius_limit : FloatArray
            Radius limit broadcasting with (..., M).

        Returns
        -------
        NormalizedDerivatives
            Normalized coordinates with their derivatives with respect to the points
            and the coefficients.
        """
        undistorted, projection_jacobian, is_valid = self.projection.differentiate(
            points
        )
        is_inside = (
            np.sum(undistorted * undistorted, axis=-1) < radius_limit * radius_limit
        )
        derivatives = self.distortion.differentiate(undistorted, coefficients)
        distortion_jacobian = derivatives.coordinates
        point_jacobian = (
            distortion_jacobian[..., :, 0:1] * projection_jacobian[..., 0:1, :]
            + distortion_jacobian[..., :, 1:2] * projection_jacobian[..., 1:2, :]
        )
        return NormalizedDerivatives(
            normalized=derivatives.values,
            points=point_jacobian,
            parameters=derivatives.coefficients,
            is_valid=is_valid & is_inside,
        )

    def denormalize(
        self, normalized: FloatArray, coefficients: FloatArray, radius_limit: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        """
        Map normalized coordinates to unit ray directions.

        Parameters
        ----------
        normalized : FloatArray
            Normalized coordinates with shape (..., M, 2).
        coefficients : FloatArray
            Distortion coefficients with shape (..., E), broadcasting with (..., M).
        radius_limit : FloatArray
            Radius limit broadcasting with (..., M).

        Returns
        -------
        tuple[FloatArray, BoolArray]
            Unit directions with shape (..., M, 3), and whether each one is the unique
            solution within the radius limit.
        """
        undistorted, is_valid = self.distortion.undistort(
            normalized, coefficients, radius_limit
        )
        return self.projection.directions(undistorted), is_valid
