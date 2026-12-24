from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from array_type import BoolArray, FloatArray

from .distortion_derivatives import DistortionDerivatives
from .distortion_inversion import DistortionInversion
from .radius_inversion import RadiusInversion


class Distortion(ABC):
    """
    Lens distortion as pure functions of coordinates and a coefficient array.

    A distortion stores no coefficients. Every method takes them as an array whose
    last axis holds the coefficients and whose leading shape broadcasts with the
    coordinates: one row per camera for projection, or one row per point inside an
    iterative solver that drops points as they converge.

    Each distortion has a radial part ``r ↦ r·g(r²)`` that scales coordinates along
    their direction, and may add terms that do not, such as tangential and thin prism
    terms. ``radius_limit`` bounds the domain where the radial part is increasing,
    and therefore invertible.

    Subclass this class to add a distortion: implement the maps and their exact
    derivatives, and override ``undistort`` when a closed form exists.
    """

    RADIUS_INVERSION: ClassVar[RadiusInversion] = RadiusInversion()
    """Solver of the radial part, exact where every other term vanishes."""

    INITIAL_RADIUS_INVERSION: ClassVar[RadiusInversion] = RadiusInversion(
        step_tolerance=1e-8
    )
    """Coarser solver of the radial part, for the initial guess of the 2D solver."""

    DISTORTION_INVERSION: ClassVar[DistortionInversion] = DistortionInversion()
    """Solver of the full distortion where it has terms that are not radial."""

    @abstractmethod
    def distort(self, coordinates: FloatArray, coefficients: FloatArray) -> FloatArray:
        """
        Apply the distortion.

        Parameters
        ----------
        coordinates : FloatArray
            Undistorted coordinates with shape (..., M, 2).
        coefficients : FloatArray
            Coefficients with shape (..., E), whose leading shape broadcasts with
            (..., M).

        Returns
        -------
        FloatArray
            Distorted coordinates with the broadcast shape (..., M, 2).
        """

    @abstractmethod
    def jacobian(
        self, coordinates: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """
        Apply the distortion and differentiate it with respect to the coordinates.

        Parameters
        ----------
        coordinates : FloatArray
            Undistorted coordinates with shape (..., M, 2).
        coefficients : FloatArray
            Coefficients with shape (..., E), broadcasting with (..., M).

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Distorted coordinates with shape (..., M, 2) and d(distorted) /
            d(coordinates) with shape (..., M, 2, 2).
        """

    @abstractmethod
    def differentiate(
        self, coordinates: FloatArray, coefficients: FloatArray
    ) -> DistortionDerivatives:
        """
        Apply the distortion and differentiate it with respect to everything it takes.

        Parameters
        ----------
        coordinates : FloatArray
            Undistorted coordinates with shape (..., M, 2).
        coefficients : FloatArray
            Coefficients with shape (..., E), broadcasting with (..., M).

        Returns
        -------
        DistortionDerivatives
            Distorted coordinates with exact derivatives with respect to the
            coordinates and the coefficients.
        """

    @abstractmethod
    def radial_map(
        self, radius: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """
        Return the radial part ``r·g(r²)`` and its derivative with respect to r.

        Parameters
        ----------
        radius : FloatArray
            Undistorted radii with shape (...,).
        coefficients : FloatArray
            Coefficients with shape (..., E), broadcasting with the radii.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Distorted radii and derivatives with the broadcast shape.
        """

    @abstractmethod
    def radius_limit(self, coefficients: FloatArray) -> FloatArray:
        """
        Return the first undistorted radius where the radial part stops increasing.

        Parameters
        ----------
        coefficients : FloatArray
            Coefficients with shape (..., E).

        Returns
        -------
        FloatArray
            Radii with shape (...,), infinite where the radial part increases
            everywhere.
        """

    @abstractmethod
    def has_non_radial_terms(self, coefficients: FloatArray) -> BoolArray:
        """
        Return whether the distortion moves points off their radial direction.

        Parameters
        ----------
        coefficients : FloatArray
            Coefficients with shape (..., E).

        Returns
        -------
        BoolArray
            Whether any tangential or similar coefficient is nonzero, with shape (...,).
        """

    def undistort(
        self,
        distorted: FloatArray,
        coefficients: FloatArray,
        radius_limit: FloatArray,
    ) -> tuple[FloatArray, BoolArray]:
        """
        Invert the distortion within the radius limit.

        The radial part is inverted first by a safeguarded scalar iteration on the
        radius in ``[0, radius_limit]``, which is exact where every other term
        vanishes. Points of cameras with other terms are then refined by damped
        Newton iterations on the full distortion, starting from the radial solution.

        Parameters
        ----------
        distorted : FloatArray
            Distorted coordinates with shape (..., M, 2).
        coefficients : FloatArray
            Coefficients with shape (..., E), broadcasting with (..., M).
        radius_limit : FloatArray
            Largest undistorted radius of a valid solution, broadcasting with
            (..., M); usually ``radius_limit(coefficients)``.

        Returns
        -------
        tuple[FloatArray, BoolArray]
            Undistorted coordinates with the broadcast shape (..., M, 2), and whether
            each one is a valid solution with shape (..., M).
        """
        distorted_radius = np.hypot(distorted[..., 0], distorted[..., 1])
        is_refined = self.has_non_radial_terms(coefficients)
        # Newton's quadratic convergence makes a radius accurate to 1e-8 as good a
        # start as an exact one wherever the 2D solver refines every point.
        radius_inversion = (
            self.INITIAL_RADIUS_INVERSION
            if np.all(is_refined)
            else self.RADIUS_INVERSION
        )
        radius, is_valid = radius_inversion.solve(
            self.radial_map, distorted_radius, coefficients, radius_limit
        )
        is_off_center = distorted_radius > 0.0
        scale = radius / np.where(is_off_center, distorted_radius, 1.0)
        undistorted = distorted * scale[..., np.newaxis]
        if not np.any(is_refined):
            return undistorted, is_valid
        is_refined = np.broadcast_to(is_refined, is_valid.shape)
        refined, is_refined_valid = self.DISTORTION_INVERSION.solve(
            self.distort,
            self.jacobian,
            distorted,
            coefficients,
            undistorted,
            radius_limit,
            is_refined,
        )
        return refined, np.where(is_refined, is_refined_valid, is_valid)
