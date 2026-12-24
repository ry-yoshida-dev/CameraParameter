"""Tests for the lens building blocks: polynomials, ray projections, and solvers."""

from __future__ import annotations

import math

import numpy as np
import pytest
from array_type import FloatArray

from camera_parameter import FieldOfViewCameraModel
from camera_parameter.lens import (
    DistortionInversion,
    RadialPolynomial,
    RadialTangentialDistortion,
    RadiusInversion,
    RayProjection,
)


class TestRadialPolynomial:
    def test_first_positive_root_of_batch(self) -> None:
        """Each row's smallest positive root, or infinity where none exists."""
        coefficients = np.array(
            [
                [1.0, -1.0, 0.0],  # 1 - s: root 1
                [1.0, -3.0, 2.0],  # (1 - s)(1 - 2s): roots 1/2 and 1
                [1.0, 1.0, 0.0],  # 1 + s: root -1 only
                [1.0, 0.0, 1.0],  # 1 + s²: complex roots
                [1.0, 0.0, 0.0],  # constant
            ]
        )
        np.testing.assert_allclose(
            RadialPolynomial.first_positive_root(coefficients),
            [1.0, 0.5, np.inf, np.inf, np.inf],
            rtol=1e-15,
        )

    def test_root_of_kannala_brandt_slope(self) -> None:
        """The slope 1 + 3·k1·s of θ·(1 + k1·θ²) vanishes at s = -1 / (3·k1)."""
        root = RadialPolynomial.first_positive_root(np.array([1.0, 3.0 * -0.2]))
        assert float(root) == pytest.approx(1.0 / 0.6, rel=1e-15)

    def test_values_and_multiplication(self) -> None:
        polynomial = RadialPolynomial((2, 0))
        parameters = np.array([0.5, 9.0, -0.25])
        squared_radius = np.array([0.0, 2.0])
        value, derivative = polynomial.value_and_derivative(squared_radius, parameters)
        np.testing.assert_allclose(
            value, 1.0 - 0.25 * squared_radius + 0.5 * squared_radius**2
        )
        np.testing.assert_allclose(derivative, -0.25 + squared_radius)
        np.testing.assert_allclose(
            polynomial.increment(squared_radius, parameters), value - 1.0
        )
        np.testing.assert_allclose(
            RadialPolynomial.multiply(np.array([1.0, 2.0]), np.array([1.0, -1.0, 3.0])),
            [1.0, 1.0, 1.0, 6.0],
        )


class TestRayProjection:
    @pytest.mark.parametrize("projection", list(RayProjection))
    def test_directions_invert_projection(self, projection: RayProjection) -> None:
        points = np.array([[0.3, -0.2, 1.0], [0.0, 0.0, 2.0], [1e-9, 0.0, 1.0]])
        coordinates, is_valid = projection.project(points)
        assert np.all(is_valid)
        np.testing.assert_allclose(
            projection.directions(coordinates),
            points / np.linalg.norm(points, axis=-1, keepdims=True),
            atol=1e-16,
        )

    def test_equidistant_covers_rays_behind(self) -> None:
        projection = RayProjection.EQUIDISTANT
        coordinates, is_valid = projection.project(np.array([[1.0, 0.0, -1.0]]))
        assert is_valid[0]
        np.testing.assert_allclose(coordinates, [[0.75 * math.pi, 0.0]])
        assert projection.maximum_radius == math.pi
        assert RayProjection.PERSPECTIVE.maximum_radius == math.inf


class TestFieldOfView:
    def test_distortion_is_exact_near_zero(self) -> None:
        """The closed forms keep full precision at small radii and small ω."""
        for omega in (0.8, 1e-3, 1e-9):
            model = FieldOfViewCameraModel.create(
                fx=1.0, fy=1.0, cx=0.0, cy=0.0, omega=omega
            )
            radius_list = [1e-12, 9e-3, 0.011, 0.3]
            radii = np.array(radius_list)
            distorted = model.distort(np.stack([radii, np.zeros(4)], axis=-1))[:, 0]
            # atan(2r·tan(ω/2)) / ω by math, which is exact to rounding here.
            expected = [
                math.atan(2.0 * r * math.tan(omega / 2.0)) / omega for r in radius_list
            ]
            np.testing.assert_allclose(distorted, expected, rtol=4e-16)
            undistorted, is_valid = model.undistort(
                np.stack([distorted, np.zeros(4)], axis=-1)
            )
            assert np.all(is_valid)
            np.testing.assert_allclose(undistorted[:, 0], radii, rtol=4e-16)

    def test_identity_radius(self) -> None:
        """At r = 1/2 the distortion is the identity for every ω."""
        model = FieldOfViewCameraModel.create(fx=1.0, fy=1.0, cx=0.0, cy=0.0, omega=2.0)
        np.testing.assert_allclose(
            model.distort(np.array([[0.5, 0.0]])), [[0.5, 0.0]], rtol=1e-15
        )

    def test_zero_omega_is_identity(self) -> None:
        model = FieldOfViewCameraModel.create(fx=1.0, fy=1.0, cx=0.0, cy=0.0, omega=0.0)
        coordinates = np.array([[0.3, -0.4], [0.0, 0.0]])
        np.testing.assert_array_equal(model.distort(coordinates), coordinates)
        undistorted, is_valid = model.undistort(coordinates)
        np.testing.assert_array_equal(undistorted, coordinates)
        assert np.all(is_valid)


def _cubic(radius: FloatArray, parameters: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return r + c·r³ and its derivative, with c in the only parameter column."""
    coefficient = parameters[..., 0]
    return radius + coefficient * radius**3, 1.0 + 3.0 * coefficient * radius**2


class TestRadiusInversion:
    def test_solves_increasing_map(self) -> None:
        targets = np.array([0.0, 1e-9, 0.5, 2.0, 1e6])
        radii, is_valid = RadiusInversion().solve(
            _cubic, targets, np.array([[1.0]]), np.array([np.inf])
        )
        assert np.all(is_valid)
        value, _ = _cubic(radii, np.array([[1.0]]))
        np.testing.assert_allclose(value, targets, rtol=4e-16)

    def test_rejects_targets_beyond_the_monotone_domain(self) -> None:
        """r - r³/3 increases up to r = 1, where it reaches 2/3."""
        targets = np.array([0.5, 2.0 / 3.0 - 1e-6, 0.7, np.nan])
        radii, is_valid = RadiusInversion().solve(
            _cubic, targets, np.array([[-1.0 / 3.0]]), np.array([1.0])
        )
        np.testing.assert_array_equal(is_valid, [True, True, False, False])
        assert np.all(radii[:2] <= 1.0)


class TestDistortionInversion:
    def test_solves_tangential_distortion(self) -> None:
        distortion = RadialTangentialDistortion.from_names(
            ("k1", "p1", "p2"), numerator=("k1",), tangential=("p1", "p2")
        )
        parameters = np.array([[0.1, 0.02, -0.03]])
        coordinates = np.array([[0.3, -0.2], [0.0, 0.0], [-0.5, 0.4]])
        targets = distortion.distort(coordinates, parameters)
        solutions, is_valid = DistortionInversion().solve(
            distortion.distort,
            distortion.jacobian,
            targets,
            parameters,
            targets.copy(),
            np.array([np.inf]),
            np.ones(3, dtype=np.bool_),
        )
        assert np.all(is_valid)
        np.testing.assert_allclose(solutions, coordinates, atol=1e-15)
