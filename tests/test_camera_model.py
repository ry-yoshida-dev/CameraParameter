"""Tests for CameraModel and its implementations."""

from __future__ import annotations

import math

import numpy as np
import pytest
from array_type import FloatArray

from camera_parameter import (
    CameraModel,
    EquirectangularCameraModel,
    FieldOfViewCameraModel,
    KannalaBrandtCameraModel,
    PinholeCameraModel,
    RadialTangentialCameraModel,
    UnifiedCameraModel,
)


def unit(vectors: FloatArray) -> FloatArray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


class TestRoundTrip:
    def test_unproject_inverts_project(
        self, camera_model: CameraModel, camera_points: FloatArray
    ) -> None:
        """Projecting points and unprojecting the pixels returns their directions."""
        projected = camera_model.project(camera_points)
        rays = camera_model.unproject(projected.pixels)
        assert np.all(projected.is_valid)
        assert np.all(rays.is_valid)
        np.testing.assert_allclose(rays.directions, unit(camera_points), atol=1e-9)
        np.testing.assert_allclose(rays.origins, 0.0)

    def test_batch_parameters_broadcast(
        self, camera_model: CameraModel, camera_points: FloatArray
    ) -> None:
        """A model with leading shape (2,) projects shared points into both cameras."""
        doubled = camera_model.with_parameters(np.stack([camera_model.parameters] * 2))
        single = camera_model.project(camera_points).pixels
        batch = doubled.project(camera_points)
        assert batch.pixels.shape == (2, 50, 2)
        np.testing.assert_allclose(batch.pixels, np.stack([single, single]))
        np.testing.assert_allclose(
            doubled.unproject(batch.pixels).directions[1, ...],
            unit(camera_points),
            atol=1e-9,
        )


class TestKnownValues:
    def test_pinhole_with_skew(self) -> None:
        """Pixel x includes skew times normalized y."""
        model = PinholeCameraModel.create(
            fx=100.0, fy=200.0, cx=10.0, cy=20.0, skew=5.0
        )
        pixels = model.project([[1.0, 2.0, 4.0]]).pixels
        np.testing.assert_allclose(
            pixels, [[100.0 * 0.25 + 5.0 * 0.5 + 10.0, 200.0 * 0.5 + 20.0]]
        )

    def test_radial_tangential_formula(self) -> None:
        """Distortion matches the OpenCV formula written out."""
        k1, k2, p1, p2, k3 = -0.2, 0.05, 1e-3, -2e-3, 1e-3
        model = RadialTangentialCameraModel.create(
            fx=1.0, fy=1.0, cx=0.0, cy=0.0, k1=k1, k2=k2, p1=p1, p2=p2, k3=k3
        )
        x, y = 0.3, -0.2
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        expected = [
            x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
        ]
        np.testing.assert_allclose(model.project([[x, y, 1.0]]).pixels, [expected])

    def test_kannala_brandt_is_equidistant_without_coefficients(self) -> None:
        """With zero coefficients the pixel radius is f times the angle, beyond 90 degrees too."""
        model = KannalaBrandtCameraModel.create(fx=100.0, fy=100.0, cx=0.0, cy=0.0)
        angle = math.radians(120.0)
        projected = model.project([[math.sin(angle), 0.0, math.cos(angle)]])
        assert projected.is_valid[0]
        np.testing.assert_allclose(projected.pixels, [[100.0 * angle, 0.0]])

    def test_pinhole_rejects_points_behind(
        self, camera_models: dict[str, CameraModel]
    ) -> None:
        """Points at or behind the camera plane are invalid for perspective models."""
        model = camera_models["pinhole"]
        assert not np.any(model.project([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]).is_valid)

    def test_equirectangular_directions(self) -> None:
        """Forward maps to the center, +X to three quarters across, and -Y to the top."""
        model = EquirectangularCameraModel.from_image_size(width=400, height=200)
        pixels = model.project(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
        ).pixels
        np.testing.assert_allclose(
            pixels, [[200.0, 100.0], [300.0, 100.0], [200.0, 0.0]], atol=1e-9
        )

    def test_unified_with_zero_alpha_is_pinhole(
        self, camera_points: FloatArray
    ) -> None:
        """EUCM with alpha = 0 projects like the pinhole model."""
        unified = UnifiedCameraModel.create(
            fx=300.0, fy=300.0, cx=320.0, cy=240.0, alpha=0.0, beta=1.0
        )
        pinhole = PinholeCameraModel.create(fx=300.0, fy=300.0, cx=320.0, cy=240.0)
        np.testing.assert_allclose(
            unified.project(camera_points).pixels, pinhole.project(camera_points).pixels
        )

    def test_field_of_view_formula(self) -> None:
        """Distortion matches atan(2r·tan(ω/2)) / ω written out."""
        model = FieldOfViewCameraModel.create(fx=1.0, fy=1.0, cx=0.0, cy=0.0, omega=0.8)
        distorted = model.distort(np.array([[0.009, 0.0], [0.011, 0.0]]))
        expected = [
            math.atan(2.0 * radius * math.tan(0.4)) / 0.8 for radius in (0.009, 0.011)
        ]
        np.testing.assert_allclose(distorted[:, 0], expected, rtol=1e-15)


class TestParameters:
    def test_names_and_matrix(self, camera_models: dict[str, CameraModel]) -> None:
        """Parameters are accessible by name and form the intrinsic matrix."""
        model = camera_models["radial_tangential"]
        assert model.parameter_names()[:6] == ("fx", "fy", "cx", "cy", "skew", "k1")
        assert float(model.parameter("k1")) == -0.1
        np.testing.assert_allclose(
            model.matrix, [[500.0, 0.0, 320.0], [0.0, 480.0, 240.0], [0.0, 0.0, 1.0]]
        )
        with pytest.raises(KeyError):
            _ = model.parameter("omega")

    def test_parameters_are_read_only(
        self, camera_models: dict[str, CameraModel]
    ) -> None:
        """Stored parameters cannot be modified in place."""
        with pytest.raises(ValueError, match="read-only"):
            camera_models["pinhole"].parameters[0] = 1.0

    @pytest.mark.parametrize(
        ("parameters", "message"),
        [
            (np.zeros(4), "shape"),
            (np.array([0.0, 1.0, 0.0, 0.0, 0.0]), "positive"),
            (np.array([np.nan, 1.0, 0.0, 0.0, 0.0]), "finite"),
        ],
    )
    def test_rejects_invalid_parameters(
        self, parameters: FloatArray, message: str
    ) -> None:
        """Wrong lengths, non-positive focal lengths, and non-finite values are rejected."""
        with pytest.raises(ValueError, match=message):
            _ = PinholeCameraModel(parameters=parameters)

    def test_rejects_out_of_range_model_parameters(self) -> None:
        """Model parameters outside their domain are rejected."""
        with pytest.raises(ValueError, match="omega"):
            _ = FieldOfViewCameraModel.create(fx=1.0, fy=1.0, cx=0.0, cy=0.0, omega=4.0)
        with pytest.raises(ValueError, match="alpha"):
            _ = UnifiedCameraModel.create(
                fx=1.0, fy=1.0, cx=0.0, cy=0.0, alpha=1.5, beta=1.0
            )

    def test_parameter_validity_matches_the_constructor(self) -> None:
        """parameter_validity flags, per camera, exactly what the constructor rejects."""
        parameters = np.array(
            [
                [1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0],
                [1.0, 1.0, 0.0, 0.0, 0.0, 1.5, 1.0],
                [1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0],
                [np.inf, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0],
            ]
        )
        validity = UnifiedCameraModel.parameter_validity(parameters)
        np.testing.assert_array_equal(validity, [True, False, False, False, False])
        _ = UnifiedCameraModel(parameters=parameters[:1])
        for index in range(1, len(parameters)):
            with pytest.raises(ValueError, match="Invalid parameters"):
                _ = UnifiedCameraModel(parameters=parameters[index : index + 1])
        with pytest.raises(ValueError, match="shape"):
            _ = UnifiedCameraModel.parameter_validity(np.zeros(5))

    def test_scale_and_translate(self) -> None:
        """Scaling multiplies the linear parameters and translating shifts the principal point."""
        model = PinholeCameraModel.create(
            fx=100.0, fy=200.0, cx=50.0, cy=60.0, skew=2.0
        )
        scaled = model.scale(0.5, 2.0).translate(1.0, -1.0)
        np.testing.assert_allclose(scaled.parameters, [50.0, 400.0, 26.0, 119.0, 1.0])
        with pytest.raises(ValueError, match="positive"):
            _ = model.scale(0.0, 1.0)


class TestOpenCV:
    @pytest.mark.parametrize("count", [4, 5, 8, 12, 14])
    def test_from_opencv_coefficient_lengths(self, count: int) -> None:
        """Every OpenCV coefficient length fills the stored coefficients in order."""
        coefficients = np.arange(1, count + 1) * 1e-3
        if count == 14:
            coefficients[12:] = 0.0
        matrix = np.array([[500.0, 0.0, 320.0], [0.0, 480.0, 240.0], [0.0, 0.0, 1.0]])
        model = RadialTangentialCameraModel.from_opencv(matrix, coefficients)
        stored = min(count, 12)
        np.testing.assert_allclose(
            model.opencv_distortion_coefficients[:stored], coefficients[:stored]
        )
        np.testing.assert_allclose(model.matrix, matrix)

    def test_from_opencv_rejects_tilt_and_bad_matrix(self) -> None:
        """Tilt coefficients and matrices that are not intrinsic matrices are rejected."""
        matrix = np.eye(3)
        with pytest.raises(ValueError, match="tilt"):
            _ = RadialTangentialCameraModel.from_opencv(
                matrix, np.concatenate([np.zeros(12), [0.1, 0.0]])
            )
        bad = np.eye(3)
        bad[1, 0] = 1.0
        with pytest.raises(ValueError, match="intrinsic matrix"):
            _ = KannalaBrandtCameraModel.from_opencv(bad, np.zeros(4))
