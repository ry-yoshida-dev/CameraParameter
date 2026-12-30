"""Tests for the domains where camera models are invertible."""

from __future__ import annotations

import math

import numpy as np
import pytest
from array_type import FloatArray

from camera_parameter import (
    CameraModel,
    DivisionCameraModel,
    EquirectangularCameraModel,
    KannalaBrandtCameraModel,
    RadialTangentialCameraModel,
    RadTanThinPrismFisheyeCameraModel,
    ThinPrismFisheyeCameraModel,
    UnifiedCameraModel,
)

_BASE = {"fx": 800.0, "fy": 800.0, "cx": 640.0, "cy": 360.0}


def _directions_at(angles_in_degrees: list[float]) -> FloatArray:
    """Return unit directions in the x-z plane at the given angles from +Z."""
    angles = np.radians(np.array(angles_in_degrees))
    return np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], axis=-1)


def _angles(directions: FloatArray) -> FloatArray:
    return np.degrees(np.arccos(np.clip(directions[..., 2], -1.0, 1.0)))


class TestUnified:
    @pytest.mark.parametrize("beta", [1.0, 1.7, 0.6])
    def test_fold_beyond_critical_angle(self, beta: float) -> None:
        """With α > 1/2 points past the fold are invalid and the rest round-trip."""
        alpha = 0.8
        model = UnifiedCameraModel.create(**_BASE, alpha=alpha, beta=beta)
        angles = np.linspace(1.0, 179.0, 357)
        directions = _directions_at(list(angles))
        projected = model.project(directions)
        # The normalized radius peaks where Z / d = (α - 1) / (2α - 1).
        radius = directions[:, 0] / (
            alpha * np.sqrt(beta * directions[:, 0] ** 2 + directions[:, 2] ** 2)
            + (1.0 - alpha) * directions[:, 2]
        )
        peak = int(np.argmax(radius))
        assert np.all(projected.is_valid[: peak - 1])
        assert not np.any(projected.is_valid[peak + 2 :])
        rays = model.unproject(projected.pixels[projected.is_valid])
        assert np.all(rays.is_valid)
        np.testing.assert_allclose(
            rays.directions, directions[projected.is_valid], atol=1e-9
        )

    def test_reported_angles(self) -> None:
        """130 to 170 degrees used to pass and unproject to the wrong side of the fold."""
        model = UnifiedCameraModel.create(**_BASE, alpha=0.8, beta=1.0)
        projected = model.project(_directions_at([60.0, 100.0, 130.0, 150.0, 170.0]))
        np.testing.assert_array_equal(
            projected.is_valid, [True, True, False, False, False]
        )

    def test_unprojection_stops_at_fold_radius(self) -> None:
        """Radii beyond β·(2α - 1)·r² = 1 have no ray."""
        model = UnifiedCameraModel.create(
            fx=1.0, fy=1.0, cx=0.0, cy=0.0, alpha=0.8, beta=1.0
        )
        limit = 1.0 / math.sqrt(0.6)
        rays = model.unproject([[0.999 * limit, 0.0], [1.001 * limit, 0.0]])
        np.testing.assert_array_equal(rays.is_valid, [True, False])


class TestDivision:
    def test_positive_coefficient_limits_unprojection(self) -> None:
        """For k > 0 the radii beyond k·r² = 1 repeat rays from inside and are invalid."""
        model = DivisionCameraModel.create(**_BASE, k=0.5)
        radii = np.array([0.5, 1.2, 1.414, 1.5, 3.0])
        pixels = np.stack([640.0 + 800.0 * radii, np.full(5, 360.0)], axis=-1)
        rays = model.unproject(pixels)
        np.testing.assert_array_equal(rays.is_valid, [True, True, True, False, False])
        back = model.project(rays.directions[rays.is_valid])
        np.testing.assert_allclose(back.pixels, pixels[rays.is_valid], atol=1e-8)

    def test_negative_coefficient_covers_rays_behind(self) -> None:
        """For k < 0 the model sees beyond 90 degrees and round-trips there exactly."""
        model = DivisionCameraModel.create(**_BASE, k=-0.3)
        directions = _directions_at([10.0, 80.0, 100.0, 140.0])
        projected = model.project(directions)
        assert np.all(projected.is_valid)
        rays = model.unproject(projected.pixels)
        assert np.all(rays.is_valid)
        np.testing.assert_allclose(rays.directions, directions, atol=1e-12)


class TestRadialFold:
    def test_kannala_brandt_maximum_angle(self) -> None:
        """θ - 0.2·θ³ stops increasing at θ = sqrt(1 / 0.6), about 74 degrees."""
        model = KannalaBrandtCameraModel.create(**_BASE, k1=-0.2)
        limit = math.degrees(math.sqrt(1.0 / 0.6))
        directions = _directions_at([60.0, limit - 0.01, limit + 0.01, 90.0, 130.0])
        projected = model.project(directions)
        np.testing.assert_array_equal(
            projected.is_valid, [True, True, False, False, False]
        )
        rays = model.unproject(projected.pixels)
        # Pixels of folded points are images of points inside the fold.
        assert np.all(rays.is_valid)
        assert np.all(_angles(rays.directions) < limit + 1e-9)
        np.testing.assert_allclose(
            rays.directions[:2], directions[:2], atol=1e-6, rtol=0.0
        )
        beyond = model.unproject([[640.0 + 800.0 * 1.01 * 0.861, 360.0]])
        assert not beyond.is_valid[0]

    def test_kannala_brandt_without_fold_reaches_pi(self) -> None:
        """An increasing polynomial is valid up to, but excluding, straight behind."""
        model = KannalaBrandtCameraModel.create(**_BASE, k1=0.01)
        projected = model.project(_directions_at([170.0, 179.9, 180.0]))
        np.testing.assert_array_equal(projected.is_valid, [True, True, False])

    def test_radial_tangential_fold(self) -> None:
        """r·(1 - 0.3·r²) stops increasing at r = 1 / sqrt(0.9)."""
        model = RadialTangentialCameraModel.create(**_BASE, k1=-0.3)
        limit = 1.0 / math.sqrt(0.9)
        radii = np.array([0.5, 1.0, limit - 1e-6, limit + 1e-6, 1.3, 2.0, 3.0])
        points = np.stack([radii, np.zeros(7), np.ones(7)], axis=-1)
        projected = model.project(points)
        np.testing.assert_array_equal(
            projected.is_valid, [True, True, True, False, False, False, False]
        )
        rays = model.unproject(projected.pixels[:3])
        np.testing.assert_allclose(
            rays.directions[:, 0] / rays.directions[:, 2], radii[:3], rtol=1e-6
        )

    def test_radial_tangential_denominator_pole(self) -> None:
        """The rational factor's pole bounds the domain even where the numerator grows."""
        model = RadialTangentialCameraModel.create(**_BASE, k1=0.5, k4=-1.0)
        projected = model.project([[0.9, 0.0, 1.0], [1.1, 0.0, 1.0]])
        np.testing.assert_array_equal(projected.is_valid, [True, False])

    @pytest.mark.parametrize("name", ["k4", "k5", "k6"])
    def test_unprojection_up_to_a_rounded_pole(self, name: str) -> None:
        """Pixels unproject whichever side of the pole its rounded radius lies on."""
        coefficients = -np.linspace(0.01, 1.0, 1000)
        model = RadialTangentialCameraModel.create(**_BASE, **{name: coefficients})
        points = np.array([[0.1, -0.2, 1.0], [0.6, 0.6, 1.0]])
        rays = model.unproject(model.project(points).pixels)
        assert np.all(rays.is_valid)
        np.testing.assert_allclose(
            rays.directions[..., :2] / rays.directions[..., 2:],
            np.broadcast_to(points[:, :2], (1000, 2, 2)),
            rtol=1e-9,
        )

    def test_panorama_includes_its_top_and_bottom_edges(self) -> None:
        """The poles project onto the image edges, whose pixels unproject to them."""
        height = np.arange(2, 2000)
        model = EquirectangularCameraModel.from_image_size(
            width=2 * height, height=height
        )
        poles = np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
        rays = model.unproject(model.project(poles).pixels)
        assert np.all(rays.is_valid)
        np.testing.assert_allclose(
            rays.directions, np.broadcast_to(poles, (1998, 2, 3)), atol=1e-12
        )

    @pytest.mark.parametrize(
        "model",
        [
            RadialTangentialCameraModel.create(**_BASE, k1=-0.3, p1=0.01, s1=0.01),
            ThinPrismFisheyeCameraModel.create(**_BASE, k1=-0.2, p2=0.01, sx1=0.01),
            RadTanThinPrismFisheyeCameraModel.create(
                **_BASE, k0=-0.2, p1=0.01, s2=0.01
            ),
        ],
        ids=["opencv", "thin_prism_fisheye", "rad_tan_thin_prism_fisheye"],
    )
    def test_two_dimensional_distortion_round_trips_inside_fold(
        self, model: CameraModel
    ) -> None:
        """Valid pixels unproject to points that project back to them."""
        u, v = np.meshgrid(np.linspace(0.0, 1280.0, 41), np.linspace(0.0, 720.0, 23))
        pixels = np.stack([u.ravel(), v.ravel()], axis=-1)
        rays = model.unproject(pixels)
        assert np.mean(rays.is_valid) > 0.5
        back = model.project(rays.directions[rays.is_valid])
        np.testing.assert_allclose(back.pixels, pixels[rays.is_valid], atol=1e-7)


class TestScaleInvariance:
    @pytest.mark.parametrize("scale", [1.0, 1e-15, 1e-17, 1e-300])
    def test_fisheye_axis(self, scale: float) -> None:
        """Tiny points project like their unit-scale copies."""
        model = KannalaBrandtCameraModel.create(**_BASE, k1=0.05)
        reference = model.project([[0.1, 0.0, 1.0]])
        projected = model.project([[0.1 * scale, 0.0, scale]])
        assert projected.is_valid[0]
        np.testing.assert_allclose(projected.pixels, reference.pixels, rtol=1e-15)

    def test_fisheye_on_axis(self) -> None:
        """Points on the axis project to the principal point, also at tiny scales."""
        model = KannalaBrandtCameraModel.create(**_BASE, k1=0.05)
        projected = model.project([[0.0, 0.0, 1e-300], [0.0, 0.0, -1.0]])
        np.testing.assert_array_equal(projected.is_valid, [True, False])
        np.testing.assert_allclose(projected.pixels[:1], [[640.0, 360.0]])

    @pytest.mark.parametrize("scale", [1.0, 1e-15, 1e-300])
    def test_equirectangular(self, scale: float) -> None:
        """Tiny points are valid; only the origin is not."""
        model = EquirectangularCameraModel.from_image_size(width=4096, height=2048)
        reference = model.project([[0.3, -0.2, 1.0]])
        projected = model.project([[0.3 * scale, -0.2 * scale, scale], [0.0, 0.0, 0.0]])
        np.testing.assert_array_equal(projected.is_valid, [True, False])
        np.testing.assert_allclose(projected.pixels[:1], reference.pixels[:1])


class TestIsolation:
    @pytest.mark.parametrize(
        "model",
        [
            RadialTangentialCameraModel.create(
                **_BASE, k1=-0.28, k2=0.07, p1=1e-4, p2=-2e-4, k3=-0.01
            ),
            KannalaBrandtCameraModel.create(
                **_BASE, k1=-0.01, k2=0.002, k3=-0.0005, k4=0.0001
            ),
            ThinPrismFisheyeCameraModel.create(**_BASE, k1=0.01, p1=1e-3, sx1=1e-3),
            RadTanThinPrismFisheyeCameraModel.create(
                **_BASE, k0=-0.01, p0=1e-4, s0=1e-4
            ),
        ],
        ids=["opencv", "kannala_brandt", "thin_prism_fisheye", "rad_tan"],
    )
    def test_wild_pixels_leave_others_unchanged(self, model: CameraModel) -> None:
        """Unsolvable pixels are invalid and change nothing about the other pixels."""
        u, v = np.meshgrid(np.arange(0.5, 1280.0, 16.0), np.arange(0.5, 720.0, 16.0))
        pixels = np.stack([u.ravel(), v.ravel()], axis=-1)
        wild = np.array([[1e5, 1e5], [np.nan, 0.0], [1e300, -1e300], [np.inf, 0.0]])
        alone = model.unproject(pixels)
        together = model.unproject(np.concatenate([pixels, wild]))
        np.testing.assert_array_equal(together.directions[:-4], alone.directions)
        np.testing.assert_array_equal(together.is_valid[:-4], alone.is_valid)
        assert np.all(alone.is_valid)
        assert not np.any(together.is_valid[-4:])

    def test_batched_cameras_are_independent(self) -> None:
        """Cameras of one batch with and without tangential terms solve independently."""
        radial = RadialTangentialCameraModel.create(**_BASE, k1=-0.2, k2=0.05)
        tangential = RadialTangentialCameraModel.create(
            **_BASE, k1=-0.2, k2=0.05, p1=0.01
        )
        batch = radial.with_parameters(
            np.stack([radial.parameters, tangential.parameters])
        )
        pixels = np.array([[100.0, 50.0], [640.0, 360.0], [1200.0, 700.0]])
        rays = batch.unproject(pixels)
        np.testing.assert_array_equal(
            rays.directions[:1], radial.unproject(pixels).directions[np.newaxis]
        )
        np.testing.assert_allclose(
            rays.directions[1:],
            tangential.unproject(pixels).directions[np.newaxis],
            atol=1e-15,
        )
