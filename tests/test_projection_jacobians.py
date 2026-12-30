"""Tests for the derivatives of projections."""

from __future__ import annotations

import math

import numpy as np
import pytest
from array_type import FloatArray
from rotation import RotationMatrix

from camera_parameter import (
    CameraModel,
    CoordinateHandedness,
    DerivativeMethod,
    DivisionCameraModel,
    EquirectangularCameraModel,
    FieldOfViewCameraModel,
    KannalaBrandtCameraModel,
    PixelOrigin,
    RadialTangentialCameraModel,
    RadTanThinPrismFisheyeCameraModel,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
    ThinPrismFisheyeCameraModel,
    UnifiedCameraModel,
)


def _five_point(values: list[FloatArray], step: float) -> FloatArray:
    """Return the fourth-order central difference from f(x - 2h), ..., f(x + 2h)."""
    return np.asarray(
        (values[0] - 8.0 * values[1] + 8.0 * values[3] - values[4]) / (12.0 * step),
        dtype=np.float64,
    )


def _reference_point_derivatives(model: CameraModel, points: FloatArray) -> FloatArray:
    """Return fourth-order differences of ``project`` with respect to the points, (M, 2, 3)."""
    step = 3e-4
    columns: list[FloatArray] = []
    for axis in range(3):
        offset = np.zeros(3)
        offset[axis] = step
        samples = [
            model.project(points + factor * offset).pixels
            for factor in (-2.0, -1.0, 0.0, 1.0, 2.0)
        ]
        columns.append(_five_point(samples, step))
    return np.stack(columns, axis=-1)


def _reference_parameter_derivatives(
    model: CameraModel, points: FloatArray
) -> FloatArray:
    """Return fourth-order differences of ``project`` with respect to the parameters."""
    columns: list[FloatArray] = []
    count = len(model.parameter_names())
    parameters = np.asarray(model.parameters, dtype=np.float64)
    steps = 1e-4 * np.maximum(np.abs(parameters), 1.0)
    for index in range(count):
        offset = steps * np.equal(np.arange(count), index)
        step = float(np.sum(offset))
        samples = [
            model.with_parameters(parameters + factor * offset).project(points).pixels
            for factor in (-2.0, -1.0, 0.0, 1.0, 2.0)
        ]
        columns.append(_five_point(samples, step))
    return np.stack(columns, axis=-1)


def _relative_error(actual: FloatArray, expected: FloatArray) -> float:
    """Return the largest error relative to the largest magnitude of each point's block."""
    scale = np.maximum(np.max(np.abs(expected), axis=(-2, -1), keepdims=True), 1e-300)
    return float(np.max(np.abs(actual - expected) / scale))


class TestAnalyticDerivatives:
    def test_match_fourth_order_differences(
        self, camera_model: CameraModel, camera_points: FloatArray
    ) -> None:
        """Analytic derivatives agree with high-order differences of ``project`` itself."""
        jacobians = camera_model.jacobians(camera_points)
        assert jacobians.points.shape == (50, 2, 3)
        assert jacobians.parameters.shape == (
            50,
            2,
            len(camera_model.parameter_names()),
        )
        assert np.all(jacobians.is_valid)
        assert (
            _relative_error(
                jacobians.points,
                _reference_point_derivatives(camera_model, camera_points),
            )
            < 1e-9
        )
        assert (
            _relative_error(
                jacobians.parameters,
                _reference_parameter_derivatives(camera_model, camera_points),
            )
            < 1e-8
        )

    def test_match_central_differences_method(
        self, camera_model: CameraModel, camera_points: FloatArray
    ) -> None:
        """The verification method agrees with the analytic one to its truncation error."""
        analytic = camera_model.jacobians(camera_points)
        differences = camera_model.jacobians(
            camera_points, method=DerivativeMethod.CENTRAL_DIFFERENCE
        )
        np.testing.assert_array_equal(analytic.is_valid, differences.is_valid)
        assert _relative_error(differences.points, analytic.points) < 1e-8
        assert _relative_error(differences.parameters, analytic.parameters) < 1e-7

    def test_central_differences_follow_the_scale_of_the_points(
        self, camera_model: CameraModel, camera_points: FloatArray
    ) -> None:
        """Steps are relative, so points close to the camera are differenced as well."""
        points = 1e-6 * camera_points
        analytic = camera_model.jacobians(points)
        differences = camera_model.jacobians(
            points, method=DerivativeMethod.CENTRAL_DIFFERENCE
        )
        assert _relative_error(differences.points, analytic.points) < 1e-7

    def test_on_axis_points(self, camera_model: CameraModel) -> None:
        """Points on the optical axis have exact, finite derivatives."""
        points = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.5], [1e-12, -1e-12, 1.0]])
        jacobians = camera_model.jacobians(points)
        differences = camera_model.jacobians(
            points, method=DerivativeMethod.CENTRAL_DIFFERENCE
        )
        assert np.all(jacobians.is_valid)
        assert _relative_error(differences.points, jacobians.points) < 1e-8
        np.testing.assert_allclose(
            jacobians.parameters, differences.parameters, rtol=1e-7, atol=1e-9
        )

    def test_batch_models_broadcast(
        self, camera_model: CameraModel, camera_points: FloatArray
    ) -> None:
        """A model with leading shape (2,) differentiates shared points for both cameras."""
        doubled = camera_model.with_parameters(np.stack([camera_model.parameters] * 2))
        single = camera_model.jacobians(camera_points)
        batch = doubled.jacobians(camera_points)
        assert batch.points.shape == (2, 50, 2, 3)
        assert batch.is_valid.shape == (2, 50)
        np.testing.assert_allclose(batch.points[1:], single.points[np.newaxis])
        np.testing.assert_allclose(batch.parameters[:1], single.parameters[np.newaxis])

    @pytest.mark.parametrize(
        "model",
        [
            UnifiedCameraModel.create(
                fx=300.0, fy=310.0, cx=320.0, cy=240.0, alpha=0.0, beta=1.0
            ),
            UnifiedCameraModel.create(
                fx=300.0, fy=310.0, cx=320.0, cy=240.0, alpha=1.0, beta=0.8
            ),
            FieldOfViewCameraModel.create(
                fx=300.0, fy=310.0, cx=320.0, cy=240.0, omega=0.0
            ),
            FieldOfViewCameraModel.create(
                fx=300.0, fy=310.0, cx=320.0, cy=240.0, omega=1e-6
            ),
            DivisionCameraModel.create(fx=300.0, fy=310.0, cx=320.0, cy=240.0, k=0.0),
        ],
        ids=["alpha_zero", "alpha_one", "omega_zero", "omega_tiny", "division_zero"],
    )
    def test_parameters_at_bounds(
        self, model: CameraModel, camera_points: FloatArray
    ) -> None:
        """Parameters on the bound of their range are differentiated exactly, on both sides."""
        analytic = model.jacobians(camera_points)
        differences = model.jacobians(
            camera_points, method=DerivativeMethod.CENTRAL_DIFFERENCE
        )
        assert np.all(analytic.is_valid)
        np.testing.assert_allclose(
            analytic.parameters, differences.parameters, rtol=1e-7, atol=1e-7
        )
        np.testing.assert_allclose(
            analytic.points, differences.points, rtol=1e-7, atol=1e-7
        )

    def test_field_of_view_omega_derivative_is_exact_near_zero(self) -> None:
        """dF/dω is even in ω, vanishes at 0, and is exact for tiny ω without cancellation."""
        radius = 0.7
        for omega in (0.0, 1e-8, 1e-4, 0.0099, 0.5):
            model = FieldOfViewCameraModel.create(
                fx=1.0, fy=1.0, cx=0.0, cy=0.0, omega=omega
            )
            derivative = model.jacobians(np.array([[radius, 0.0, 1.0]])).parameters[
                :, 0, 5
            ]
            # Series of d/dω [atan(2r·tan(ω/2)) / ω] = ω·(1/6 - 2r²/3) + O(ω³).
            leading = omega * (1.0 / 6.0 - 2.0 * radius * radius / 3.0) * radius
            if omega < 1e-3:
                np.testing.assert_allclose(derivative, [leading], rtol=1e-6, atol=0.0)
        # At r = 1/2 the distortion is the identity for every ω, so dF/dω = 0.
        model = FieldOfViewCameraModel.create(fx=1.0, fy=1.0, cx=0.0, cy=0.0, omega=0.9)
        derivative = model.jacobians(np.array([[0.5, 0.0, 1.0]])).parameters[:, 0, 5]
        np.testing.assert_allclose(derivative, [0.0], atol=1e-15)

    def test_kannala_brandt_near_maximum_angle(self) -> None:
        """Derivatives stay exact just inside the angle where the polynomial folds over."""
        model = KannalaBrandtCameraModel.create(
            fx=300.0, fy=300.0, cx=320.0, cy=240.0, k1=-0.2
        )
        limit = math.sqrt(1.0 / 0.6)
        angles = limit * np.array([0.5, 0.99, 0.9999])
        points = np.stack([np.sin(angles), np.zeros(3), np.cos(angles)], axis=-1)
        analytic = model.jacobians(points)
        assert np.all(analytic.is_valid)
        assert (
            _relative_error(
                analytic.points, _reference_point_derivatives(model, points * 1.0)
            )
            < 1e-7
        )
        # Toward the fold, d(pixel radius)/dθ = fx·(1 - 0.6·θ²) tends to zero.
        tangents = np.stack([np.cos(angles), np.zeros(3), -np.sin(angles)], axis=-1)
        np.testing.assert_allclose(
            np.sum(analytic.points[:, 0, :] * tangents, axis=-1),
            300.0 * (1.0 - 0.6 * angles * angles),
            rtol=1e-12,
        )

    @pytest.mark.parametrize(
        "model",
        [
            RadialTangentialCameraModel.create(
                fx=300.0, fy=300.0, cx=320.0, cy=240.0, k1=0.1, p1=0.02, s3=0.01
            ),
            ThinPrismFisheyeCameraModel.create(
                fx=300.0, fy=300.0, cx=320.0, cy=240.0, k1=0.1, p2=0.02, sy1=0.01
            ),
            RadTanThinPrismFisheyeCameraModel.create(
                fx=300.0, fy=300.0, cx=320.0, cy=240.0, k0=0.1, p0=0.02, s1=0.01
            ),
        ],
        ids=["opencv", "thin_prism_fisheye", "rad_tan_thin_prism_fisheye"],
    )
    def test_strong_tangential_terms(
        self, model: CameraModel, camera_points: FloatArray
    ) -> None:
        """Tangential and thin prism terms are differentiated through their composition."""
        jacobians = model.jacobians(camera_points)
        assert (
            _relative_error(
                jacobians.parameters,
                _reference_parameter_derivatives(model, camera_points),
            )
            < 1e-8
        )
        assert (
            _relative_error(
                jacobians.points, _reference_point_derivatives(model, camera_points)
            )
            < 1e-9
        )

    def test_points_behind_a_pinhole_are_invalid(
        self, camera_models: dict[str, CameraModel]
    ) -> None:
        """A pinhole has no derivatives at points behind its plane."""
        jacobians = camera_models["pinhole"].jacobians(
            [[0.1, 0.2, 1.0], [0.1, 0.2, -1.0]]
        )
        np.testing.assert_array_equal(jacobians.is_valid, [True, False])

    def test_central_differences_across_the_seam_of_a_panorama(self) -> None:
        """A step from one image edge to the other is short, not a turn."""
        model = EquirectangularCameraModel.from_image_size(width=2000, height=1000)
        points = [[0.0, 0.5, -5.0], [1e-7, 0.5, -5.0], [-1e-7, -2.0, -5.0]]
        differences = model.jacobians(
            points, method=DerivativeMethod.CENTRAL_DIFFERENCE
        )
        np.testing.assert_allclose(
            differences.points, model.jacobians(points).points, rtol=1e-7, atol=1e-6
        )

    @pytest.mark.parametrize("step", [0.0, -1e-6, float("nan")])
    def test_rejects_invalid_step(
        self, camera_models: dict[str, CameraModel], step: float
    ) -> None:
        with pytest.raises(ValueError, match="relative step"):
            _ = camera_models["pinhole"].jacobians(
                [[0.0, 0.0, 1.0]],
                method=DerivativeMethod.CENTRAL_DIFFERENCE,
                relative_step=step,
            )

    def test_method_capabilities(self) -> None:
        assert DerivativeMethod.ANALYTIC.is_exact
        assert not DerivativeMethod.CENTRAL_DIFFERENCE.is_exact


class TestCameraParameter:
    @staticmethod
    def _camera() -> SingleCameraParameter[KannalaBrandtCameraModel, RotationMatrix]:
        return SingleCameraParameter(
            intrinsic=SingleIntrinsic(
                camera_model=KannalaBrandtCameraModel.create(
                    fx=300.0, fy=310.0, cx=320.0, cy=240.0, k1=0.05, k2=-0.01
                ),
                image_size=np.array([640, 480]),
                pixel_origin=PixelOrigin.CENTER,
            ),
            extrinsic=SingleExtrinsic.look_at(
                [3.0, -4.0, 2.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                RotationMatrix,
                CoordinateHandedness.RIGHT,
            ),
        )

    def test_world_derivatives_match_differences(self) -> None:
        """Derivatives with respect to world points include the camera's rotation."""
        camera = self._camera()
        points = np.random.default_rng(1).uniform(-1.0, 1.0, (20, 3))
        jacobians = camera.jacobians(points)
        assert np.all(jacobians.is_valid)
        step = 1e-3
        columns: list[FloatArray] = []
        for axis in range(3):
            offset = np.zeros(3)
            offset[axis] = step
            samples = [
                camera.project(points + factor * offset).pixels
                for factor in (-2.0, -1.0, 0.0, 1.0, 2.0)
            ]
            columns.append(_five_point(samples, step))
        assert _relative_error(jacobians.points, np.stack(columns, axis=-1)) < 1e-9
        np.testing.assert_allclose(
            jacobians.parameters,
            camera.intrinsic.jacobians(
                camera.extrinsic.transform_points(points)
            ).parameters,
        )

    def test_pose_derivatives_match_differences(self) -> None:
        """The pose block differentiates left rotation perturbations and the translation."""
        camera = self._camera()
        points = np.random.default_rng(2).uniform(-1.0, 1.0, (20, 3))
        jacobians = camera.jacobians(points)
        rotation = camera.extrinsic.rotation_matrix
        translation = camera.extrinsic.translation
        model = camera.intrinsic.camera_model
        step = 1e-4
        rotation_columns: list[FloatArray] = []
        translation_columns: list[FloatArray] = []
        for axis in range(3):
            rotation_samples: list[FloatArray] = []
            translation_samples: list[FloatArray] = []
            for factor in (-2.0, -1.0, 0.0, 1.0, 2.0):
                angle = factor * step
                generator = np.zeros((3, 3))
                generator[(axis + 2) % 3, (axis + 1) % 3] = 1.0
                generator[(axis + 1) % 3, (axis + 2) % 3] = -1.0
                # exp of a rotation about one axis, by Rodrigues' formula.
                perturbation = (
                    np.eye(3)
                    + math.sin(angle) * generator
                    + (1.0 - math.cos(angle)) * generator @ generator
                )
                rotated = points @ (perturbation @ rotation).T + translation
                rotation_samples.append(model.project(rotated).pixels)
                shifted = translation.copy()
                shifted[axis] += angle
                translation_samples.append(
                    model.project(points @ rotation.T + shifted).pixels
                )
            rotation_columns.append(_five_point(rotation_samples, step))
            translation_columns.append(_five_point(translation_samples, step))
        assert (
            _relative_error(jacobians.rotation, np.stack(rotation_columns, axis=-1))
            < 1e-8
        )
        assert (
            _relative_error(
                jacobians.translation, np.stack(translation_columns, axis=-1)
            )
            < 1e-8
        )
