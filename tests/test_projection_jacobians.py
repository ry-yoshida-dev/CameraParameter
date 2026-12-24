"""Tests for the derivatives of projections."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from rotation import RotationMatrix

from camera_parameter import (
    CameraModel,
    CoordinateHandedness,
    FieldOfViewCameraModel,
    KannalaBrandtCameraModel,
    PixelOrigin,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)

_STEP = 1e-6


def _point_differences(model: CameraModel, points: FloatArray) -> FloatArray:
    """Return central differences of ``project`` with respect to the points, (M, 2, 3)."""
    columns: list[FloatArray] = []
    for axis in range(3):
        offset = np.zeros(3)
        offset[axis] = _STEP
        plus = model.project(points + offset).pixels
        minus = model.project(points - offset).pixels
        columns.append((plus - minus) / (2.0 * _STEP))
    return np.stack(columns, axis=-1)


def _parameter_differences(model: CameraModel, points: FloatArray) -> FloatArray:
    """Return central differences of ``project`` with respect to the parameters, (M, 2, P)."""
    columns: list[FloatArray] = []
    count = len(model.parameter_names())
    for index in range(count):
        offset = np.zeros(count)
        offset[index] = _STEP
        plus = model.with_parameters(model.parameters + offset).project(points).pixels
        minus = model.with_parameters(model.parameters - offset).project(points).pixels
        columns.append((plus - minus) / (2.0 * _STEP))
    return np.stack(columns, axis=-1)


class TestCameraModel:
    def test_matches_differences_of_project(
        self, camera_model: CameraModel, camera_points: FloatArray
    ) -> None:
        """Derivatives agree with central differences of the projection itself."""
        jacobians = camera_model.jacobians(camera_points)
        assert jacobians.points.shape == (50, 2, 3)
        assert jacobians.parameters.shape == (
            50,
            2,
            len(camera_model.parameter_names()),
        )
        assert np.all(jacobians.is_valid)
        np.testing.assert_allclose(
            jacobians.points,
            _point_differences(camera_model, camera_points),
            rtol=1e-5,
            atol=1e-4,
        )
        np.testing.assert_allclose(
            jacobians.parameters,
            _parameter_differences(camera_model, camera_points),
            rtol=1e-5,
            atol=1e-4,
        )

    def test_batch_models_broadcast(
        self, camera_model: CameraModel, camera_points: FloatArray
    ) -> None:
        """A model with leading shape (2,) differentiates shared points for both cameras."""
        doubled = camera_model.with_parameters(np.stack([camera_model.parameters] * 2))
        single = camera_model.jacobians(camera_points)
        batch = doubled.jacobians(camera_points)
        assert batch.points.shape == (2, 50, 2, 3)
        np.testing.assert_allclose(batch.points[1:], single.points[np.newaxis])
        np.testing.assert_allclose(batch.parameters[:1], single.parameters[np.newaxis])

    def test_parameter_at_its_bound_is_differenced_on_one_side(
        self, camera_points: FloatArray
    ) -> None:
        """Omega = 0 lies on the bound of its range and is still differentiated."""
        model = FieldOfViewCameraModel.create(
            fx=300.0, fy=300.0, cx=320.0, cy=240.0, omega=0.0
        )
        jacobians = model.jacobians(camera_points)
        assert np.all(jacobians.is_valid)
        offset = np.zeros(len(model.parameter_names()))
        offset[-1] = _STEP
        forward = (
            model.with_parameters(model.parameters + offset)
            .project(camera_points)
            .pixels
            - model.project(camera_points).pixels
        ) / _STEP
        np.testing.assert_allclose(jacobians.parameters[..., -1], forward, atol=1e-3)

    def test_points_behind_a_pinhole_are_invalid(
        self, camera_models: dict[str, CameraModel]
    ) -> None:
        """A pinhole has no derivatives at points behind its plane."""
        jacobians = camera_models["pinhole"].jacobians(
            [[0.1, 0.2, 1.0], [0.1, 0.2, -1.0]]
        )
        np.testing.assert_array_equal(jacobians.is_valid, [True, False])

    @pytest.mark.parametrize("step", [0.0, -1e-6, float("nan")])
    def test_rejects_invalid_step(
        self, camera_models: dict[str, CameraModel], step: float
    ) -> None:
        with pytest.raises(ValueError, match="relative step"):
            _ = camera_models["pinhole"].jacobians([[0.0, 0.0, 1.0]], step)


class TestCameraParameter:
    def test_world_derivatives_match_differences(self) -> None:
        """Derivatives with respect to world points include the camera's rotation."""
        camera = SingleCameraParameter(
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
        points = np.random.default_rng(1).uniform(-1.0, 1.0, (20, 3))
        jacobians = camera.jacobians(points)
        assert np.all(jacobians.is_valid)
        columns: list[FloatArray] = []
        for axis in range(3):
            offset = np.zeros(3)
            offset[axis] = _STEP
            plus = camera.project(points + offset).pixels
            minus = camera.project(points - offset).pixels
            columns.append((plus - minus) / (2.0 * _STEP))
        np.testing.assert_allclose(
            jacobians.points, np.stack(columns, axis=-1), rtol=1e-5, atol=1e-4
        )
        np.testing.assert_allclose(
            jacobians.parameters,
            camera.intrinsic.jacobians(
                camera.extrinsic.transform_points(points)
            ).parameters,
        )
