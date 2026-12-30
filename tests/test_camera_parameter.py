"""Tests for SingleCameraParameter and BatchCameraParameter."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from rotation import Quaternions, RotationMatrices, RotationMatrix

from camera_parameter import (
    BatchCameraParameter,
    CoordinateHandedness,
    KannalaBrandtCameraModel,
    PinholeCameraModel,
    PixelOrigin,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)

RIGHT = CoordinateHandedness.RIGHT


def _camera(seed: int = 0) -> SingleCameraParameter[PinholeCameraModel, RotationMatrix]:
    generator = np.random.default_rng(seed)
    eye = generator.normal(size=3) * 5.0
    return SingleCameraParameter(
        intrinsic=SingleIntrinsic(
            camera_model=PinholeCameraModel.create(
                fx=500.0 + seed, fy=490.0, cx=320.0, cy=240.0, skew=0.5
            ),
            image_size=np.array([640, 480]),
            pixel_origin=PixelOrigin.CENTER,
        ),
        extrinsic=SingleExtrinsic.look_at(
            eye, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], RotationMatrix, RIGHT
        ),
    )


@pytest.fixture
def world_points() -> FloatArray:
    return np.random.default_rng(3).uniform(-1.0, 1.0, (20, 3))


class TestProjection:
    def test_projection_matrix_matches_project(self, world_points: FloatArray) -> None:
        """For the pinhole model, K [R | t] projects like project."""
        camera = _camera()
        homogeneous = (
            np.concatenate([world_points, np.ones((len(world_points), 1))], axis=1)
            @ camera.projection_matrix.T
        )
        np.testing.assert_allclose(
            homogeneous[:, :2] / homogeneous[:, 2:], camera.project(world_points).pixels
        )
        np.testing.assert_allclose(homogeneous[:, 2], camera.depths(world_points))

    def test_unproject_reaches_the_points(self, world_points: FloatArray) -> None:
        """World rays through the projected pixels pass through the points."""
        camera = _camera()
        rays = camera.unproject(camera.project(world_points).pixels)
        np.testing.assert_allclose(
            rays.origins, np.broadcast_to(camera.extrinsic.camera_center, (20, 3))
        )
        offsets = world_points - rays.origins
        np.testing.assert_allclose(
            offsets / np.linalg.norm(offsets, axis=1, keepdims=True),
            rays.directions,
            atol=1e-9,
        )

    def test_transform_world_keeps_projections(self, world_points: FloatArray) -> None:
        """Moving the world and the camera together does not change the pixels."""
        camera = _camera()
        rotation = RotationMatrix.random(np.random.default_rng(4)).value
        offset = np.array([1.0, 2.0, 3.0])
        moved = camera.transform_world(rotation, offset, scale=3.0)
        np.testing.assert_allclose(
            moved.project(3.0 * world_points @ rotation.T + offset).pixels,
            camera.project(world_points).pixels,
            atol=1e-9,
        )

    def test_resize_scales_pixels(self, world_points: FloatArray) -> None:
        """Halving the image halves corner-origin pixel coordinates."""
        camera = _camera().with_pixel_origin(PixelOrigin.CORNER)
        np.testing.assert_allclose(
            camera.resize((320, 240)).project(world_points).pixels,
            camera.project(world_points).pixels / 2.0,
        )

    def test_rejects_mismatched_parts(self) -> None:
        """Intrinsics and extrinsics of different numbers of cameras cannot pair."""
        two = BatchCameraParameter.from_cameras(
            [_camera(0), _camera(1)], RotationMatrices
        )
        three = BatchCameraParameter.from_cameras(
            [_camera(seed) for seed in range(3)], RotationMatrices
        )
        with pytest.raises(ValueError, match="leading shape"):
            _ = BatchCameraParameter(intrinsic=two.intrinsic, extrinsic=three.extrinsic)


class TestProjectionMatrix:
    def test_decomposition_recovers_parameters(self) -> None:
        """A scaled, negated projection matrix decomposes into the original camera."""
        camera = _camera()
        restored = SingleCameraParameter.from_projection_matrix(
            -2.5 * camera.projection_matrix,
            (640, 480),
            PixelOrigin.CENTER,
            RotationMatrix,
            RIGHT,
        )
        np.testing.assert_allclose(
            restored.intrinsic.matrix, camera.intrinsic.matrix, atol=1e-9
        )
        np.testing.assert_allclose(
            restored.extrinsic.matrix, camera.extrinsic.matrix, atol=1e-9
        )

    def test_batch_decomposition(self) -> None:
        """Projection matrices of a batch decompose camera by camera."""
        cameras = [_camera(seed) for seed in range(3)]
        batch = BatchCameraParameter.from_cameras(cameras, RotationMatrices)
        restored = BatchCameraParameter.from_projection_matrices(
            batch.projection_matrix, (640, 480), PixelOrigin.CENTER, Quaternions, RIGHT
        )
        np.testing.assert_allclose(
            restored.extrinsic.matrix, batch.extrinsic.matrix, atol=1e-9
        )
        np.testing.assert_allclose(
            restored.intrinsic.matrix, batch.intrinsic.matrix, atol=1e-9
        )

    @pytest.mark.parametrize("scale", [1e-9, -1e-6, 1e6])
    def test_decomposition_ignores_the_scale(self, scale: float) -> None:
        """The scale of a projection matrix is arbitrary, however small."""
        camera = _camera()
        restored = SingleCameraParameter.from_projection_matrix(
            scale * camera.projection_matrix,
            (640, 480),
            PixelOrigin.CENTER,
            RotationMatrix,
            RIGHT,
        )
        np.testing.assert_allclose(
            restored.projection_matrix, camera.projection_matrix, atol=1e-9
        )

    def test_rejects_singular_matrix(self) -> None:
        """A singular 3x3 block cannot be decomposed."""
        with pytest.raises(ValueError, match="singular"):
            _ = SingleCameraParameter.from_projection_matrix(
                np.zeros((3, 4)), (640, 480), PixelOrigin.CENTER, RotationMatrix, RIGHT
            )


class TestBatch:
    def test_shared_and_paired_points(self, world_points: FloatArray) -> None:
        """Shared points project into every camera; paired points into their own."""
        cameras = [_camera(seed) for seed in range(3)]
        batch = BatchCameraParameter.from_cameras(cameras, RotationMatrices)
        shared = batch.project(world_points)
        assert shared.pixels.shape == (3, 20, 2)
        for index, camera in enumerate(cameras):
            np.testing.assert_allclose(
                shared.pixels[index, ...],
                camera.project(world_points).pixels,
                atol=1e-9,
            )
        paired = batch.project(np.stack([world_points] * 3))
        np.testing.assert_allclose(paired.pixels, shared.pixels)

    def test_empty_batch(self, world_points: FloatArray) -> None:
        """An empty selection of cameras projects and differentiates to empty arrays."""
        batch = BatchCameraParameter.from_cameras([_camera()], RotationMatrices)[:0]
        assert batch.project(world_points).pixels.shape == (0, 20, 2)
        jacobians = batch.jacobians(world_points)
        assert jacobians.points.shape == (0, 20, 2, 3)
        assert jacobians.rotation.shape == (0, 20, 2, 3)

    def test_index_and_iterate(self) -> None:
        """Indexing returns single cameras and sub-batches."""
        batch = BatchCameraParameter.from_cameras(
            [_camera(seed) for seed in range(3)], RotationMatrices
        )
        assert len(batch) == 3
        assert isinstance(batch[0], SingleCameraParameter)
        assert len(batch[np.array([0, 2])]) == 2
        np.testing.assert_allclose(
            batch[2].projection_matrix, _camera(2).projection_matrix, atol=1e-9
        )
        assert sum(1 for _ in batch) == 3

    def test_fisheye_cameras(self) -> None:
        """Batches work for any camera model."""
        camera = _camera()
        fisheye = SingleCameraParameter(
            intrinsic=camera.intrinsic.with_camera_model(
                KannalaBrandtCameraModel.create(
                    fx=300.0, fy=300.0, cx=320.0, cy=240.0, k1=0.01
                )
            ),
            extrinsic=camera.extrinsic,
        )
        batch = BatchCameraParameter.from_cameras([fisheye, fisheye], RotationMatrices)
        rays = batch.unproject([[100.0, 100.0]])
        np.testing.assert_allclose(rays.directions[0, ...], rays.directions[1, ...])
