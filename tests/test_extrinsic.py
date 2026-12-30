"""Tests for SingleExtrinsic and BatchExtrinsic."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from handedness_rotation import HandednessMismatchError, SingleHandedRotation
from rotation import (
    Quaternion,
    QuaternionFormat,
    Quaternions,
    RotationMatrices,
    RotationMatrix,
)

from camera_parameter import BatchExtrinsic, CoordinateHandedness, SingleExtrinsic

RIGHT = CoordinateHandedness.RIGHT
LEFT = CoordinateHandedness.LEFT
OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0])


def _random_extrinsic(
    seed: int = 0, handedness: CoordinateHandedness = RIGHT
) -> SingleExtrinsic[Quaternion]:
    generator = np.random.default_rng(seed)
    return SingleExtrinsic(
        rotation=SingleHandedRotation(
            rotation=Quaternion.random(generator, format=QuaternionFormat.XYZW),
            coordinate_handedness=handedness,
        ),
        translation=generator.normal(size=3),
    )


@pytest.fixture
def world_points() -> FloatArray:
    return np.random.default_rng(1).normal(size=(10, 3))


class TestMatrices:
    def test_matrix_center_and_inverse(self) -> None:
        """The 4x4 matrices invert each other and the center maps to the camera origin."""
        extrinsic = _random_extrinsic()
        np.testing.assert_allclose(
            extrinsic.matrix @ extrinsic.camera_to_world_matrix, np.eye(4), atol=1e-12
        )
        np.testing.assert_allclose(
            extrinsic.transform_points([extrinsic.camera_center]),
            [[0.0, 0.0, 0.0]],
            atol=1e-12,
        )
        np.testing.assert_allclose(extrinsic.matrix_3x4, extrinsic.matrix[:3])

    def test_transform_round_trip(self, world_points: FloatArray) -> None:
        """Points moved into the camera frame and back are unchanged."""
        extrinsic = _random_extrinsic()
        camera = extrinsic.transform_points(world_points)
        np.testing.assert_allclose(
            extrinsic.transform_points_to_world(camera), world_points, atol=1e-12
        )

    def test_from_matrix_keeps_values(self) -> None:
        """A matrix converted to a pose and back is unchanged, in any representation."""
        extrinsic = _random_extrinsic()
        restored = SingleExtrinsic.from_matrix(extrinsic.matrix, Quaternion, RIGHT)
        np.testing.assert_allclose(restored.matrix, extrinsic.matrix, atol=1e-12)
        from_three_by_four = SingleExtrinsic.from_matrix(
            extrinsic.matrix_3x4, RotationMatrix, RIGHT
        )
        np.testing.assert_allclose(
            from_three_by_four.matrix, extrinsic.matrix, atol=1e-12
        )
        with pytest.raises(ValueError, match="bottom row"):
            _ = SingleExtrinsic.from_matrix(np.ones((4, 4)), RotationMatrix, RIGHT)

    def test_from_camera_to_world_matrix(self) -> None:
        """A camera-to-world matrix gives the inverse world-to-camera matrix."""
        extrinsic = _random_extrinsic()
        restored = SingleExtrinsic.from_camera_to_world_matrix(
            extrinsic.camera_to_world_matrix, RotationMatrix, RIGHT
        )
        np.testing.assert_allclose(restored.matrix, extrinsic.matrix, atol=1e-12)

    def test_rejects_invalid_translation(self) -> None:
        """Translations must have shape (3,) and be finite."""
        rotation = SingleHandedRotation.identity(RotationMatrix, RIGHT)
        with pytest.raises(ValueError, match="shape"):
            _ = SingleExtrinsic(rotation=rotation, translation=np.zeros(2))
        with pytest.raises(ValueError, match="finite"):
            _ = SingleExtrinsic(
                rotation=rotation, translation=np.array([np.inf, 0.0, 0.0])
            )


class TestLookAt:
    def test_target_lies_on_the_viewing_axis(self) -> None:
        """The target is straight ahead and the up direction points to the image top."""
        extrinsic = SingleExtrinsic.look_at(
            [1.0, -4.0, 2.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0], RotationMatrix, RIGHT
        )
        camera = extrinsic.transform_points([[0.0, 0.0, 0.5], [0.0, 0.0, 3.0]])
        np.testing.assert_allclose(camera[0, :2], [0.0, 0.0], atol=1e-12)
        assert camera[0, 2] > 0.0
        assert camera[1, 1] < camera[0, 1]
        np.testing.assert_allclose(
            extrinsic.camera_center, [1.0, -4.0, 2.0], atol=1e-12
        )

    def test_rejects_degenerate_input(self) -> None:
        """An up direction along the view, or a target at the eye, is rejected."""
        with pytest.raises(ValueError, match="parallel"):
            _ = SingleExtrinsic.look_at(
                [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], RotationMatrix, RIGHT
            )
        with pytest.raises(ValueError, match="differ"):
            _ = SingleExtrinsic.look_at(
                [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], RotationMatrix, RIGHT
            )


class TestChangeBasis:
    def test_camera_basis_to_opengl(self, world_points: FloatArray) -> None:
        """OpenCV to OpenGL camera axes negates camera y and z and keeps the handedness."""
        extrinsic = _random_extrinsic()
        converted = extrinsic.change_basis(camera_basis=OPENCV_TO_OPENGL)
        assert converted.coordinate_handedness is RIGHT
        assert isinstance(converted.rotation.rotation, Quaternion)
        assert converted.rotation.rotation.format is QuaternionFormat.XYZW
        np.testing.assert_allclose(
            converted.transform_points(world_points),
            extrinsic.transform_points(world_points) @ OPENCV_TO_OPENGL,
            atol=1e-12,
        )

    def test_reflections_flip_handedness(self, world_points: FloatArray) -> None:
        """Reflecting both frames tags the pose with the opposite handedness."""
        extrinsic = _random_extrinsic()
        reflection = np.diag([1.0, 1.0, -1.0])
        converted = extrinsic.change_basis(
            world_basis=reflection, camera_basis=reflection
        )
        assert converted.coordinate_handedness is LEFT
        np.testing.assert_allclose(
            converted.transform_points(world_points @ reflection),
            extrinsic.transform_points(world_points) @ reflection,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            converted.rotation_matrix,
            reflection @ extrinsic.rotation_matrix @ reflection,
            atol=1e-12,
        )

    def test_rejects_mismatched_determinants(self) -> None:
        """Reflecting only one frame cannot be a rotation."""
        with pytest.raises(ValueError, match="both"):
            _ = _random_extrinsic().change_basis(camera_basis=np.diag([1.0, 1.0, -1.0]))
        with pytest.raises(ValueError, match="orthogonal"):
            _ = _random_extrinsic().change_basis(world_basis=np.ones((3, 3)))


class TestWorldTransforms:
    def test_transform_world_keeps_camera_directions(
        self, world_points: FloatArray
    ) -> None:
        """After a similarity transform of the world, camera coordinates only scale."""
        extrinsic = _random_extrinsic()
        rotation = RotationMatrix.random(np.random.default_rng(5)).value
        offset = np.array([0.5, -1.0, 2.0])
        moved = extrinsic.transform_world(rotation, offset, scale=2.0)
        new_points = 2.0 * world_points @ rotation.T + offset
        np.testing.assert_allclose(
            moved.transform_points(new_points),
            2.0 * extrinsic.transform_points(world_points),
            atol=1e-12,
        )
        with pytest.raises(ValueError, match="positive"):
            _ = extrinsic.transform_world(rotation, offset, scale=0.0)

    def test_relative_to(self, world_points: FloatArray) -> None:
        """The relative pose maps camera points of other to camera points of self."""
        first = _random_extrinsic(0)
        second = _random_extrinsic(1)
        relative = second.relative_to(first)
        np.testing.assert_allclose(
            relative.transform_points(first.transform_points(world_points)),
            second.transform_points(world_points),
            atol=1e-12,
        )
        with pytest.raises(HandednessMismatchError):
            _ = second.relative_to(_random_extrinsic(2, LEFT))


class TestBatch:
    def test_gather_index_and_vectorize(self, world_points: FloatArray) -> None:
        """Single poses gather into a batch whose operations match each pose."""
        singles = [_random_extrinsic(seed) for seed in range(3)]
        batch = BatchExtrinsic.from_extrinsics(singles, RotationMatrices, RIGHT)
        assert len(batch) == 3
        camera = batch.transform_points(world_points)
        assert camera.shape == (3, 10, 3)
        for index, single in enumerate(singles):
            np.testing.assert_allclose(
                camera[index, ...], single.transform_points(world_points), atol=1e-12
            )
            np.testing.assert_allclose(batch[index].matrix, single.matrix, atol=1e-12)
        assert len(batch[1:]) == 2
        assert [pose.coordinate_handedness for pose in batch] == [RIGHT] * 3

    def test_matrices_round_trip(self) -> None:
        """World-to-camera and camera-to-world matrices round-trip for a batch."""
        batch = BatchExtrinsic.from_extrinsics(
            [_random_extrinsic(seed) for seed in range(3)], Quaternions, RIGHT
        )
        np.testing.assert_allclose(
            BatchExtrinsic.from_matrices(batch.matrix, RotationMatrices, RIGHT).matrix,
            batch.matrix,
            atol=1e-12,
        )
        restored = BatchExtrinsic.from_camera_to_world_matrices(
            batch.camera_to_world_matrix, Quaternions, RIGHT
        )
        np.testing.assert_allclose(restored.matrix, batch.matrix, atol=1e-12)

    def test_change_basis_with_one_basis_per_pose(
        self, world_points: FloatArray
    ) -> None:
        """Each pose takes its own basis, alone or with a basis shared by all."""
        batch = BatchExtrinsic.from_extrinsics(
            [_random_extrinsic(seed) for seed in range(2)], Quaternions, RIGHT
        )
        bases = np.stack([OPENCV_TO_OPENGL, np.eye(3)])
        world = np.diag([-1.0, -1.0, 1.0])
        expected = batch.transform_points(world_points) @ bases
        np.testing.assert_allclose(
            batch.change_basis(camera_basis=bases).transform_points(world_points),
            expected,
            atol=1e-12,
        )
        converted = batch.change_basis(world_basis=world, camera_basis=bases)
        np.testing.assert_allclose(
            converted.transform_points(world_points @ world), expected, atol=1e-12
        )
        with pytest.raises(ValueError, match="both"):
            _ = batch.change_basis(camera_basis=-bases)

    def test_batch_change_basis_and_handedness(self) -> None:
        """A batch reflects every pose and rejects poses of another handedness."""
        batch = BatchExtrinsic.from_extrinsics(
            [_random_extrinsic(seed) for seed in range(2)], Quaternions, RIGHT
        )
        reflection = np.diag([-1.0, 1.0, 1.0])
        converted = batch.change_basis(world_basis=reflection, camera_basis=reflection)
        assert converted.coordinate_handedness is LEFT
        np.testing.assert_allclose(
            converted[1].rotation_matrix,
            reflection @ batch[1].rotation_matrix @ reflection,
            atol=1e-12,
        )
        with pytest.raises(HandednessMismatchError):
            _ = BatchExtrinsic.from_extrinsics(
                [_random_extrinsic(0), _random_extrinsic(1, LEFT)], Quaternions, RIGHT
            )
