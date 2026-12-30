from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
import numpy.typing as npt
from array_type import FloatArray
from cartesian_axis import CoordinateHandedness
from handedness_rotation import HandednessMismatchError
from rotation import RotationMatrix, SpecialOrthogonalAlgebra

_ORTHOGONALITY_TOLERANCE = 1e-6


class Extrinsic(ABC):
    """
    Pose of a camera as the rigid transform from the world frame to the camera frame.

    A world point ``x_w`` has camera coordinates ``x_c = R @ x_w + t``, the
    convention of OpenCV and COLMAP. The rotation is a ``handedness_rotation``
    rotation in any representation, whose tag is the handedness shared by the world
    and camera frames. Operations that change the rotation keep its representation.
    """

    translation: FloatArray
    """Translation t with shape (..., 3)."""

    @property
    @abstractmethod
    def rotation_matrix(self) -> FloatArray:
        """Return the rotation matrix R with shape (..., 3, 3)."""

    @property
    @abstractmethod
    def coordinate_handedness(self) -> CoordinateHandedness:
        """Return the handedness shared by the world and camera frames."""

    @abstractmethod
    def _with_pose(
        self,
        rotation_matrix: FloatArray,
        coordinate_handedness: CoordinateHandedness,
        translation: FloatArray,
    ) -> Self:
        """Return a copy with the given pose, keeping the rotation's representation."""

    def __post_init__(self) -> None:
        """Validate the translation and store a read-only float64 copy of it."""
        translation = np.array(self.translation, dtype=np.float64, copy=True)
        expected = (*self.rotation_matrix.shape[:-2], 3)
        if translation.shape != expected:
            raise ValueError(
                f"Invalid translation: must have shape {expected}, got shape {translation.shape}."
            )
        if not np.all(np.isfinite(translation)):
            raise ValueError("Invalid translation: must be finite.")
        translation.setflags(write=False)
        object.__setattr__(self, "translation", translation)

    @property
    def is_right_handed(self) -> bool:
        """Return whether the world and camera frames are right-handed."""
        return self.coordinate_handedness.is_right_handed

    @property
    def is_left_handed(self) -> bool:
        """Return whether the world and camera frames are left-handed."""
        return self.coordinate_handedness.is_left_handed

    @property
    def matrix(self) -> FloatArray:
        """Return the world-to-camera matrix ``[[R, t], [0, 1]]`` with shape (..., 4, 4)."""
        return self._homogeneous(self.rotation_matrix, self.translation)

    @property
    def matrix_3x4(self) -> FloatArray:
        """Return the world-to-camera matrix ``[R | t]`` with shape (..., 3, 4)."""
        return np.concatenate(
            [self.rotation_matrix, self.translation[..., np.newaxis]], axis=-1
        )

    @property
    def camera_center(self) -> FloatArray:
        """Return the camera position in the world, ``-R.T @ t``, with shape (..., 3)."""
        return -self._apply_matrices(
            self.camera_to_world_rotation_matrix, self.translation
        )

    @property
    def camera_to_world_rotation_matrix(self) -> FloatArray:
        """Return ``R.T``, whose columns are the camera axes in the world, with shape (..., 3, 3)."""
        return np.swapaxes(self.rotation_matrix, -1, -2)

    @property
    def camera_to_world_matrix(self) -> FloatArray:
        """Return the camera-to-world matrix ``[[R.T, C], [0, 1]]`` with shape (..., 4, 4)."""
        return self._homogeneous(
            self.camera_to_world_rotation_matrix, self.camera_center
        )

    def transform_points(self, points: npt.ArrayLike) -> FloatArray:
        """
        Transform world points into the camera frame.

        Parameters
        ----------
        points : array_like
            World points with shape (..., M, 3), whose leading shape broadcasts with
            the extrinsic's.

        Returns
        -------
        FloatArray
            Camera points with shape (..., M, 3).

        Raises
        ------
        ValueError
            If ``points`` does not have shape (..., M, 3).
        """
        array = self._as_points(points)
        rotated = array @ np.swapaxes(self.rotation_matrix, -1, -2)
        return rotated + self.translation[..., np.newaxis, :]

    def transform_points_to_world(self, points: npt.ArrayLike) -> FloatArray:
        """
        Transform camera points into the world frame.

        Parameters
        ----------
        points : array_like
            Camera points with shape (..., M, 3).

        Returns
        -------
        FloatArray
            World points with shape (..., M, 3).

        Raises
        ------
        ValueError
            If ``points`` does not have shape (..., M, 3).
        """
        array = self._as_points(points)
        return (array - self.translation[..., np.newaxis, :]) @ self.rotation_matrix

    def change_basis(
        self,
        world_basis: npt.ArrayLike | None = None,
        camera_basis: npt.ArrayLike | None = None,
    ) -> Self:
        """
        Express the pose in other axes of the world and camera frames.

        New coordinates are ``B @ x`` for the old coordinates ``x``, so the pose
        becomes ``R' = B_c @ R @ B_w.T`` and ``t' = B_c @ t``. Both bases are
        orthogonal; a basis with determinant -1 reflects its frame, which flips the
        handedness, so both must have the same determinant. For example,
        ``camera_basis = diag(1, -1, -1)`` turns OpenCV camera axes (+Y down,
        +Z forward) into OpenGL ones (+Y up, -Z forward).

        Parameters
        ----------
        world_basis : array_like or None, default None
            Change of world axes with shape (3, 3), or (..., 3, 3) matching the
            leading shape. ``None`` keeps the world axes.
        camera_basis : array_like or None, default None
            Change of camera axes, as for ``world_basis``.

        Raises
        ------
        ValueError
            If a basis is not orthogonal, or the determinants differ in sign.
        """
        world = self._as_basis(world_basis)
        camera = self._as_basis(camera_basis)
        world_reflects = SpecialOrthogonalAlgebra.determinants(world) < 0.0
        camera_reflects = SpecialOrthogonalAlgebra.determinants(camera) < 0.0
        if np.any(np.not_equal(world_reflects, camera_reflects)):
            raise ValueError(
                "Invalid bases: the world and camera bases must both keep or both flip handedness."
            )
        if not np.any(world_reflects):
            handedness = self.coordinate_handedness
        elif np.all(world_reflects):
            handedness = self._opposite_handedness()
        else:
            raise ValueError(
                "Invalid bases: every camera must keep or flip handedness alike."
            )
        rotation = camera @ self.rotation_matrix @ np.swapaxes(world, -1, -2)
        translation = self._apply_matrices(camera, self.translation)
        return self._with_pose(rotation, handedness, translation)

    def transform_world(
        self,
        rotation_matrix: npt.ArrayLike,
        translation: npt.ArrayLike,
        scale: float = 1.0,
    ) -> Self:
        """
        Return the pose after moving the world by a similarity transform.

        World points become ``x' = scale * Q @ x + d``, such as when normalizing a
        scene, and camera coordinates scale along so the projection is unchanged:
        ``R' = R @ Q.T`` and ``t' = scale * t - R' @ d``.

        Parameters
        ----------
        rotation_matrix : array_like
            Rotation Q with shape (3, 3).
        translation : array_like
            Translation d with shape (3,).
        scale : float, default 1.0
            Positive scale factor.

        Raises
        ------
        ValueError
            If Q is not a rotation, d does not have shape (3,), or scale is not positive.
        """
        rotation = RotationMatrix(
            value=np.asarray(rotation_matrix, dtype=np.float64)
        ).value
        offset = np.asarray(translation, dtype=np.float64)
        if offset.shape != (3,):
            raise ValueError(
                f"Invalid translation: must have shape (3,), got shape {offset.shape}."
            )
        if not scale > 0.0:
            raise ValueError(f"Invalid scale: must be positive, got {scale}.")
        new_rotation = self.rotation_matrix @ rotation.T
        new_translation = scale * self.translation - new_rotation @ offset
        return self._with_pose(
            new_rotation, self.coordinate_handedness, new_translation
        )

    def relative_to(self, other: Extrinsic) -> Self:
        """
        Return the transform from the camera frame of ``other`` to this camera frame.

        Parameters
        ----------
        other : Extrinsic
            Pose with the same handedness: a single pose, or a batch as long as this one.

        Raises
        ------
        HandednessMismatchError
            If ``other`` has a different handedness.
        """
        if other.coordinate_handedness is not self.coordinate_handedness:
            raise HandednessMismatchError(
                expected=self.coordinate_handedness, actual=other.coordinate_handedness
            )
        rotation = self.rotation_matrix @ np.swapaxes(other.rotation_matrix, -1, -2)
        translation = self.translation - self._apply_matrices(
            rotation, other.translation
        )
        return self._with_pose(
            rotation, self.coordinate_handedness, np.asarray(translation)
        )

    def _opposite_handedness(self) -> CoordinateHandedness:
        match self.coordinate_handedness:
            case CoordinateHandedness.RIGHT:
                return CoordinateHandedness.LEFT
            case CoordinateHandedness.LEFT:
                return CoordinateHandedness.RIGHT

    def _as_basis(self, basis: npt.ArrayLike | None) -> FloatArray:
        if basis is None:
            return np.eye(3, dtype=np.float64)
        array = np.asarray(basis, dtype=np.float64)
        if array.ndim < 2 or array.shape[-2:] != (3, 3):
            raise ValueError(
                f"Invalid basis: must have shape (..., 3, 3), got shape {array.shape}."
            )
        self._require_orthogonal(array)
        return array

    @staticmethod
    def _require_orthogonal(matrix: FloatArray) -> None:
        identity = np.eye(3, dtype=np.float64)
        if not np.allclose(
            np.swapaxes(matrix, -1, -2) @ matrix,
            identity,
            atol=_ORTHOGONALITY_TOLERANCE,
        ):
            raise ValueError("Invalid matrix: must be orthogonal.")

    @staticmethod
    def _apply_matrices(matrices: FloatArray, vectors: FloatArray) -> FloatArray:
        """Return ``matrices @ vectors`` for vectors of shape (..., 3), broadcasting."""
        return (matrices @ vectors[..., np.newaxis])[..., 0]

    @staticmethod
    def _as_points(points: npt.ArrayLike) -> FloatArray:
        array = np.asarray(points, dtype=np.float64)
        if array.ndim < 2 or array.shape[-1] != 3:
            raise ValueError(
                f"Invalid points: must have shape (..., M, 3), got shape {array.shape}."
            )
        return array

    @staticmethod
    def _homogeneous(rotation: FloatArray, translation: FloatArray) -> FloatArray:
        matrix = np.zeros((*rotation.shape[:-2], 4, 4), dtype=np.float64)
        matrix[..., :3, :3] = rotation
        matrix[..., :3, 3] = translation
        matrix[..., 3, 3] = 1.0
        return matrix

    @staticmethod
    def _split_matrix(matrix: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """
        Split matrices of shape (..., 4, 4) or (..., 3, 4) into rotations and translations.

        Raises
        ------
        ValueError
            If the shape is invalid or the bottom row of a 4x4 matrix is not (0, 0, 0, 1).
        """
        array = np.asarray(matrix, dtype=np.float64)
        if array.ndim < 2 or array.shape[-2:] not in ((4, 4), (3, 4)):
            raise ValueError(
                f"Invalid matrix: must have shape (..., 4, 4) or (..., 3, 4), got shape {array.shape}."
            )
        if array.shape[-2] == 4 and not np.allclose(
            array[..., 3, :], [0.0, 0.0, 0.0, 1.0]
        ):
            raise ValueError("Invalid matrix: the bottom row must be (0, 0, 0, 1).")
        return array[..., :3, :3], array[..., :3, 3]
