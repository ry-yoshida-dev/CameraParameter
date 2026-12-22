from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Self, override

import numpy as np
import numpy.typing as npt
from array_type import FloatArray
from cartesian_axis import Axis, CoordinateHandedness
from handedness_rotation import SingleHandedRotation
from rotation import RotationMatrix, SingleRotation

from ..extrinsic import Extrinsic


@dataclass(frozen=True, eq=False)
class SingleExtrinsic[S: SingleRotation](Extrinsic):
    """
    Pose of one camera: world-to-camera rotation and translation.

    Parameters
    ----------
    rotation : SingleHandedRotation
        World-to-camera rotation R in any representation, such as a COLMAP
        quaternion ``rotation.Quaternion(value=qvec, format=QuaternionFormat.WXYZ)``.
    translation : FloatArray
        World-to-camera translation t with shape (3,).

    Raises
    ------
    ValueError
        If the translation does not have shape (3,) or is not finite.

    Examples
    --------
    >>> from rotation import Quaternion, QuaternionFormat
    >>> extrinsic = SingleExtrinsic(
    ...     rotation=SingleHandedRotation(
    ...         rotation=Quaternion(
    ...             value=np.array([1.0, 0.0, 0.0, 0.0]), format=QuaternionFormat.WXYZ
    ...         ),
    ...         coordinate_handedness=CoordinateHandedness.RIGHT,
    ...     ),
    ...     translation=np.array([0.0, 0.0, 2.0]),
    ... )
    >>> float(extrinsic.camera_center[2])
    -2.0
    """

    rotation: SingleHandedRotation[S]
    translation: FloatArray

    @classmethod
    def identity[T: SingleRotation](
        cls, representation: type[T], coordinate_handedness: CoordinateHandedness
    ) -> SingleExtrinsic[T]:
        """
        Create the pose whose camera frame equals the world frame.

        Parameters
        ----------
        representation : type[SingleRotation]
            Representation of the rotation, such as ``rotation.RotationMatrix``.
        coordinate_handedness : CoordinateHandedness
            Handedness of the frames.
        """
        return SingleExtrinsic(
            rotation=SingleHandedRotation.identity(
                representation, coordinate_handedness
            ),
            translation=np.zeros(3, dtype=np.float64),
        )

    @classmethod
    def from_matrix[T: SingleRotation](
        cls,
        matrix: npt.ArrayLike,
        representation: type[T],
        coordinate_handedness: CoordinateHandedness,
    ) -> SingleExtrinsic[T]:
        """
        Create the pose from a world-to-camera matrix.

        Parameters
        ----------
        matrix : array_like
            Matrix ``[[R, t], [0, 1]]`` with shape (4, 4), or ``[R | t]`` with shape (3, 4).
        representation : type[SingleRotation]
            Representation of the rotation.
        coordinate_handedness : CoordinateHandedness
            Handedness of the frames.

        Raises
        ------
        ValueError
            If the shape is invalid or R is not a rotation.
        """
        rotation, translation = cls._split_matrix(matrix)
        return SingleExtrinsic(
            rotation=SingleHandedRotation(
                rotation=representation.from_rotation(RotationMatrix(value=rotation)),
                coordinate_handedness=coordinate_handedness,
            ),
            translation=translation,
        )

    @classmethod
    def from_camera_to_world[T: SingleRotation](
        cls, rotation: SingleHandedRotation[T], camera_center: npt.ArrayLike
    ) -> SingleExtrinsic[T]:
        """
        Create the pose from the camera's orientation and position in the world.

        Parameters
        ----------
        rotation : SingleHandedRotation
            Camera-to-world rotation, whose matrix columns are the camera axes in the world.
        camera_center : array_like
            Camera position in the world with shape (3,).

        Raises
        ------
        ValueError
            If the position does not have shape (3,).
        """
        center = np.asarray(camera_center, dtype=np.float64)
        if center.shape != (3,):
            raise ValueError(
                f"Invalid camera center: must have shape (3,), got shape {center.shape}."
            )
        world_to_camera = rotation.inverse
        return SingleExtrinsic(
            rotation=world_to_camera, translation=-world_to_camera.apply(center)
        )

    @classmethod
    def from_camera_to_world_matrix[T: SingleRotation](
        cls,
        matrix: npt.ArrayLike,
        representation: type[T],
        coordinate_handedness: CoordinateHandedness,
    ) -> SingleExtrinsic[T]:
        """
        Create the pose from a camera-to-world matrix, such as a NeRF ``transform_matrix``.

        Convert the camera axes first with ``change_basis`` when they differ from the
        convention of the camera model (+Z viewing direction, +Y down).

        Parameters
        ----------
        matrix : array_like
            Matrix ``[[R_cw, C], [0, 1]]`` with shape (4, 4), or (3, 4).
        representation : type[SingleRotation]
            Representation of the rotation.
        coordinate_handedness : CoordinateHandedness
            Handedness of the frames.

        Raises
        ------
        ValueError
            If the shape is invalid or R_cw is not a rotation.
        """
        rotation, center = cls._split_matrix(matrix)
        camera_to_world = SingleHandedRotation(
            rotation=representation.from_rotation(RotationMatrix(value=rotation)),
            coordinate_handedness=coordinate_handedness,
        )
        return cls.from_camera_to_world(camera_to_world, center)

    @classmethod
    def look_at[T: SingleRotation](
        cls,
        eye: npt.ArrayLike,
        target: npt.ArrayLike,
        up: npt.ArrayLike,
        representation: type[T],
        coordinate_handedness: CoordinateHandedness,
    ) -> SingleExtrinsic[T]:
        """
        Create the pose of a camera at ``eye`` looking at ``target``.

        The camera's +Z points from ``eye`` to ``target``, +Y points opposite to the
        component of ``up`` across the viewing direction, and +X is ``Y × Z``, which is
        the image's right in right-handed frames. These are the camera axes of the
        camera models; convert them with ``change_basis`` for other conventions.

        Parameters
        ----------
        eye : array_like
            Camera position with shape (3,).
        target : array_like
            Point to look at with shape (3,).
        up : array_like
            Up direction of the world with shape (3,), not parallel to the view.
        representation : type[SingleRotation]
            Representation of the rotation.
        coordinate_handedness : CoordinateHandedness
            Handedness of the frames.

        Raises
        ------
        ValueError
            If ``eye`` equals ``target`` or ``up`` is parallel to the viewing direction.
        """
        eye_array = np.asarray(eye, dtype=np.float64)
        forward = np.asarray(target, dtype=np.float64) - eye_array
        up_array = np.asarray(up, dtype=np.float64)
        forward_norm = float(np.linalg.norm(forward))
        if forward_norm == 0.0:
            raise ValueError("Invalid target: must differ from the eye.")
        forward = forward / forward_norm
        down = -(up_array - float(up_array @ forward) * forward)
        down_norm = float(np.linalg.norm(down))
        if down_norm <= 1e-12 * max(float(np.linalg.norm(up_array)), 1.0):
            raise ValueError(
                "Invalid up: must not be parallel to the viewing direction."
            )
        down = down / down_norm
        right = np.cross(down, forward)
        world_to_camera = RotationMatrix(value=np.stack([right, down, forward]))
        rotation = SingleHandedRotation(
            rotation=representation.from_rotation(world_to_camera),
            coordinate_handedness=coordinate_handedness,
        )
        return SingleExtrinsic(
            rotation=rotation, translation=-rotation.apply(eye_array)
        )

    @property
    @override
    def rotation_matrix(self) -> FloatArray:
        """Return the rotation matrix R with shape (3, 3)."""
        return self.rotation.rotation_matrix

    @property
    @override
    def coordinate_handedness(self) -> CoordinateHandedness:
        """Return the handedness shared by the world and camera frames."""
        return self.rotation.coordinate_handedness

    @override
    def _with_pose(
        self,
        rotation_matrix: FloatArray,
        coordinate_handedness: CoordinateHandedness,
        translation: FloatArray,
    ) -> Self:
        base = self.rotation
        if coordinate_handedness is not base.coordinate_handedness:
            base = base.to_opposite_handedness(Axis.Z)
        corrections = RotationMatrix.from_approximate_matrix_by_svd(
            base.rotation_matrix.T @ rotation_matrix
        )
        rotation = base @ SingleHandedRotation(
            rotation=corrections, coordinate_handedness=coordinate_handedness
        )
        return replace(self, rotation=rotation, translation=translation)
