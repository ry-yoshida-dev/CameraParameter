from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Self, overload, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray, IntegerArray
from cartesian_axis import Axis, CoordinateHandedness
from handedness_rotation import BatchHandedRotation, HandednessMismatchError
from rotation import BatchRotation, RotationMatrices, SingleRotation

from ..extrinsic import Extrinsic
from .single import SingleExtrinsic


@dataclass(frozen=True, eq=False)
class BatchExtrinsic[S: SingleRotation](Extrinsic):
    """
    Poses of N cameras sharing one handedness.

    Every operation is vectorized over the cameras. Indexing with an integer returns
    a ``SingleExtrinsic``, and with a slice or an array a batch.

    Parameters
    ----------
    rotation : BatchHandedRotation
        World-to-camera rotations in any batch representation.
    translation : FloatArray
        World-to-camera translations with shape (N, 3).

    Raises
    ------
    ValueError
        If the translations do not have shape (N, 3) or are not finite.
    """

    rotation: BatchHandedRotation[S]
    translation: FloatArray

    @classmethod
    def from_extrinsics[T: SingleRotation, O: SingleRotation](
        cls,
        extrinsics: Sequence[SingleExtrinsic[O]],
        representation: type[BatchRotation[T]],
        coordinate_handedness: CoordinateHandedness,
    ) -> BatchExtrinsic[T]:
        """
        Gather single poses into a batch.

        Parameters
        ----------
        extrinsics : Sequence[SingleExtrinsic]
            Poses to gather, possibly empty.
        representation : type[BatchRotation]
            Representation of the rotations, such as ``rotation.RotationMatrices``.
        coordinate_handedness : CoordinateHandedness
            Handedness of the result, which every pose must have.

        Raises
        ------
        HandednessMismatchError
            If a pose has a different handedness.
        """
        for extrinsic in extrinsics:
            if extrinsic.coordinate_handedness is not coordinate_handedness:
                raise HandednessMismatchError(
                    expected=coordinate_handedness,
                    actual=extrinsic.coordinate_handedness,
                )
        rotation = BatchHandedRotation.from_rotations(
            representation,
            [extrinsic.rotation for extrinsic in extrinsics],
            coordinate_handedness,
        )
        translation = np.array(
            [extrinsic.translation for extrinsic in extrinsics], dtype=np.float64
        )
        return BatchExtrinsic(rotation=rotation, translation=translation.reshape(-1, 3))

    @classmethod
    def from_matrices[T: SingleRotation](
        cls,
        matrices: npt.ArrayLike,
        representation: type[BatchRotation[T]],
        coordinate_handedness: CoordinateHandedness,
    ) -> BatchExtrinsic[T]:
        """
        Create poses from world-to-camera matrices.

        Parameters
        ----------
        matrices : array_like
            Matrices with shape (N, 4, 4) or (N, 3, 4).
        representation : type[BatchRotation]
            Representation of the rotations.
        coordinate_handedness : CoordinateHandedness
            Handedness of the frames.

        Raises
        ------
        ValueError
            If the shape is invalid or a rotation part is not a rotation.
        """
        rotations, translations = cls._split_matrix(matrices)
        return BatchExtrinsic(
            rotation=BatchHandedRotation(
                rotations=representation.from_rotation(
                    RotationMatrices(value=rotations)
                ),
                coordinate_handedness=coordinate_handedness,
            ),
            translation=translations,
        )

    @classmethod
    def from_camera_to_world_matrices[T: SingleRotation](
        cls,
        matrices: npt.ArrayLike,
        representation: type[BatchRotation[T]],
        coordinate_handedness: CoordinateHandedness,
    ) -> BatchExtrinsic[T]:
        """
        Create poses from camera-to-world matrices.

        Parameters
        ----------
        matrices : array_like
            Matrices ``[[R_cw, C], [0, 1]]`` with shape (N, 4, 4) or (N, 3, 4).
        representation : type[BatchRotation]
            Representation of the rotations.
        coordinate_handedness : CoordinateHandedness
            Handedness of the frames.

        Raises
        ------
        ValueError
            If the shape is invalid or a rotation part is not a rotation.
        """
        rotations, centers = cls._split_matrix(matrices)
        camera_to_world = BatchHandedRotation(
            rotations=representation.from_rotation(RotationMatrices(value=rotations)),
            coordinate_handedness=coordinate_handedness,
        )
        world_to_camera = camera_to_world.inverse
        return BatchExtrinsic(
            rotation=world_to_camera, translation=-world_to_camera.apply(centers)
        )

    @property
    @override
    def rotation_matrix(self) -> FloatArray:
        """Return the rotation matrices with shape (N, 3, 3)."""
        return self.rotation.rotation_matrix

    @property
    @override
    def coordinate_handedness(self) -> CoordinateHandedness:
        """Return the handedness shared by the world and camera frames."""
        return self.rotation.coordinate_handedness

    def __len__(self) -> int:
        """Return the number of cameras."""
        return len(self.rotation)

    @overload
    def __getitem__(self, index: int | np.integer) -> SingleExtrinsic[S]: ...

    @overload
    def __getitem__(self, index: slice | IntegerArray | BoolArray) -> Self: ...

    def __getitem__(
        self, index: int | np.integer | slice | IntegerArray | BoolArray
    ) -> SingleExtrinsic[S] | Self:
        """Return one pose for an integer, and a batch for a slice or an array."""
        if isinstance(index, slice | np.ndarray):
            return replace(
                self, rotation=self.rotation[index], translation=self.translation[index]
            )
        return SingleExtrinsic(
            rotation=self.rotation[index], translation=self.translation[index, ...]
        )

    def __iter__(self) -> Iterator[SingleExtrinsic[S]]:
        """Iterate over the cameras one by one."""
        for index in range(len(self)):
            yield self[index]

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
        corrections = RotationMatrices.from_approximate_matrices_by_svd(
            np.swapaxes(base.rotation_matrix, -1, -2) @ rotation_matrix
        )
        rotation = base @ BatchHandedRotation(
            rotations=corrections, coordinate_handedness=coordinate_handedness
        )
        return replace(
            self,
            rotation=rotation,
            translation=np.broadcast_to(translation, self.translation.shape),
        )
