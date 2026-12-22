from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import overload

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, IntegerArray
from cartesian_axis import CoordinateHandedness
from handedness_rotation import BatchHandedRotation
from rotation import BatchRotation, RotationMatrices, SingleRotation

from ..camera_model import CameraModel
from ..camera_models import PinholeCameraModel
from ..camera_parameter import CameraParameter
from ..extrinsics import BatchExtrinsic
from ..intrinsics import BatchIntrinsic
from ..pixel_origin import PixelOrigin
from .single import SingleCameraParameter


class BatchCameraParameter[M: CameraModel, S: SingleRotation](
    CameraParameter[BatchIntrinsic[M], BatchExtrinsic[S]]
):
    """
    Full parameters of N cameras, such as the views of a 3D reconstruction.

    Every operation is vectorized; projecting points of shape (M, 3) projects them
    into every camera, and points of shape (N, M, 3) pair with the cameras. Indexing
    with an integer returns a ``SingleCameraParameter``, and with a slice or an array
    a batch.
    """

    @classmethod
    def from_cameras[N: CameraModel, T: SingleRotation, O: SingleRotation](
        cls,
        cameras: Sequence[SingleCameraParameter[N, O]],
        representation: type[BatchRotation[T]],
    ) -> BatchCameraParameter[N, T]:
        """
        Gather single cameras into a batch.

        Parameters
        ----------
        cameras : Sequence[SingleCameraParameter]
            At least one camera; all share the camera model type, pixel origin, and
            handedness.
        representation : type[BatchRotation]
            Representation of the rotations.

        Raises
        ------
        ValueError
            If the sequence is empty or the cameras are inconsistent.
        """
        if len(cameras) == 0:
            raise ValueError("Invalid cameras: need at least one.")
        intrinsic = BatchIntrinsic.from_intrinsics(
            [camera.intrinsic for camera in cameras]
        )
        extrinsic = BatchExtrinsic.from_extrinsics(
            [camera.extrinsic for camera in cameras],
            representation,
            cameras[0].coordinate_handedness,
        )
        return BatchCameraParameter(intrinsic=intrinsic, extrinsic=extrinsic)

    @classmethod
    def from_projection_matrices[T: SingleRotation](
        cls,
        projection_matrices: npt.ArrayLike,
        image_size: npt.ArrayLike,
        pixel_origin: PixelOrigin,
        representation: type[BatchRotation[T]],
        coordinate_handedness: CoordinateHandedness,
    ) -> BatchCameraParameter[PinholeCameraModel, T]:
        """
        Decompose projection matrices ``P = λ K [R | t]`` into pinhole parameters.

        Parameters
        ----------
        projection_matrices : array_like
            Projection matrices with shape (N, 3, 4), each up to scale.
        image_size : array_like
            Widths and heights, broadcastable to shape (N, 2).
        pixel_origin : PixelOrigin
            Pixel origin of the coordinates the matrices project to.
        representation : type[BatchRotation]
            Representation of the rotations.
        coordinate_handedness : CoordinateHandedness
            Handedness of the frames.

        Raises
        ------
        ValueError
            If the matrices do not have shape (N, 3, 4) or a 3x3 block is singular.
        """
        matrices, rotations, translations = cls._decompose_projection_matrices(
            projection_matrices
        )
        if matrices.ndim != 3:
            raise ValueError("Invalid projection matrices: must have shape (N, 3, 4).")
        intrinsic = BatchIntrinsic(
            camera_model=PinholeCameraModel(
                parameters=PinholeCameraModel.linear_parameters_from_matrix(matrices)
            ),
            image_size=np.broadcast_to(
                BatchIntrinsic.image_size_array(image_size), (len(matrices), 2)
            ),
            pixel_origin=pixel_origin,
        )
        extrinsic = BatchExtrinsic(
            rotation=BatchHandedRotation(
                rotations=representation.from_rotation(
                    RotationMatrices(value=rotations)
                ),
                coordinate_handedness=coordinate_handedness,
            ),
            translation=translations,
        )
        return BatchCameraParameter(intrinsic=intrinsic, extrinsic=extrinsic)

    def __len__(self) -> int:
        """Return the number of cameras."""
        return len(self.extrinsic)

    @overload
    def __getitem__(self, index: int | np.integer) -> SingleCameraParameter[M, S]: ...

    @overload
    def __getitem__(
        self, index: slice | IntegerArray | BoolArray
    ) -> BatchCameraParameter[M, S]: ...

    def __getitem__(
        self, index: int | np.integer | slice | IntegerArray | BoolArray
    ) -> SingleCameraParameter[M, S] | BatchCameraParameter[M, S]:
        """Return one camera for an integer, and a batch for a slice or an array."""
        if isinstance(index, slice | np.ndarray):
            return BatchCameraParameter(
                intrinsic=self.intrinsic[index], extrinsic=self.extrinsic[index]
            )
        return SingleCameraParameter(
            intrinsic=self.intrinsic[index], extrinsic=self.extrinsic[index]
        )

    def __iter__(self) -> Iterator[SingleCameraParameter[M, S]]:
        """Iterate over the cameras one by one."""
        for index in range(len(self)):
            yield self[index]
