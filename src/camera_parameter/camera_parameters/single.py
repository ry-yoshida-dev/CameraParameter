from __future__ import annotations

import numpy.typing as npt
from cartesian_axis import CoordinateHandedness
from handedness_rotation import SingleHandedRotation
from rotation import RotationMatrix, SingleRotation

from ..camera_model import CameraModel
from ..camera_models import PinholeCameraModel
from ..camera_parameter import CameraParameter
from ..extrinsics import SingleExtrinsic
from ..intrinsics import SingleIntrinsic
from ..pixel_origin import PixelOrigin


class SingleCameraParameter[M: CameraModel, S: SingleRotation](
    CameraParameter[SingleIntrinsic[M], SingleExtrinsic[S]]
):
    """
    Full parameters of one camera.

    Examples
    --------
    >>> import numpy as np
    >>> camera = SingleCameraParameter(
    ...     intrinsic=SingleIntrinsic.from_field_of_view(
    ...         np.deg2rad(60.0), image_size=(640, 480), pixel_origin=PixelOrigin.CENTER
    ...     ),
    ...     extrinsic=SingleExtrinsic.look_at(
    ...         eye=[0.0, -5.0, 1.0], target=[0.0, 0.0, 0.0], up=[0.0, 0.0, 1.0],
    ...         representation=RotationMatrix, coordinate_handedness=CoordinateHandedness.RIGHT,
    ...     ),
    ... )
    >>> pixels = camera.project([[0.0, 0.0, 0.0]]).pixels
    """

    @classmethod
    def from_projection_matrix[T: SingleRotation](
        cls,
        projection_matrix: npt.ArrayLike,
        image_size: npt.ArrayLike,
        pixel_origin: PixelOrigin,
        representation: type[T],
        coordinate_handedness: CoordinateHandedness,
    ) -> SingleCameraParameter[PinholeCameraModel, T]:
        """
        Decompose a projection matrix ``P = λ K [R | t]`` into pinhole parameters.

        Parameters
        ----------
        projection_matrix : array_like
            Projection matrix with shape (3, 4), up to scale.
        image_size : array_like
            Width and height in pixels.
        pixel_origin : PixelOrigin
            Pixel origin of the coordinates P projects to.
        representation : type[SingleRotation]
            Representation of the rotation.
        coordinate_handedness : CoordinateHandedness
            Handedness of the frames.

        Raises
        ------
        ValueError
            If P does not have shape (3, 4) or its 3x3 block is singular.
        """
        matrix, rotation, translation = cls._decompose_projection_matrices(
            projection_matrix
        )
        if matrix.shape != (3, 3):
            raise ValueError("Invalid projection matrix: must have shape (3, 4).")
        intrinsic = SingleIntrinsic(
            camera_model=PinholeCameraModel(
                parameters=PinholeCameraModel.linear_parameters_from_matrix(matrix)
            ),
            image_size=SingleIntrinsic.image_size_array(image_size),
            pixel_origin=pixel_origin,
        )
        extrinsic = SingleExtrinsic(
            rotation=SingleHandedRotation(
                rotation=representation.from_rotation(RotationMatrix(value=rotation)),
                coordinate_handedness=coordinate_handedness,
            ),
            translation=translation,
        )
        return SingleCameraParameter(intrinsic=intrinsic, extrinsic=extrinsic)
