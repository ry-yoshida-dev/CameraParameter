from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, TypeVar, overload, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, IntegerArray

from ..camera_model import CameraModel
from ..intrinsic import Intrinsic
from ..pixel_origin import PixelOrigin
from .single import SingleIntrinsic

if TYPE_CHECKING:
    from ..colmap_camera_model import ColmapCameraModel


_CameraModelT = TypeVar("_CameraModelT", bound=CameraModel, covariant=True)


class BatchIntrinsic(Intrinsic[_CameraModelT]):
    """
    Intrinsic parameters of N cameras sharing one camera model type and pixel origin.

    The camera model has parameters of shape (N, P) and the image size has shape
    (N, 2). Indexing with an integer returns a ``SingleIntrinsic``, and with a slice
    or an array a batch.
    """

    @classmethod
    def from_intrinsics[N: CameraModel](
        cls, intrinsics: Sequence[SingleIntrinsic[N]]
    ) -> BatchIntrinsic[N]:
        """
        Gather single intrinsics into a batch.

        Parameters
        ----------
        intrinsics : Sequence[SingleIntrinsic]
            At least one intrinsic, all with the same camera model type and pixel origin.

        Raises
        ------
        ValueError
            If the sequence is empty or the model types or pixel origins differ.
        """
        if len(intrinsics) == 0:
            raise ValueError(
                "Invalid intrinsics: need at least one to know the camera model."
            )
        first = intrinsics[0]
        for intrinsic in intrinsics:
            if type(intrinsic.camera_model) is not type(first.camera_model):
                raise ValueError("Invalid intrinsics: camera model types differ.")
            if intrinsic.pixel_origin is not first.pixel_origin:
                raise ValueError("Invalid intrinsics: pixel origins differ.")
        return BatchIntrinsic(
            camera_model=first.camera_model.with_parameters(
                np.stack(
                    [intrinsic.camera_model.parameters for intrinsic in intrinsics]
                )
            ),
            image_size=np.stack([intrinsic.image_size for intrinsic in intrinsics]),
            pixel_origin=first.pixel_origin,
        )

    @classmethod
    def from_colmap(
        cls,
        colmap_model: ColmapCameraModel,
        parameters: npt.ArrayLike,
        image_size: npt.ArrayLike,
    ) -> BatchIntrinsic[CameraModel]:
        """
        Create intrinsics from N COLMAP cameras of one model, with the pixel origin at the corner.

        Parameters
        ----------
        colmap_model : ColmapCameraModel
            COLMAP camera model.
        parameters : array_like
            Parameters in COLMAP's order, with shape (N, P).
        image_size : array_like
            Widths and heights in pixels, with shape (N, 2).

        Raises
        ------
        ValueError
            If the parameters or the sizes are invalid for the model.
        """
        size = cls.image_size_array(image_size)
        return BatchIntrinsic(
            camera_model=colmap_model.camera_model(parameters, size),
            image_size=size,
            pixel_origin=PixelOrigin.CORNER,
        )

    def __len__(self) -> int:
        """Return the number of cameras."""
        return len(self.image_size)

    @overload
    def __getitem__(
        self, index: int | np.integer
    ) -> SingleIntrinsic[_CameraModelT]: ...

    @overload
    def __getitem__(
        self, index: slice | IntegerArray | BoolArray
    ) -> BatchIntrinsic[_CameraModelT]: ...

    def __getitem__(
        self, index: int | np.integer | slice | IntegerArray | BoolArray
    ) -> SingleIntrinsic[_CameraModelT] | BatchIntrinsic[_CameraModelT]:
        """Return one intrinsic for an integer, and a batch for a slice or an array."""
        model = self.camera_model.with_parameters(self.camera_model.parameters[index])
        if isinstance(index, slice | np.ndarray):
            return BatchIntrinsic(
                camera_model=model,
                image_size=self.image_size[index],
                pixel_origin=self.pixel_origin,
            )
        return SingleIntrinsic(
            camera_model=model,
            image_size=self.image_size[index, ...],
            pixel_origin=self.pixel_origin,
        )

    def __iter__(self) -> Iterator[SingleIntrinsic[_CameraModelT]]:
        """Iterate over the cameras one by one."""
        for index in range(len(self)):
            yield self[index]

    @override
    def _validate_leading_shape(self, shape: tuple[int, ...]) -> None:
        if len(shape) != 1:
            raise ValueError(
                f"Invalid camera model: must describe N cameras with leading shape (N,), got {shape}."
            )
