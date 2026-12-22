from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypeVar, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel
from ..camera_models import PinholeCameraModel
from ..intrinsic import Intrinsic
from ..pixel_origin import PixelOrigin

if TYPE_CHECKING:
    from ..colmap_camera_model import ColmapCameraModel


_CameraModelT = TypeVar("_CameraModelT", bound=CameraModel, covariant=True)


class SingleIntrinsic(Intrinsic[_CameraModelT]):
    """
    Intrinsic parameters of one camera.

    The camera model has parameters of shape (P,) and the image size has shape (2,).

    Examples
    --------
    >>> intrinsic = SingleIntrinsic.from_field_of_view(
    ...     np.deg2rad(60.0), image_size=(640, 480), pixel_origin=PixelOrigin.CENTER
    ... )
    >>> half = intrinsic.resize((320, 240))
    """

    @classmethod
    def from_field_of_view(
        cls,
        horizontal: float,
        image_size: npt.ArrayLike,
        pixel_origin: PixelOrigin,
        vertical: float | None = None,
    ) -> SingleIntrinsic[PinholeCameraModel]:
        """
        Create pinhole intrinsics with the principal point at the image center.

        Parameters
        ----------
        horizontal : float
            Horizontal field of view in radians, in (0, π).
        image_size : array_like
            Width and height in pixels.
        pixel_origin : PixelOrigin
            Pixel origin of the result.
        vertical : float or None, default None
            Vertical field of view in radians. ``None`` uses square pixels.

        Raises
        ------
        ValueError
            If a field of view is outside (0, π) or the size is invalid.
        """
        for angle in (horizontal, vertical if vertical is not None else horizontal):
            if not 0.0 < angle < np.pi:
                raise ValueError(
                    f"Invalid field of view: must lie in (0, π), got {angle}."
                )
        size = np.asarray(image_size, dtype=np.float64)
        if size.shape != (2,):
            raise ValueError(
                f"Invalid image size: must have shape (2,), got shape {size.shape}."
            )
        fx = size[..., 0] / 2.0 / math.tan(horizontal / 2.0)
        fy = fx if vertical is None else size[..., 1] / 2.0 / math.tan(vertical / 2.0)
        corner = pixel_origin.corner_offset
        model = PinholeCameraModel.create(
            fx=fx, fy=fy, cx=corner + size[..., 0] / 2.0, cy=corner + size[..., 1] / 2.0
        )
        return SingleIntrinsic(
            camera_model=model,
            image_size=cls.image_size_array(size),
            pixel_origin=pixel_origin,
        )

    @classmethod
    def from_colmap(
        cls,
        colmap_model: ColmapCameraModel,
        parameters: npt.ArrayLike,
        image_size: npt.ArrayLike,
    ) -> SingleIntrinsic[CameraModel]:
        """
        Create intrinsics from a COLMAP camera, with the pixel origin at the corner.

        Parameters
        ----------
        colmap_model : ColmapCameraModel
            COLMAP camera model.
        parameters : array_like
            Parameters in COLMAP's order, with shape (P,).
        image_size : array_like
            Width and height in pixels.

        Raises
        ------
        ValueError
            If the parameters or the size are invalid for the model.
        """
        size = cls.image_size_array(image_size)
        return SingleIntrinsic(
            camera_model=colmap_model.camera_model(parameters, size),
            image_size=size,
            pixel_origin=PixelOrigin.CORNER,
        )

    def with_camera_model[N: CameraModel](self, camera_model: N) -> SingleIntrinsic[N]:
        """
        Return intrinsics with another camera model and the same image and origin.

        Parameters
        ----------
        camera_model : CameraModel
            Camera model with parameters of shape (P,).

        Raises
        ------
        ValueError
            If the model has a leading shape.
        """
        return SingleIntrinsic(
            camera_model=camera_model,
            image_size=self.image_size,
            pixel_origin=self.pixel_origin,
        )

    def sampling_map[N: CameraModel](
        self, source: SingleIntrinsic[N]
    ) -> tuple[FloatArray, BoolArray]:
        """
        Return where each pixel of this image samples ``source``, such as for ``cv2.remap``.

        Every pixel center of this image is unprojected to a ray and projected with
        ``source``. Remapping an image of ``source`` with the result renders it as seen
        by this camera, which undistorts or reprojects it.

        Parameters
        ----------
        source : SingleIntrinsic
            Intrinsics of the image to sample, in the same camera frame.

        Returns
        -------
        tuple[FloatArray, BoolArray]
            Source pixel coordinates with shape (height, width, 2) in the source's
            pixel origin, and whether each lies inside the source image.
        """
        width = int(self.width)
        height = int(self.height)
        center = self.pixel_origin.corner_offset + 0.5
        columns, rows = np.meshgrid(
            np.arange(width, dtype=np.float64) + center,
            np.arange(height, dtype=np.float64) + center,
        )
        pixels = np.stack([columns.ravel(), rows.ravel()], axis=-1)
        rays = self.unproject(pixels)
        projected = source.project(rays.directions)
        is_valid = (
            rays.is_valid & projected.is_valid & source.contains(projected.pixels)
        )
        return projected.pixels.reshape(height, width, 2), is_valid.reshape(
            height, width
        )

    @override
    def _validate_leading_shape(self, shape: tuple[int, ...]) -> None:
        if shape != ():
            raise ValueError(
                f"Invalid camera model: must describe one camera, got leading shape {shape}."
            )
