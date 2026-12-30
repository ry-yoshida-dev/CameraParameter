from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Generic, Self, TypeVar

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray, IntegerArray

from .camera_model import CameraModel
from .derivative_method import DerivativeMethod
from .pixel_origin import PixelOrigin
from .projected_points import ProjectedPoints
from .projection_jacobians import ProjectionJacobians
from .rays import Rays

if TYPE_CHECKING:
    from .colmap_camera_model import ColmapCameraModel


_CameraModelT = TypeVar("_CameraModelT", bound=CameraModel, covariant=True)


@dataclass(frozen=True, eq=False)
class Intrinsic(ABC, Generic[_CameraModelT]):
    """
    Intrinsic parameters: a camera model, the image size, and the pixel origin.

    The camera model maps the camera frame (+Z viewing direction, +X right, +Y down)
    to pixel coordinates whose origin follows ``pixel_origin``. Resizing, cropping,
    and changing the origin update the model consistently. Every operation returns
    a new instance; equality is identity-based.

    Parameters
    ----------
    camera_model : CameraModel
        Projection model and its parameters.
    image_size : IntegerArray
        Image width and height in pixels, with shape (..., 2).
    pixel_origin : PixelOrigin
        Where pixel coordinate (0, 0) lies within the top-left pixel.

    Raises
    ------
    ValueError
        If the image size is not positive integers of the model's leading shape, or
        the leading shape is invalid for the concrete class.
    """

    camera_model: _CameraModelT
    image_size: IntegerArray
    pixel_origin: PixelOrigin

    def __post_init__(self) -> None:
        """Validate the image size and store a read-only int64 copy of it."""
        integer_size = np.array(self.image_size_array(self.image_size), copy=True)
        self._validate_leading_shape(self.camera_model.leading_shape)
        expected = (*self.camera_model.leading_shape, 2)
        if integer_size.shape != expected:
            raise ValueError(
                f"Invalid image size: must have shape {expected}, got shape {integer_size.shape}."
            )
        integer_size.setflags(write=False)
        object.__setattr__(self, "image_size", integer_size)

    @staticmethod
    def image_size_array(image_size: npt.ArrayLike) -> IntegerArray:
        """
        Convert image sizes to an int64 array, checking that they are positive integers.

        Parameters
        ----------
        image_size : array_like
            Widths and heights with shape (..., 2).

        Raises
        ------
        ValueError
            If a value is not a positive integer.
        """
        size = np.asarray(image_size)
        if not (
            np.issubdtype(size.dtype, np.integer)
            or (np.all(np.isfinite(size)) and np.array_equal(size, np.round(size)))
        ):
            raise ValueError("Invalid image size: must be integers.")
        if np.any(size <= 0):
            raise ValueError("Invalid image size: must be positive.")
        return np.asarray(size, dtype=np.int64)

    @abstractmethod
    def _validate_leading_shape(self, shape: tuple[int, ...]) -> None:
        """Raise ValueError when the model's leading shape does not suit this class."""

    @property
    def width(self) -> IntegerArray:
        """Return the image width in pixels, with the leading shape."""
        return self.image_size[..., 0]

    @property
    def height(self) -> IntegerArray:
        """Return the image height in pixels, with the leading shape."""
        return self.image_size[..., 1]

    @property
    def matrix(self) -> FloatArray:
        """Return the intrinsic matrix K with shape (..., 3, 3)."""
        return self.camera_model.matrix

    @property
    def field_of_view(self) -> FloatArray:
        """
        Return the horizontal and vertical fields of view in radians, with shape (..., 2).

        Each is the angle between opposite image edges along the pixel row or column
        of the principal point, so it may exceed π for fisheye and panoramic models.
        The principal point may lie outside the image, as after a crop. The angle is
        NaN where an edge lies outside the domain of the camera model.
        """
        corner = self.pixel_origin.corner_offset
        cx = self.camera_model.cx
        cy = self.camera_model.cy
        width = self.width.astype(np.float64)
        height = self.height.astype(np.float64)
        pixels = np.stack(
            [
                np.stack([cx, cy], axis=-1),
                np.stack([np.full_like(cx, corner), cy], axis=-1),
                np.stack([corner + width, cy], axis=-1),
                np.stack([cx, np.full_like(cy, corner)], axis=-1),
                np.stack([cx, corner + height], axis=-1),
            ],
            axis=-2,
        )
        rays = self.camera_model.unproject(pixels)
        axis = rays.directions[..., 0:1, :]
        cosines = np.sum(rays.directions[..., 1:, :] * axis, axis=-1)
        angles = np.where(
            rays.is_valid[..., 1:], np.arccos(np.clip(cosines, -1.0, 1.0)), np.nan
        )
        # An edge on the far side of the principal point counts against the other one.
        sides = np.sign(
            np.stack(
                [cx - corner, corner + width - cx, cy - corner, corner + height - cy],
                axis=-1,
            )
        )
        signed = sides * angles
        return np.stack(
            [signed[..., 0] + signed[..., 1], signed[..., 2] + signed[..., 3]], axis=-1
        )

    def project(self, points: npt.ArrayLike) -> ProjectedPoints:
        """
        Project points of the camera frame to pixels.

        Parameters
        ----------
        points : array_like
            Camera points with shape (..., M, 3).

        Raises
        ------
        ValueError
            If ``points`` does not have shape (..., M, 3).
        """
        return self.camera_model.project(points)

    def jacobians(
        self,
        points: npt.ArrayLike,
        *,
        method: DerivativeMethod = DerivativeMethod.ANALYTIC,
        relative_step: float = 1e-6,
    ) -> ProjectionJacobians:
        """
        Return the derivatives of ``project`` at points of the camera frame.

        See ``CameraModel.jacobians``.

        Parameters
        ----------
        points : array_like
            Camera points with shape (..., M, 3).
        method : DerivativeMethod, default DerivativeMethod.ANALYTIC
            How the map to normalized coordinates is differentiated.
        relative_step : float, default 1e-6
            Relative step of central differences.

        Raises
        ------
        ValueError
            If ``points`` does not have shape (..., M, 3) or the step is invalid.
        """
        return self.camera_model.jacobians(
            points, method=method, relative_step=relative_step
        )

    def unproject(self, pixels: npt.ArrayLike) -> Rays:
        """
        Return the rays of the camera frame through ``pixels``.

        Parameters
        ----------
        pixels : array_like
            Pixel coordinates with shape (..., M, 2).

        Raises
        ------
        ValueError
            If ``pixels`` does not have shape (..., M, 2).
        """
        return self.camera_model.unproject(pixels)

    def contains(self, pixels: npt.ArrayLike) -> BoolArray:
        """
        Return whether each pixel coordinate lies inside the image.

        Parameters
        ----------
        pixels : array_like
            Pixel coordinates with shape (..., M, 2).

        Returns
        -------
        BoolArray
            Results with shape (..., M).
        """
        array = np.asarray(pixels, dtype=np.float64)
        lower = self.pixel_origin.corner_offset
        upper = lower + self.image_size[..., np.newaxis, :]
        return np.all((array >= lower) & (array < upper), axis=-1)

    def resize(self, image_size: npt.ArrayLike) -> Self:
        """
        Return the intrinsics of the image resized to ``image_size``.

        Parameters
        ----------
        image_size : array_like
            New width and height, broadcastable to shape (..., 2).

        Raises
        ------
        ValueError
            If the size is not positive integers.
        """
        new_size = np.broadcast_to(np.asarray(image_size), self.image_size.shape)
        factors = new_size / self.image_size
        corner = self.pixel_origin.corner_offset
        model = (
            self.camera_model.translate(-corner, -corner)
            .scale(factors[..., 0], factors[..., 1])
            .translate(corner, corner)
        )
        return replace(self, camera_model=model, image_size=new_size)

    def crop(self, offset: npt.ArrayLike, image_size: npt.ArrayLike) -> Self:
        """
        Return the intrinsics of a crop whose top-left pixel is ``offset``.

        Parameters
        ----------
        offset : array_like
            Column and row of the crop's top-left pixel, broadcastable to (..., 2).
            Negative values or crops beyond the image pad it.
        image_size : array_like
            Width and height of the crop, broadcastable to (..., 2).

        Raises
        ------
        ValueError
            If the size is not positive integers.
        """
        offset_array = np.broadcast_to(
            np.asarray(offset, dtype=np.float64), self.image_size.shape
        )
        new_size = np.broadcast_to(np.asarray(image_size), self.image_size.shape)
        model = self.camera_model.translate(
            -offset_array[..., 0], -offset_array[..., 1]
        )
        return replace(self, camera_model=model, image_size=new_size)

    def with_pixel_origin(self, pixel_origin: PixelOrigin) -> Self:
        """
        Return the same intrinsics expressed for another pixel origin.

        Parameters
        ----------
        pixel_origin : PixelOrigin
            Origin of the returned intrinsics.
        """
        shift = self.pixel_origin.shift_to(pixel_origin)
        return replace(
            self,
            camera_model=self.camera_model.translate(shift, shift),
            pixel_origin=pixel_origin,
        )

    def to_colmap(self, colmap_model: ColmapCameraModel) -> FloatArray:
        """
        Return the parameters of ``colmap_model``, whose pixel origin is the corner.

        Parameters
        ----------
        colmap_model : ColmapCameraModel
            COLMAP camera model to express the intrinsics in.

        Returns
        -------
        FloatArray
            Parameters in COLMAP's order, with shape (..., P).

        Raises
        ------
        ValueError
            If the camera model cannot be expressed exactly in ``colmap_model``.
        """
        corner_intrinsic = self.with_pixel_origin(PixelOrigin.CORNER)
        return colmap_model.parameters_of(
            corner_intrinsic.camera_model, corner_intrinsic.image_size
        )
