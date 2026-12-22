from __future__ import annotations

from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel


class EquirectangularCameraModel(CameraModel):
    """
    Panorama that maps longitude and latitude linearly to pixels.

    A direction maps to normalized coordinates ``(θ, -φ)``, where the longitude
    ``θ = atan2(X, Z)`` lies in (-π, π] and the latitude ``φ = atan2(-Y, sqrt(X² + Z²))``
    in [-π/2, π/2] is positive toward -Y, the top of the image. The intrinsic matrix
    then scales them to pixels, which lets panoramas share resizing and cropping with
    the other models. This matches COLMAP's EQUIRECTANGULAR.

    Examples
    --------
    >>> model = EquirectangularCameraModel.from_image_size(width=4096, height=2048)
    >>> model.project([[0.0, 0.0, 1.0]]).pixels
    array([[2048., 1024.]])
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def from_image_size(
        cls,
        *,
        width: npt.ArrayLike,
        height: npt.ArrayLike,
        corner_offset: float = 0.0,
    ) -> Self:
        """
        Create the model of a full panorama spanning the image.

        Parameters
        ----------
        width, height : array_like
            Image size in pixels.
        corner_offset : float, default 0.0
            Pixel coordinate of the image's outer top-left corner: 0 when the origin is
            the pixel corner, -0.5 when it is the pixel center.

        Raises
        ------
        ValueError
            If the size is not positive.
        """
        width_array = np.asarray(width, dtype=np.float64)
        height_array = np.asarray(height, dtype=np.float64)
        return cls.from_named_parameters(
            {
                "fx": width_array / (2.0 * np.pi),
                "fy": height_array / np.pi,
                "cx": width_array / 2.0 + corner_offset,
                "cy": height_array / 2.0 + corner_offset,
                "skew": 0.0,
            }
        )

    @override
    def _normalize(self, points: FloatArray) -> tuple[FloatArray, BoolArray]:
        horizontal = np.hypot(points[..., 0], points[..., 2])
        longitude = np.arctan2(points[..., 0], points[..., 2])
        latitude = np.arctan2(-points[..., 1], horizontal)
        is_valid = horizontal + np.abs(points[..., 1]) > np.finfo(np.float64).eps
        return np.stack([longitude, -latitude], axis=-1), is_valid

    @override
    def _denormalize(self, normalized: FloatArray) -> tuple[FloatArray, BoolArray]:
        longitude = normalized[..., 0]
        latitude = -normalized[..., 1]
        cos_latitude = np.cos(latitude)
        directions = np.stack(
            [
                cos_latitude * np.sin(longitude),
                -np.sin(latitude),
                cos_latitude * np.cos(longitude),
            ],
            axis=-1,
        )
        return directions, np.abs(latitude) <= np.pi / 2.0
