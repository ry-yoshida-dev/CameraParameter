from __future__ import annotations

from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel
from ..lens import NormalizedDerivatives

# Converting the top and bottom image edges to latitudes may round them past the poles.
_LATITUDE_TOLERANCE = 1e-12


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
    def _normalize(
        self, points: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        del coefficients
        x = points[..., 0]
        y = points[..., 1]
        z = points[..., 2]
        horizontal = np.hypot(x, z)
        normalized = np.empty((*horizontal.shape, 2), dtype=np.float64)
        normalized[..., 0] = np.arctan2(x, z)
        normalized[..., 1] = np.arctan2(y, horizontal)
        return normalized, (horizontal > 0.0) | (y != 0.0)

    @override
    def _differentiate(
        self, points: FloatArray, coefficients: FloatArray
    ) -> NormalizedDerivatives:
        x = points[..., 0]
        y = points[..., 1]
        z = points[..., 2]
        normalized, _ = self._normalize(points, coefficients)
        squared_horizontal = x * x + z * z
        # Longitude is undefined at the poles, where the horizontal distance vanishes.
        is_valid = squared_horizontal > 0.0
        inverse_squared_horizontal = 1.0 / np.where(is_valid, squared_horizontal, 1.0)
        inverse_squared_norm = 1.0 / np.where(is_valid, squared_horizontal + y * y, 1.0)
        horizontal = np.sqrt(squared_horizontal)
        # -φ = atan2(Y, h): its gradient is (h·∇Y - Y·∇h) / ρ² with ∇h = (X, 0, Z) / h.
        slope = -y * inverse_squared_norm / np.where(is_valid, horizontal, 1.0)
        point_jacobian = np.empty((*normalized.shape[:-1], 2, 3), dtype=np.float64)
        point_jacobian[..., 0, 0] = z * inverse_squared_horizontal
        point_jacobian[..., 0, 1] = 0.0
        point_jacobian[..., 0, 2] = -x * inverse_squared_horizontal
        point_jacobian[..., 1, 0] = slope * x
        point_jacobian[..., 1, 1] = horizontal * inverse_squared_norm
        point_jacobian[..., 1, 2] = slope * z
        return NormalizedDerivatives(
            normalized=normalized,
            points=point_jacobian,
            parameters=np.empty((*point_jacobian.shape[:-1], 0), dtype=np.float64),
            is_valid=is_valid,
        )

    @override
    def _normalized_difference(self, plus: FloatArray, minus: FloatArray) -> FloatArray:
        # Close directions on either side of the seam have longitudes a turn apart.
        difference = plus - minus
        difference[..., 0] -= 2.0 * np.pi * np.round(difference[..., 0] / (2.0 * np.pi))
        return difference

    @override
    def _denormalize(
        self, normalized: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        del coefficients
        longitude = normalized[..., 0]
        latitude = -normalized[..., 1]
        cos_latitude = np.cos(latitude)
        directions = np.empty((*longitude.shape, 3), dtype=np.float64)
        directions[..., 0] = cos_latitude * np.sin(longitude)
        directions[..., 1] = -np.sin(latitude)
        directions[..., 2] = cos_latitude * np.cos(longitude)
        return directions, np.abs(latitude) <= np.pi / 2.0 + _LATITUDE_TOLERANCE
