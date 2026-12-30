from __future__ import annotations

from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt

from ..distorted_camera_model import DistortedCameraModel
from ..lens import (
    DistortedProjection,
    RadialTangentialDistortion,
    RayProjection,
)


class KannalaBrandtCameraModel(DistortedCameraModel):
    """
    Fisheye projection with the Kannala-Brandt polynomial in the angle of incidence.

    A point at angle θ from the viewing direction maps to normalized coordinates of
    length ``θ·(1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)`` along its direction from the
    principal point, which also covers angles beyond 90 degrees. This is OpenCV's
    fisheye model and covers COLMAP's OPENCV_FISHEYE, SIMPLE_RADIAL_FISHEYE,
    RADIAL_FISHEYE, SIMPLE_FISHEYE, and FISHEYE with the unused coefficients at zero.
    With every coefficient at zero, it is the equidistant projection.
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = ("k1", "k2", "k3", "k4")

    _LENS: ClassVar[DistortedProjection] = DistortedProjection(
        RayProjection.EQUIDISTANT,
        RadialTangentialDistortion.from_names(
            EXTRA_PARAMETER_NAMES, numerator=("k1", "k2", "k3", "k4")
        ),
    )
    """Equidistant angle coordinates scaled by the polynomial in θ²."""

    @classmethod
    def create(
        cls,
        *,
        fx: npt.ArrayLike,
        fy: npt.ArrayLike,
        cx: npt.ArrayLike,
        cy: npt.ArrayLike,
        skew: npt.ArrayLike = 0.0,
        k1: npt.ArrayLike = 0.0,
        k2: npt.ArrayLike = 0.0,
        k3: npt.ArrayLike = 0.0,
        k4: npt.ArrayLike = 0.0,
    ) -> Self:
        """
        Create the model from named parameters, which broadcast together.

        Parameters
        ----------
        fx, fy, cx, cy, skew : array_like
            Intrinsic matrix entries in pixels; ``skew`` defaults to 0.
        k1, k2, k3, k4 : array_like
            Coefficients of θ³, θ⁵, θ⁷, and θ⁹.

        Raises
        ------
        ValueError
            If a focal length is not positive.
        """
        return cls.from_named_parameters(
            {
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "skew": skew,
                "k1": k1,
                "k2": k2,
                "k3": k3,
                "k4": k4,
            }
        )

    @classmethod
    def from_opencv(
        cls, camera_matrix: npt.ArrayLike, distortion_coefficients: npt.ArrayLike
    ) -> Self:
        """
        Create the model from the camera matrix and coefficients of ``cv2.fisheye``.

        Parameters
        ----------
        camera_matrix : array_like
            Camera matrices with shape (..., 3, 3).
        distortion_coefficients : array_like
            Coefficients k1-k4 with shape (..., 4).

        Raises
        ------
        ValueError
            If the shapes are invalid or the matrix is not an intrinsic matrix.
        """
        coefficients = np.asarray(distortion_coefficients, dtype=np.float64)
        if coefficients.ndim == 0 or coefficients.shape[-1] != 4:
            raise ValueError(
                f"Invalid distortion coefficients: must have shape (..., 4), got shape {coefficients.shape}."
            )
        linear = cls.linear_parameters_from_matrix(camera_matrix)
        return cls(parameters=cls._concatenate_parameters(linear, coefficients))
