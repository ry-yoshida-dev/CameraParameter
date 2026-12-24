from __future__ import annotations

from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel
from ..lens import NormalizedDerivatives, RayProjection


class PinholeCameraModel(CameraModel):
    """
    Ideal perspective projection without lens distortion.

    A point (X, Y, Z) maps to normalized coordinates (X / Z, Y / Z). Points at or
    behind the plane Z = 0 are invalid. This covers COLMAP's SIMPLE_PINHOLE,
    PINHOLE, and SKEWED_PINHOLE.

    Examples
    --------
    >>> model = PinholeCameraModel.create(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    >>> model.project([[0.0, 0.0, 1.0]]).pixels
    array([[320., 240.]])
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def create(
        cls,
        *,
        fx: npt.ArrayLike,
        fy: npt.ArrayLike,
        cx: npt.ArrayLike,
        cy: npt.ArrayLike,
        skew: npt.ArrayLike = 0.0,
    ) -> Self:
        """
        Create the model from named parameters, which broadcast together.

        Parameters
        ----------
        fx, fy : array_like
            Focal lengths in pixels.
        cx, cy : array_like
            Principal point in pixels.
        skew : array_like, default 0.0
            Coefficient of normalized y in pixel x.

        Raises
        ------
        ValueError
            If a focal length is not positive.
        """
        return cls.from_named_parameters(
            {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "skew": skew}
        )

    @override
    def _normalize(
        self, points: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        del coefficients
        return RayProjection.PERSPECTIVE.project(points)

    @override
    def _differentiate(
        self, points: FloatArray, coefficients: FloatArray
    ) -> NormalizedDerivatives:
        del coefficients
        normalized, jacobian, is_valid = RayProjection.PERSPECTIVE.differentiate(points)
        return NormalizedDerivatives(
            normalized=normalized,
            points=jacobian,
            parameters=np.empty((*jacobian.shape[:-1], 0), dtype=np.float64),
            is_valid=is_valid,
        )

    @override
    def _denormalize(
        self, normalized: FloatArray, coefficients: FloatArray
    ) -> tuple[FloatArray, BoolArray]:
        del coefficients
        directions = RayProjection.PERSPECTIVE.directions(normalized)
        return directions, np.ones(directions.shape[:-1], dtype=np.bool_)
