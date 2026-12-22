from __future__ import annotations

from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray

from ..camera_model import CameraModel


class DivisionCameraModel(CameraModel):
    """
    The one-parameter division model of Fitzgibbon.

    Normalized coordinates (x, y) with ``r2 = x² + y²`` correspond to the ray
    ``(x, y, 1 + k·r2)``, which can lie beyond 90 degrees from the viewing direction.
    Projection solves this in closed form; points for which no solution exists are
    invalid. This is COLMAP's SIMPLE_DIVISION and DIVISION.
    """

    EXTRA_PARAMETER_NAMES: ClassVar[tuple[str, ...]] = ("k",)

    @classmethod
    def create(
        cls,
        *,
        fx: npt.ArrayLike,
        fy: npt.ArrayLike,
        cx: npt.ArrayLike,
        cy: npt.ArrayLike,
        k: npt.ArrayLike,
        skew: npt.ArrayLike = 0.0,
    ) -> Self:
        """
        Create the model from named parameters, which broadcast together.

        Parameters
        ----------
        fx, fy, cx, cy, skew : array_like
            Intrinsic matrix entries in pixels; ``skew`` defaults to 0.
        k : array_like
            Division coefficient.

        Raises
        ------
        ValueError
            If a focal length is not positive.
        """
        return cls.from_named_parameters(
            {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "skew": skew, "k": k}
        )

    @override
    def _normalize(self, points: FloatArray) -> tuple[FloatArray, BoolArray]:
        depth = points[..., 2]
        radius2 = points[..., 0] ** 2 + points[..., 1] ** 2
        discriminant = depth * depth - 4.0 * self._column("k") * radius2
        root = np.sqrt(np.maximum(discriminant, 0.0))
        denominator = depth + root
        is_valid = (discriminant >= 0.0) & (denominator > 0.0)
        factor = 2.0 / np.where(is_valid, denominator, 1.0)
        return points[..., :2] * factor[..., np.newaxis], is_valid

    @override
    def _denormalize(self, normalized: FloatArray) -> tuple[FloatArray, BoolArray]:
        radius2 = np.sum(normalized * normalized, axis=-1)
        depth = 1.0 + self._column("k") * radius2
        directions = np.concatenate([normalized, depth[..., np.newaxis]], axis=-1)
        return self._unit_vectors(directions), np.ones(radius2.shape, dtype=np.bool_)
