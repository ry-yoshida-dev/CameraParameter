from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, FloatArray


@dataclass(frozen=True)
class NormalizedDerivatives:
    """
    Normalized coordinates of camera points with their derivatives.

    Parameters
    ----------
    normalized : FloatArray
        Normalized coordinates with shape (..., M, 2).
    points : FloatArray
        d(normalized) / d(point) with shape (..., M, 2, 3).
    parameters : FloatArray
        d(normalized) / d(extra parameters) with shape (..., M, 2, E), in the order
        of ``CameraModel.EXTRA_PARAMETER_NAMES``.
    is_valid : BoolArray
        Whether each point lies in the domain of the map, with shape (..., M).
    """

    normalized: FloatArray
    points: FloatArray
    parameters: FloatArray
    is_valid: BoolArray
