from __future__ import annotations

from dataclasses import dataclass

from array_type import FloatArray


@dataclass(frozen=True)
class DistortionDerivatives:
    """
    Distorted coordinates with their exact derivatives.

    Parameters
    ----------
    values : FloatArray
        Distorted coordinates with shape (..., M, 2).
    coordinates : FloatArray
        d(values) / d(undistorted coordinates) with shape (..., M, 2, 2).
    coefficients : FloatArray
        d(values) / d(coefficients) with shape (..., M, 2, E), in the order of the
        coefficient array.
    """

    values: FloatArray
    coordinates: FloatArray
    coefficients: FloatArray
