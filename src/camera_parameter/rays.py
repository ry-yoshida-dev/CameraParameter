from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, FloatArray


@dataclass(frozen=True)
class Rays:
    """
    Rays through pixels and whether each ray is valid.

    Parameters
    ----------
    origins : FloatArray
        Start point of each ray with shape (..., M, 3).
    directions : FloatArray
        Unit direction of each ray with shape (..., M, 3). Values of invalid rays
        are unspecified.
    is_valid : BoolArray
        Whether each pixel lies within the domain of the camera model, with shape
        (..., M).
    """

    origins: FloatArray
    directions: FloatArray
    is_valid: BoolArray
