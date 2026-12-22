from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, FloatArray


@dataclass(frozen=True)
class ProjectedPoints:
    """
    Pixel coordinates of projected points and whether each projection is valid.

    Parameters
    ----------
    pixels : FloatArray
        Pixel coordinates (x, y) with shape (..., M, 2). Values of invalid points
        are unspecified.
    is_valid : BoolArray
        Whether each point lies in front of the camera, within the domain of the
        camera model, with shape (..., M). It does not check the image bounds.
    """

    pixels: FloatArray
    is_valid: BoolArray
