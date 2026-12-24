from __future__ import annotations

from enum import Enum


class TangentialInput(Enum):
    """
    Coordinates that the tangential and thin prism terms of a distortion take.

    Attributes
    ----------
    UNDISTORTED : TangentialInput
        The undistorted coordinates, and the terms add to the radially scaled ones.
        This is the Brown-Conrady form of OpenCV and COLMAP's OPENCV, FULL_OPENCV,
        and THIN_PRISM_FISHEYE.
    RADIALLY_DISTORTED : TangentialInput
        The coordinates after the radial factor, so the terms compose with it. This
        is COLMAP's RAD_TAN_THIN_PRISM_FISHEYE.
    """

    UNDISTORTED = "undistorted"
    RADIALLY_DISTORTED = "radially_distorted"
