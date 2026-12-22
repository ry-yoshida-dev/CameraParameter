from __future__ import annotations

from enum import Enum


class PixelOrigin(Enum):
    """
    Where pixel coordinate (0, 0) lies within the top-left pixel.

    Attributes
    ----------
    CENTER : str
        At the center of the top-left pixel, as in OpenCV. Pixel ``i`` covers
        ``[i - 0.5, i + 0.5)`` and the image spans ``[-0.5, size - 0.5)``.
    CORNER : str
        At the outer corner of the top-left pixel, as in COLMAP and OpenGL. Pixel
        ``i`` covers ``[i, i + 1)`` and the image spans ``[0, size)``.
    """

    CENTER = "center"
    CORNER = "corner"

    @property
    def corner_offset(self) -> float:
        """Return the coordinate of the image's outer top-left corner: -0.5 or 0."""
        match self:
            case PixelOrigin.CENTER:
                return -0.5
            case PixelOrigin.CORNER:
                return 0.0

    def shift_to(self, target: PixelOrigin) -> float:
        """
        Return the offset that converts coordinates of this origin into ``target``.

        Parameters
        ----------
        target : PixelOrigin
            Origin of the converted coordinates.

        Returns
        -------
        float
            Offset to add to every coordinate: 0, +0.5, or -0.5.
        """
        return target.corner_offset - self.corner_offset
