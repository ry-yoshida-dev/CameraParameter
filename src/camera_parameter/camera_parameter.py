from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
import numpy.typing as npt
from array_type import FloatArray
from cartesian_axis import CoordinateHandedness
from rotation import SpecialOrthogonalMatrix

from .camera_model import CameraModel
from .extrinsic import Extrinsic
from .intrinsic import Intrinsic
from .pixel_origin import PixelOrigin
from .projected_points import ProjectedPoints
from .projection_jacobians import ProjectionJacobians
from .rays import Rays


@dataclass(frozen=True, eq=False)
class CameraParameter[I: Intrinsic[CameraModel], E: Extrinsic](ABC):
    """
    Full camera parameters: intrinsics and the world-to-camera pose.

    The camera frame of the extrinsics is the frame of the camera model: +Z is the
    viewing direction, +X the image's right, and +Y its bottom.

    Parameters
    ----------
    intrinsic : Intrinsic
        Camera model, image size, and pixel origin.
    extrinsic : Extrinsic
        World-to-camera pose.

    Raises
    ------
    ValueError
        If the intrinsic and extrinsic describe different numbers of cameras.
    """

    intrinsic: I
    extrinsic: E

    def __post_init__(self) -> None:
        """Check that both parts describe the same cameras."""
        intrinsic_shape = self.intrinsic.camera_model.leading_shape
        extrinsic_shape = self.extrinsic.rotation_matrix.shape[:-2]
        if intrinsic_shape != extrinsic_shape:
            raise ValueError(
                f"Invalid camera parameters: intrinsic leading shape {intrinsic_shape} differs "
                + f"from extrinsic leading shape {extrinsic_shape}."
            )

    @property
    def coordinate_handedness(self) -> CoordinateHandedness:
        """Return the handedness of the world and camera frames."""
        return self.extrinsic.coordinate_handedness

    @property
    def projection_matrix(self) -> FloatArray:
        """
        Return ``K @ [R | t]`` with shape (..., 3, 4).

        It describes the projection exactly only for the pinhole model; for other
        models it is the linear part that ignores distortion.
        """
        return self.intrinsic.matrix @ self.extrinsic.matrix_3x4

    def project(self, points: npt.ArrayLike) -> ProjectedPoints:
        """
        Project world points to pixels.

        Parameters
        ----------
        points : array_like
            World points with shape (..., M, 3).

        Raises
        ------
        ValueError
            If ``points`` does not have shape (..., M, 3).
        """
        return self.intrinsic.project(self.extrinsic.transform_points(points))

    def jacobians(
        self, points: npt.ArrayLike, relative_step: float = 1e-6
    ) -> ProjectionJacobians:
        """
        Return the derivatives of ``project`` at world points.

        The derivatives with respect to the points are taken in the world frame,
        ``J_camera @ R``; those with respect to the camera model parameters are
        those of ``CameraModel.jacobians`` at the camera points.

        Parameters
        ----------
        points : array_like
            World points with shape (..., M, 3).
        relative_step : float, default 1e-6
            Step of the differences relative to the distance of each point from the
            camera center and to the magnitude of each parameter.

        Raises
        ------
        ValueError
            If ``points`` does not have shape (..., M, 3) or the step is invalid.
        """
        camera = self.intrinsic.jacobians(
            self.extrinsic.transform_points(points), relative_step
        )
        return ProjectionJacobians(
            points=camera.points
            @ self.extrinsic.rotation_matrix[..., np.newaxis, :, :],
            parameters=camera.parameters,
            is_valid=camera.is_valid,
        )

    def depths(self, points: npt.ArrayLike) -> FloatArray:
        """
        Return the depth, the camera z coordinate, of world points.

        Parameters
        ----------
        points : array_like
            World points with shape (..., M, 3).

        Returns
        -------
        FloatArray
            Depths with shape (..., M).
        """
        return self.extrinsic.transform_points(points)[..., 2]

    def unproject(self, pixels: npt.ArrayLike) -> Rays:
        """
        Return the world rays from the camera center through ``pixels``.

        Parameters
        ----------
        pixels : array_like
            Pixel coordinates with shape (..., M, 2).

        Raises
        ------
        ValueError
            If ``pixels`` does not have shape (..., M, 2).
        """
        camera_rays = self.intrinsic.unproject(pixels)
        directions = camera_rays.directions @ self.extrinsic.rotation_matrix
        origins = np.broadcast_to(
            self.extrinsic.camera_center[..., np.newaxis, :], directions.shape
        )
        return Rays(
            origins=np.array(origins),
            directions=directions,
            is_valid=camera_rays.is_valid,
        )

    def resize(self, image_size: npt.ArrayLike) -> Self:
        """
        Return the parameters of the image resized to ``image_size``.

        Parameters
        ----------
        image_size : array_like
            New width and height, broadcastable to shape (..., 2).
        """
        return replace(self, intrinsic=self.intrinsic.resize(image_size))

    def crop(self, offset: npt.ArrayLike, image_size: npt.ArrayLike) -> Self:
        """
        Return the parameters of a crop whose top-left pixel is ``offset``.

        Parameters
        ----------
        offset : array_like
            Column and row of the crop's top-left pixel, broadcastable to (..., 2).
        image_size : array_like
            Width and height of the crop, broadcastable to (..., 2).
        """
        return replace(self, intrinsic=self.intrinsic.crop(offset, image_size))

    def with_pixel_origin(self, pixel_origin: PixelOrigin) -> Self:
        """
        Return the same parameters expressed for another pixel origin.

        Parameters
        ----------
        pixel_origin : PixelOrigin
            Origin of the returned parameters.
        """
        return replace(self, intrinsic=self.intrinsic.with_pixel_origin(pixel_origin))

    def transform_world(
        self,
        rotation_matrix: npt.ArrayLike,
        translation: npt.ArrayLike,
        scale: float = 1.0,
    ) -> Self:
        """
        Return the parameters after moving the world by ``x' = scale * Q @ x + d``.

        Projections of transformed points are unchanged. See
        ``Extrinsic.transform_world``.

        Parameters
        ----------
        rotation_matrix : array_like
            Rotation Q with shape (3, 3).
        translation : array_like
            Translation d with shape (3,).
        scale : float, default 1.0
            Positive scale factor.
        """
        return replace(
            self,
            extrinsic=self.extrinsic.transform_world(
                rotation_matrix, translation, scale
            ),
        )

    @staticmethod
    def _decompose_projection_matrices(
        projection_matrices: npt.ArrayLike,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """
        Split ``P = λ K [R | t]`` into K with a unit bottom-right entry, R in SO(3), and t.

        The 3x3 block is RQ-decomposed through a QR decomposition of its flipped
        transpose, with the diagonal of K made positive and P negated where needed so
        that R is a proper rotation.

        Raises
        ------
        ValueError
            If the shape is not (..., 3, 4) or the 3x3 block is singular.
        """
        matrices = np.asarray(projection_matrices, dtype=np.float64)
        if matrices.ndim < 2 or matrices.shape[-2:] != (3, 4):
            raise ValueError(
                f"Invalid projection matrix: must have shape (..., 3, 4), got shape {matrices.shape}."
            )
        block = matrices[..., :3]
        if np.any(np.isclose(SpecialOrthogonalMatrix.determinants(block), 0.0)):
            raise ValueError("Invalid projection matrix: the 3x3 block is singular.")
        matrices = np.where(
            (SpecialOrthogonalMatrix.determinants(block) < 0.0)[
                ..., np.newaxis, np.newaxis
            ],
            -matrices,
            matrices,
        )
        block = matrices[..., :3]
        flip = np.eye(3)[::-1]
        orthogonal, triangular = np.linalg.qr(np.swapaxes(flip @ block, -1, -2))
        upper = flip @ np.swapaxes(triangular, -1, -2) @ flip
        rotation = flip @ np.swapaxes(orthogonal, -1, -2)
        is_negative = np.diagonal(upper, axis1=-2, axis2=-1) < 0.0
        upper = np.where(is_negative[..., np.newaxis, :], -upper, upper)
        rotation = np.where(is_negative[..., :, np.newaxis], -rotation, rotation)
        translation = np.linalg.solve(upper, matrices[..., 3:])[..., 0]
        intrinsic = upper / upper[..., 2:3, 2:3]
        return intrinsic, rotation, translation
