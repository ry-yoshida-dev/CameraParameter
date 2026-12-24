from __future__ import annotations

from dataclasses import dataclass

from array_type import FloatArray

from .projection_jacobians import ProjectionJacobians


@dataclass(frozen=True)
class PosedProjectionJacobians(ProjectionJacobians):
    """
    Derivatives of projected pixels of world points, including the camera pose.

    Parameters
    ----------
    points : FloatArray
        d(pixel) / d(world point) with shape (..., M, 2, 3).
    parameters : FloatArray
        d(pixel) / d(camera model parameters) with shape (..., M, 2, P).
    is_valid : BoolArray
        Whether each point projects validly, with shape (..., M).
    rotation : FloatArray
        d(pixel) / dδ with shape (..., M, 2, 3) for the world-to-camera rotation
        perturbed on the left, ``R ← exp([δ]×)·R``, with δ in the camera frame.
    translation : FloatArray
        d(pixel) / d(translation) with shape (..., M, 2, 3) for the world-to-camera
        translation t of ``X_camera = R·X_world + t``.
    """

    rotation: FloatArray
    translation: FloatArray
