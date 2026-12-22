"""Shared fixtures for camera_parameter tests."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from array_type import FloatArray

from camera_parameter import (
    CameraModel,
    DivisionCameraModel,
    EquirectangularCameraModel,
    FieldOfViewCameraModel,
    KannalaBrandtCameraModel,
    PinholeCameraModel,
    RadialTangentialCameraModel,
    RadTanThinPrismFisheyeCameraModel,
    ThinPrismFisheyeCameraModel,
    UnifiedCameraModel,
)

CAMERA_MODELS: dict[str, CameraModel] = {
    "pinhole": PinholeCameraModel.create(
        fx=500.0, fy=480.0, cx=320.0, cy=240.0, skew=1.5
    ),
    "radial_tangential": RadialTangentialCameraModel.create(
        fx=500.0,
        fy=480.0,
        cx=320.0,
        cy=240.0,
        k1=-0.1,
        k2=0.01,
        p1=1e-3,
        p2=-1e-3,
        k3=1e-3,
        k4=0.01,
        s1=1e-3,
        s4=1e-4,
    ),
    "kannala_brandt": KannalaBrandtCameraModel.create(
        fx=300.0, fy=310.0, cx=320.0, cy=240.0, k1=0.05, k2=-0.01, k3=1e-3, k4=-1e-4
    ),
    "field_of_view": FieldOfViewCameraModel.create(
        fx=300.0, fy=300.0, cx=320.0, cy=240.0, omega=0.9
    ),
    "thin_prism_fisheye": ThinPrismFisheyeCameraModel.create(
        fx=300.0, fy=300.0, cx=320.0, cy=240.0, k1=0.02, p1=1e-3, sx1=1e-3
    ),
    "rad_tan_thin_prism_fisheye": RadTanThinPrismFisheyeCameraModel.create(
        fx=300.0,
        fy=300.0,
        cx=320.0,
        cy=240.0,
        k0=0.02,
        k1=-1e-3,
        p0=1e-3,
        s0=1e-3,
        s3=1e-4,
    ),
    "division": DivisionCameraModel.create(
        fx=300.0, fy=300.0, cx=320.0, cy=240.0, k=-0.1
    ),
    "unified": UnifiedCameraModel.create(
        fx=300.0, fy=300.0, cx=320.0, cy=240.0, alpha=0.6, beta=1.1
    ),
    "equirectangular": EquirectangularCameraModel.from_image_size(
        width=1000, height=500
    ),
}


@pytest.fixture
def camera_models() -> dict[str, CameraModel]:
    """Return one instance of every camera model, keyed by a short name."""
    return CAMERA_MODELS


@pytest.fixture(params=sorted(CAMERA_MODELS))
def camera_model(request: pytest.FixtureRequest) -> CameraModel:
    """Return each camera model with typical parameters."""
    # pytest types params as Any; the fixture params above are the model names.
    name = cast(str, request.param)
    return CAMERA_MODELS[name]


@pytest.fixture
def camera_points() -> FloatArray:
    """Return 50 points in front of the camera with shape (50, 3)."""
    generator = np.random.default_rng(0)
    points = generator.uniform(-1.0, 1.0, (50, 3))
    points[:, 2] = generator.uniform(0.5, 3.0, 50)
    return points
