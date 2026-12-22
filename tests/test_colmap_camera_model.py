"""Tests for ColmapCameraModel."""

from __future__ import annotations

import numpy as np
import pytest

from camera_parameter import (
    ColmapCameraModel,
    KannalaBrandtCameraModel,
    PinholeCameraModel,
    RadialTangentialCameraModel,
)

SAMPLE_PARAMETERS: dict[ColmapCameraModel, list[float]] = {
    ColmapCameraModel.SIMPLE_PINHOLE: [500.0, 320.0, 240.0],
    ColmapCameraModel.PINHOLE: [500.0, 510.0, 320.0, 240.0],
    ColmapCameraModel.SIMPLE_RADIAL: [500.0, 320.0, 240.0, -0.1],
    ColmapCameraModel.RADIAL: [500.0, 320.0, 240.0, -0.1, 0.01],
    ColmapCameraModel.OPENCV: [500.0, 510.0, 320.0, 240.0, -0.1, 0.01, 1e-3, -1e-3],
    ColmapCameraModel.OPENCV_FISHEYE: [
        300.0,
        310.0,
        320.0,
        240.0,
        0.05,
        -0.01,
        1e-3,
        -1e-4,
    ],
    ColmapCameraModel.FULL_OPENCV: [
        500.0,
        510.0,
        320.0,
        240.0,
        -0.1,
        0.01,
        1e-3,
        -1e-3,
        1e-3,
        0.01,
        1e-3,
        1e-4,
    ],
    ColmapCameraModel.FOV: [300.0, 310.0, 320.0, 240.0, 0.9],
    ColmapCameraModel.SIMPLE_RADIAL_FISHEYE: [300.0, 320.0, 240.0, 0.05],
    ColmapCameraModel.RADIAL_FISHEYE: [300.0, 320.0, 240.0, 0.05, -0.01],
    ColmapCameraModel.THIN_PRISM_FISHEYE: [
        300.0,
        310.0,
        320.0,
        240.0,
        0.02,
        1e-3,
        1e-3,
        -1e-3,
        1e-4,
        1e-5,
        1e-3,
        -1e-3,
    ],
    ColmapCameraModel.RAD_TAN_THIN_PRISM_FISHEYE: [
        300.0,
        310.0,
        320.0,
        240.0,
        0.02,
        -1e-3,
        1e-4,
        0.0,
        0.0,
        0.0,
        1e-3,
        -1e-3,
        1e-3,
        0.0,
        -1e-3,
        0.0,
    ],
    ColmapCameraModel.SIMPLE_DIVISION: [300.0, 320.0, 240.0, -0.1],
    ColmapCameraModel.DIVISION: [300.0, 310.0, 320.0, 240.0, -0.1],
    ColmapCameraModel.SIMPLE_FISHEYE: [300.0, 320.0, 240.0],
    ColmapCameraModel.FISHEYE: [300.0, 310.0, 320.0, 240.0],
    ColmapCameraModel.EUCM: [300.0, 310.0, 320.0, 240.0, 0.6, 1.1],
    ColmapCameraModel.EQUIRECTANGULAR: [640.0, 480.0],
    ColmapCameraModel.SKEWED_PINHOLE: [500.0, 510.0, 320.0, 240.0, 2.0],
}


def test_every_model_has_a_sample() -> None:
    """The samples cover every COLMAP model."""
    assert set(SAMPLE_PARAMETERS) == set(ColmapCameraModel)


@pytest.mark.parametrize("colmap_model", list(ColmapCameraModel))
def test_round_trip(colmap_model: ColmapCameraModel) -> None:
    """Parameters converted to a camera model and back are unchanged."""
    parameters = np.array(SAMPLE_PARAMETERS[colmap_model])
    model = colmap_model.camera_model(parameters, [640, 480])
    assert isinstance(model, colmap_model.camera_model_type)
    assert len(colmap_model.parameter_names) == len(parameters)
    np.testing.assert_allclose(
        colmap_model.parameters_of(model, [640, 480]), parameters
    )


@pytest.mark.parametrize("colmap_model", list(ColmapCameraModel))
def test_model_ids_round_trip(colmap_model: ColmapCameraModel) -> None:
    """Each model is found again by its numeric identifier."""
    assert ColmapCameraModel.from_model_id(colmap_model.model_id) is colmap_model


def test_model_ids_follow_colmap() -> None:
    """Identifiers match COLMAP's CameraModelId."""
    assert ColmapCameraModel.SIMPLE_PINHOLE.model_id == 0
    assert ColmapCameraModel.OPENCV.model_id == 4
    assert ColmapCameraModel.EQUIRECTANGULAR.model_id == 17
    assert ColmapCameraModel.SKEWED_PINHOLE.model_id == 18
    with pytest.raises(ValueError, match="Unknown"):
        _ = ColmapCameraModel.from_model_id(19)


def test_opencv_projection_matches_colmap_formula() -> None:
    """OPENCV projects like COLMAP's ImgFromCam: distortion on u / w, then f and c."""
    fx, fy, cx, cy, k1, k2, p1, p2 = SAMPLE_PARAMETERS[ColmapCameraModel.OPENCV]
    model = ColmapCameraModel.OPENCV.camera_model(
        [fx, fy, cx, cy, k1, k2, p1, p2], [640, 480]
    )
    u, v = 0.2, -0.3
    r2 = u * u + v * v
    radial = k1 * r2 + k2 * r2 * r2
    du = u * radial + 2 * p1 * u * v + p2 * (r2 + 2 * u * u)
    dv = v * radial + 2 * p2 * u * v + p1 * (r2 + 2 * v * v)
    expected = [fx * (u + du) + cx, fy * (v + dv) + cy]
    np.testing.assert_allclose(
        model.project([[u * 2.0, v * 2.0, 2.0]]).pixels, [expected]
    )


def test_batch_parameters() -> None:
    """Parameters with a leading shape give a batched camera model."""
    parameters = np.array([SAMPLE_PARAMETERS[ColmapCameraModel.PINHOLE]] * 3)
    model = ColmapCameraModel.PINHOLE.camera_model(parameters, [[640, 480]] * 3)
    assert model.leading_shape == (3,)
    np.testing.assert_allclose(
        ColmapCameraModel.PINHOLE.parameters_of(model, [640, 480]), parameters
    )


class TestRejection:
    def test_shared_focal_length_requires_equal_focal_lengths(self) -> None:
        """SIMPLE_PINHOLE cannot express distinct fx and fy."""
        model = PinholeCameraModel.create(fx=500.0, fy=510.0, cx=320.0, cy=240.0)
        with pytest.raises(ValueError, match="fx = fy"):
            _ = ColmapCameraModel.SIMPLE_PINHOLE.parameters_of(model, [640, 480])

    def test_unused_parameters_must_be_zero(self) -> None:
        """OPENCV cannot express k3, and PINHOLE cannot express skew."""
        distorted = RadialTangentialCameraModel.create(
            fx=500.0, fy=500.0, cx=320.0, cy=240.0, k3=0.1
        )
        with pytest.raises(ValueError, match="k3 = 0"):
            _ = ColmapCameraModel.OPENCV.parameters_of(distorted, [640, 480])
        skewed = PinholeCameraModel.create(
            fx=500.0, fy=500.0, cx=320.0, cy=240.0, skew=1.0
        )
        with pytest.raises(ValueError, match="skew = 0"):
            _ = ColmapCameraModel.PINHOLE.parameters_of(skewed, [640, 480])

    def test_model_type_must_match(self) -> None:
        """A fisheye model cannot be written as a perspective COLMAP model."""
        model = KannalaBrandtCameraModel.create(fx=300.0, fy=300.0, cx=320.0, cy=240.0)
        with pytest.raises(ValueError, match="KannalaBrandtCameraModel"):
            _ = ColmapCameraModel.OPENCV.parameters_of(model, [640, 480])

    def test_parameter_count_and_equirectangular_size(self) -> None:
        """Wrong parameter counts and panoramas of another size are rejected."""
        with pytest.raises(ValueError, match="shape"):
            _ = ColmapCameraModel.PINHOLE.camera_model([1.0, 2.0, 3.0], [640, 480])
        with pytest.raises(ValueError, match="image size"):
            _ = ColmapCameraModel.EQUIRECTANGULAR.camera_model(
                [640.0, 320.0], [640, 480]
            )
