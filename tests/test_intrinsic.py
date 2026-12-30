"""Tests for SingleIntrinsic and BatchIntrinsic."""

from __future__ import annotations

import math

import numpy as np
import pytest

from camera_parameter import (
    BatchIntrinsic,
    CameraModel,
    ColmapCameraModel,
    EquirectangularCameraModel,
    KannalaBrandtCameraModel,
    PinholeCameraModel,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleIntrinsic,
)


def _pinhole(
    origin: PixelOrigin = PixelOrigin.CENTER,
) -> SingleIntrinsic[PinholeCameraModel]:
    return SingleIntrinsic(
        camera_model=PinholeCameraModel.create(fx=500.0, fy=500.0, cx=319.5, cy=239.5),
        image_size=np.array([640, 480]),
        pixel_origin=origin,
    )


class TestValidation:
    def test_rejects_invalid_image_sizes(self) -> None:
        """Image sizes must be positive integers of shape (2,) for one camera."""
        with pytest.raises(ValueError, match="integers"):
            _ = SingleIntrinsic.image_size_array([np.inf, 480.0])
        model = PinholeCameraModel.create(fx=1.0, fy=1.0, cx=0.0, cy=0.0)
        for size, message in (
            ([640.5, 480], "integers"),
            ([0, 480], "positive"),
            ([640, 480, 1], "shape"),
        ):
            with pytest.raises(ValueError, match=message):
                _ = SingleIntrinsic(
                    camera_model=model,
                    image_size=np.array(size),
                    pixel_origin=PixelOrigin.CENTER,
                )

    def test_single_rejects_batched_model(self) -> None:
        """A SingleIntrinsic needs a model of one camera, and a batch needs N cameras."""
        model = PinholeCameraModel.create(fx=[1.0, 2.0], fy=1.0, cx=0.0, cy=0.0)
        with pytest.raises(ValueError, match="one camera"):
            _ = SingleIntrinsic(
                camera_model=model,
                image_size=np.array([[2, 2]] * 2),
                pixel_origin=PixelOrigin.CENTER,
            )
        with pytest.raises(ValueError, match="N cameras"):
            _ = BatchIntrinsic(
                camera_model=PinholeCameraModel.create(fx=1.0, fy=1.0, cx=0.0, cy=0.0),
                image_size=np.array([2, 2]),
                pixel_origin=PixelOrigin.CENTER,
            )


class TestFieldOfView:
    def test_from_field_of_view_round_trips(self) -> None:
        """Fields of view of the created intrinsics are the requested ones."""
        intrinsic = SingleIntrinsic.from_field_of_view(
            math.radians(60.0),
            image_size=(640, 480),
            pixel_origin=PixelOrigin.CORNER,
            vertical=math.radians(50.0),
        )
        np.testing.assert_allclose(
            intrinsic.field_of_view, [math.radians(60.0), math.radians(50.0)]
        )
        np.testing.assert_allclose(
            [intrinsic.camera_model.cx, intrinsic.camera_model.cy], [320.0, 240.0]
        )

    def test_fisheye_field_of_view_exceeds_180_degrees(self) -> None:
        """An equidistant fisheye whose image reaches 100 degrees off axis sees 200 degrees."""
        focal = 320.0 / math.radians(100.0)
        intrinsic = SingleIntrinsic(
            camera_model=KannalaBrandtCameraModel.create(
                fx=focal, fy=focal, cx=320.0, cy=320.0
            ),
            image_size=np.array([640, 640]),
            pixel_origin=PixelOrigin.CORNER,
        )
        np.testing.assert_allclose(intrinsic.field_of_view, [math.radians(200.0)] * 2)

    def test_crop_beside_the_principal_point(self) -> None:
        """A crop sees the difference of the angles of its edges, not their sum."""
        cropped = _pinhole().crop((480, 0), (160, 480))
        fx = float(cropped.camera_model.fx)
        np.testing.assert_allclose(
            cropped.field_of_view[:1], [math.atan(320.0 / fx) - math.atan(160.0 / fx)]
        )
        panorama = SingleIntrinsic(
            camera_model=EquirectangularCameraModel.from_image_size(
                width=4096, height=2048
            ),
            image_size=np.array([4096, 2048]),
            pixel_origin=PixelOrigin.CORNER,
        )
        np.testing.assert_allclose(
            panorama.crop((3072, 1536), (1024, 512)).field_of_view,
            [math.pi / 2.0, math.pi / 4.0],
        )

    def test_edges_outside_the_model_domain_are_nan(self) -> None:
        """No angle is reported for an edge that no ray reaches."""
        intrinsic = SingleIntrinsic(
            camera_model=RadialTangentialCameraModel.create(
                fx=300.0, fy=300.0, cx=320.0, cy=240.0, k1=-0.2
            ),
            image_size=np.array([640, 480]),
            pixel_origin=PixelOrigin.CORNER,
        )
        assert np.isnan(intrinsic.field_of_view).tolist() == [True, False]

    def test_rejects_invalid_angles(self) -> None:
        """Fields of view outside (0, π) are rejected."""
        with pytest.raises(ValueError, match="field of view"):
            _ = SingleIntrinsic.from_field_of_view(
                np.pi, image_size=(640, 480), pixel_origin=PixelOrigin.CENTER
            )


class TestImageOperations:
    @pytest.mark.parametrize("origin", list(PixelOrigin))
    def test_resize_keeps_image_corners(self, origin: PixelOrigin) -> None:
        """The outer corners of the image map to the outer corners of the resized image."""
        intrinsic = _pinhole(origin)
        resized = intrinsic.resize((320, 240))
        corner = origin.corner_offset
        ray = intrinsic.unproject([[corner + 640.0, corner + 480.0]]).directions
        np.testing.assert_allclose(
            resized.project(ray).pixels, [[corner + 320.0, corner + 240.0]]
        )
        assert resized.image_size.tolist() == [320, 240]

    def test_crop_shifts_the_principal_point(self) -> None:
        """Cropping moves pixels by the offset and changes the size."""
        cropped = _pinhole().crop((100, 50), (200, 100))
        np.testing.assert_allclose(
            [cropped.camera_model.cx, cropped.camera_model.cy], [219.5, 189.5]
        )
        assert cropped.image_size.tolist() == [200, 100]

    def test_with_pixel_origin(self) -> None:
        """Changing to the corner origin adds half a pixel, and back restores it."""
        corner = _pinhole().with_pixel_origin(PixelOrigin.CORNER)
        np.testing.assert_allclose(
            [corner.camera_model.cx, corner.camera_model.cy], [320.0, 240.0]
        )
        np.testing.assert_allclose(
            corner.with_pixel_origin(PixelOrigin.CENTER).camera_model.parameters,
            _pinhole().camera_model.parameters,
        )

    def test_contains(self) -> None:
        """Pixels inside the image span of the origin are contained."""
        intrinsic = _pinhole()
        inside = intrinsic.contains(
            [[-0.5, -0.5], [639.4, 479.4], [639.5, 0.0], [-0.6, 0.0]]
        )
        assert inside.tolist() == [True, True, False, False]

    def test_sampling_map_of_itself_is_the_pixel_grid(self) -> None:
        """Sampling an image of the same camera returns every pixel center."""
        intrinsic = SingleIntrinsic(
            camera_model=RadialTangentialCameraModel.create(
                fx=50.0, fy=50.0, cx=15.5, cy=11.5, k1=-0.1
            ),
            image_size=np.array([32, 24]),
            pixel_origin=PixelOrigin.CENTER,
        )
        coordinates, is_valid = intrinsic.sampling_map(intrinsic)
        assert coordinates.shape == (24, 32, 2)
        assert np.all(is_valid)
        np.testing.assert_allclose(coordinates[3, 5, :], [5.0, 3.0], atol=1e-9)

    def test_undistortion_map(self) -> None:
        """A pinhole target samples a distorted source where the same ray lands."""
        source = SingleIntrinsic(
            camera_model=RadialTangentialCameraModel.create(
                fx=50.0, fy=50.0, cx=15.5, cy=11.5, k1=-0.2
            ),
            image_size=np.array([32, 24]),
            pixel_origin=PixelOrigin.CENTER,
        )
        target = source.with_camera_model(
            PinholeCameraModel.create(fx=40.0, fy=40.0, cx=15.5, cy=11.5)
        )
        coordinates, is_valid = target.sampling_map(source)
        assert np.all(is_valid[6:18, 8:24])
        expected = source.project(target.unproject([[9.0, 4.0]]).directions).pixels
        np.testing.assert_allclose(coordinates[4, 9, :], expected[0, ...])


class TestColmap:
    def test_round_trip_keeps_the_pixel_origin(self) -> None:
        """COLMAP parameters are in the corner origin, whatever the intrinsic uses."""
        intrinsic = _pinhole(PixelOrigin.CENTER)
        parameters = intrinsic.to_colmap(ColmapCameraModel.SIMPLE_PINHOLE)
        np.testing.assert_allclose(parameters, [500.0, 320.0, 240.0])
        restored = SingleIntrinsic.from_colmap(
            ColmapCameraModel.SIMPLE_PINHOLE, parameters, (640, 480)
        )
        assert restored.pixel_origin is PixelOrigin.CORNER
        np.testing.assert_allclose(
            restored.with_pixel_origin(PixelOrigin.CENTER).matrix, intrinsic.matrix
        )


class TestBatch:
    def test_gather_index_and_iterate(self) -> None:
        """Single intrinsics gather into a batch that indexes back."""
        first = _pinhole()
        second = first.resize((320, 240))
        batch = BatchIntrinsic.from_intrinsics([first, second])
        assert len(batch) == 2
        assert batch.image_size.tolist() == [[640, 480], [320, 240]]
        np.testing.assert_allclose(batch[1].matrix, second.matrix)
        assert len(batch[np.array([True, False])]) == 1
        assert [intrinsic.width.tolist() for intrinsic in batch] == [640, 320]

    def test_batch_operations_are_vectorized(self) -> None:
        """Resizing a batch resizes each camera."""
        batch = BatchIntrinsic.from_intrinsics([_pinhole(), _pinhole()])
        resized = batch.resize([[320, 240], [160, 120]])
        np.testing.assert_allclose(resized.camera_model.fx, [250.0, 125.0])
        np.testing.assert_allclose(
            batch.field_of_view[0, ...], _pinhole().field_of_view
        )

    def test_gather_rejects_mixed_models(self) -> None:
        """Models of different types cannot share a batch."""
        fisheye = SingleIntrinsic(
            camera_model=KannalaBrandtCameraModel.create(
                fx=1.0, fy=1.0, cx=0.0, cy=0.0
            ),
            image_size=np.array([2, 2]),
            pixel_origin=PixelOrigin.CENTER,
        )
        mixed: list[SingleIntrinsic[CameraModel]] = [_pinhole(), fisheye]
        with pytest.raises(ValueError, match="types differ"):
            _ = BatchIntrinsic.from_intrinsics(mixed)
        empty: list[SingleIntrinsic[CameraModel]] = []
        with pytest.raises(ValueError, match="at least one"):
            _ = BatchIntrinsic.from_intrinsics(empty)

    def test_colmap_batch(self) -> None:
        """N COLMAP cameras of one model form a batch."""
        batch = BatchIntrinsic.from_colmap(
            ColmapCameraModel.PINHOLE,
            [[500.0, 500.0, 320.0, 240.0]] * 2,
            [[640, 480]] * 2,
        )
        assert len(batch) == 2
        np.testing.assert_allclose(
            batch.to_colmap(ColmapCameraModel.PINHOLE),
            [[500.0, 500.0, 320.0, 240.0]] * 2,
        )
