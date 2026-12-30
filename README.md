# CameraParameter

## Overview

`camera_parameter` holds camera calibration as arrays for photogrammetry and 3D Gaussian Splatting: intrinsics, extrinsics, and both together, for one camera or a batch of N cameras. They convert between matrices, camera models, COLMAP parameters, pixel origins, and axis conventions.

- **Intrinsics**: a camera model, the image size, and the pixel origin (OpenCV's pixel center or COLMAP's pixel corner). Resizing, cropping, and changing the origin keep the model consistent.
- **Extrinsics**: the world-to-camera rotation and translation. The rotation is a [handedness-rotation](https://github.com/ry-yoshida-dev/HandednessRotation) rotation in any representation, tagged with the `CoordinateHandedness` of [cartesian-axis-3d](https://github.com/ry-yoshida-dev/CartesianAxis3D). Changes of basis flip that tag when they reflect the frames.
- **Camera parameters**: projection, unprojection to world rays, and decomposition of projection matrices.
- **Derivatives**: Jacobians of the projection with respect to points, camera model parameters, and the pose, for bundle adjustment and uncertainty propagation. Every model is differentiated exactly in one pass; `DerivativeMethod.CENTRAL_DIFFERENCE` stays available for verification.
- **Validity domains**: each camera caches where its projection is one-to-one (the radius or angle where the distortion folds over, the rational pole, the unified model's fold), so projection and unprojection report points outside it as invalid.

| Camera model | COLMAP models |
| --- | --- |
| `PinholeCameraModel` | SIMPLE_PINHOLE, PINHOLE, SKEWED_PINHOLE |
| `RadialTangentialCameraModel` (OpenCV) | SIMPLE_RADIAL, RADIAL, OPENCV, FULL_OPENCV |
| `KannalaBrandtCameraModel` (OpenCV fisheye) | OPENCV_FISHEYE, SIMPLE_RADIAL_FISHEYE, RADIAL_FISHEYE, SIMPLE_FISHEYE, FISHEYE |
| `FieldOfViewCameraModel` | FOV |
| `ThinPrismFisheyeCameraModel` | THIN_PRISM_FISHEYE |
| `RadTanThinPrismFisheyeCameraModel` | RAD_TAN_THIN_PRISM_FISHEYE |
| `DivisionCameraModel` | SIMPLE_DIVISION, DIVISION |
| `UnifiedCameraModel` (EUCM) | EUCM |
| `EquirectangularCameraModel` | EQUIRECTANGULAR |

## Changes

- **Unreleased**: `field_of_view` is right where the principal point lies outside the image, and NaN where an edge lies outside the model's domain. Fixed: unprojection of rational distortions with a pole, `change_basis` with one basis per camera, projection matrices of small scale, the edges of panoramas, derivatives of an empty batch, and central differences at points close to the camera.
- **0.3.1**: `CameraModel.parameter_validity` reports per camera, without raising, whether parameters are valid for a model.
- **0.3.0**: `jacobians` takes `method` and `relative_step` as keyword-only arguments, and `CameraParameter.jacobians` returns `PosedProjectionJacobians` with rotation and translation blocks. Ray origins from `CameraModel.unproject` are read-only views.

## Installation

```bash
pip install .
```

## Usage

```python
import numpy as np
from rotation import Quaternion, QuaternionFormat, RotationMatrices

from camera_parameter import (
    BatchCameraParameter,
    ColmapCameraModel,
    CoordinateHandedness,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from handedness_rotation import SingleHandedRotation

# One COLMAP camera and image.
intrinsic = SingleIntrinsic.from_colmap(
    ColmapCameraModel.OPENCV,
    [500.0, 500.0, 320.0, 240.0, -0.1, 0.01, 0.0, 0.0],
    (640, 480),
)
extrinsic = SingleExtrinsic(
    rotation=SingleHandedRotation(
        rotation=Quaternion(
            value=np.array([1.0, 0.0, 0.0, 0.0]), format=QuaternionFormat.WXYZ
        ),
        coordinate_handedness=CoordinateHandedness.RIGHT,
    ),
    translation=np.array([0.0, 0.0, 4.0]),
)
camera = SingleCameraParameter(intrinsic=intrinsic, extrinsic=extrinsic)

pixels = camera.project([[0.1, 0.2, 0.0]]).pixels
rays = camera.unproject(pixels)  # world rays through the pixels
# Derivatives: (1, 2, 3) for the point, (1, 2, 17) for the model parameters,
# and (1, 2, 3) each for the rotation and translation.
jacobians = camera.jacobians([[0.1, 0.2, 0.0]])
half = camera.resize((320, 240))

# N cameras, vectorized.
cameras = BatchCameraParameter.from_cameras([camera, half], RotationMatrices)
world_to_camera = cameras.extrinsic.matrix  # (2, 4, 4)
opengl = cameras.extrinsic.change_basis(camera_basis=np.diag([1.0, -1.0, -1.0]))
```
