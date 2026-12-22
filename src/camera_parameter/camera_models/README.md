# camera_models

## Overview

Concrete `CameraModel` classes. Each stores `fx, fy, cx, cy, skew` followed by its own parameters, and differs only in how a camera point maps to normalized coordinates.

## Components

| Component | Description |
| --------- | ----------- |
| [pinhole.py](./pinhole.py) | `PinholeCameraModel`: perspective projection without distortion |
| [radial_tangential.py](./radial_tangential.py) | `RadialTangentialCameraModel`: OpenCV's rational radial, tangential, and thin prism distortion |
| [kannala_brandt.py](./kannala_brandt.py) | `KannalaBrandtCameraModel`: fisheye polynomial in the angle of incidence (OpenCV fisheye) |
| [field_of_view.py](./field_of_view.py) | `FieldOfViewCameraModel`: field-of-view distortion with a closed-form inverse |
| [thin_prism_fisheye.py](./thin_prism_fisheye.py) | `ThinPrismFisheyeCameraModel`: COLMAP's THIN_PRISM_FISHEYE |
| [rad_tan_thin_prism_fisheye.py](./rad_tan_thin_prism_fisheye.py) | `RadTanThinPrismFisheyeCameraModel`: COLMAP's RAD_TAN_THIN_PRISM_FISHEYE |
| [division.py](./division.py) | `DivisionCameraModel`: one-parameter division model |
| [unified.py](./unified.py) | `UnifiedCameraModel`: enhanced unified camera model (EUCM) |
| [equirectangular.py](./equirectangular.py) | `EquirectangularCameraModel`: longitude and latitude panorama |

## Examples

```python
from camera_parameter.camera_models import KannalaBrandtCameraModel

model = KannalaBrandtCameraModel.from_opencv(camera_matrix, distortion_coefficients)
rays = model.unproject([[100.0, 200.0]])  # unit directions, also beyond 90 degrees
```
