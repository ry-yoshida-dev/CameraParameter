# camera_parameter

## Overview

Camera models, intrinsics, extrinsics, and full camera parameters, each for one camera or a batch. Public names are re-exported from [`__init__.py`](./__init__.py).

## Components

| Component | Description |
| --------- | ----------- |
| [camera_model.py](./camera_model.py) | `CameraModel`: parameters in one array, projection through normalized coordinates and the intrinsic matrix, its exact or finite-difference derivatives, resizing and shifting |
| [camera_models/](./camera_models/README.md) | Concrete camera models, from pinhole to fisheye and panorama |
| [distorted_camera_model.py](./distorted_camera_model.py) | `DistortedCameraModel`: base of the camera models that distort the coordinates of a ray projection |
| [derivative_method.py](./derivative_method.py) | `DerivativeMethod`: exact analytic derivatives or central differences |
| [lens/](./lens/README.md) | Ray projections, distortions as pure functions of a parameter array, and their inversion |
| [colmap_camera_model.py](./colmap_camera_model.py) | `ColmapCameraModel`: COLMAP's models, ids, and parameter conversion |
| [pixel_origin.py](./pixel_origin.py) | `PixelOrigin`: pixel center (OpenCV) or pixel corner (COLMAP) at coordinate 0 |
| [intrinsic.py](./intrinsic.py) | `Intrinsic`: camera model, image size, and pixel origin, with resizing, cropping, and fields of view |
| [intrinsics/](./intrinsics/README.md) | `SingleIntrinsic` and `BatchIntrinsic` |
| [extrinsic.py](./extrinsic.py) | `Extrinsic`: world-to-camera pose, its matrices, changes of basis, and world transforms |
| [extrinsics/](./extrinsics/README.md) | `SingleExtrinsic` and `BatchExtrinsic` |
| [camera_parameter.py](./camera_parameter.py) | `CameraParameter`: intrinsics with extrinsics, projection and its derivatives, rays, and projection matrices |
| [camera_parameters/](./camera_parameters/README.md) | `SingleCameraParameter` and `BatchCameraParameter` |
| [projected_points.py](./projected_points.py) | `ProjectedPoints`: pixels and their validity |
| [projection_jacobians.py](./projection_jacobians.py) | `ProjectionJacobians`: derivatives of pixels with respect to points and camera model parameters |
| [posed_projection_jacobians.py](./posed_projection_jacobians.py) | `PosedProjectionJacobians`: projection derivatives with rotation and translation blocks |
| [rays.py](./rays.py) | `Rays`: origins, unit directions, and their validity |
| [py.typed](./py.typed) | Marker declaring the package as typed for static analysers |
