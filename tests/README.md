# tests

## Overview

Pytest suite for the `camera_parameter` package.

## Components

| Component | Description |
|-----------|-------------|
| [conftest.py](./conftest.py) | Every camera model with typical parameters, and points in front of the camera |
| [test_camera_model.py](./test_camera_model.py) | Round trips of every model, known projections, parameters, and OpenCV conversion |
| [test_colmap_camera_model.py](./test_colmap_camera_model.py) | Round trips and ids of every COLMAP model, COLMAP's formula, and rejection of inexact conversions |
| [test_intrinsic.py](./test_intrinsic.py) | Validation, fields of view, resizing, cropping, pixel origins, sampling maps, COLMAP, and batches |
| [test_extrinsic.py](./test_extrinsic.py) | Matrices, look-at, changes of basis and handedness, world transforms, relative poses, and batches |
| [test_camera_parameter.py](./test_camera_parameter.py) | Projection, rays, projection matrix decomposition, and batches |
| [test_projection_jacobians.py](./test_projection_jacobians.py) | Analytic derivatives against fourth-order differences, central differences, the optical axis, parameter bounds, and pose blocks |
| [test_validity_domain.py](./test_validity_domain.py) | Fold-over and pole limits, 2D round trips, scale invariance, wild pixels, and batch independence |
| [test_lens.py](./test_lens.py) | Ray projections, radial polynomials, distortions, and their inversion solvers |
