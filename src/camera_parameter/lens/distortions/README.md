# distortions

## Overview

Concrete `Distortion` classes. Each reads its coefficients from columns of the camera's parameter array, given by indices fixed when the camera model class is defined.

## Components

| Component | Description |
| --------- | ----------- |
| [radial_tangential.py](./radial_tangential.py) | `RadialTangentialDistortion`: rational radial polynomial with optional tangential and thin prism terms (OpenCV, Kannala-Brandt, COLMAP's thin prism fisheye models) |
| [field_of_view.py](./field_of_view.py) | `FieldOfViewDistortion`: field-of-view distortion with a closed-form inverse and an exact derivative in ω |
