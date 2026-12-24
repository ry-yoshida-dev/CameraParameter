# lens

## Overview

Building blocks shared by the camera models: how a ray maps to an undistorted radius, how a distortion bends normalized coordinates, and how both are inverted. Every distortion is a pure function of coordinates and a parameter array, so derivatives and central differences never rebuild a camera.

## Components

| Component | Description |
| --------- | ----------- |
| [ray_projection.py](./ray_projection.py) | `RayProjection`: perspective or equidistant (fisheye angle) mapping of camera points, with exact derivatives and inverse directions |
| [tangential_input.py](./tangential_input.py) | `TangentialInput`: whether tangential and prism terms act on undistorted or radially distorted coordinates |
| [distortion.py](./distortion.py) | `Distortion`: values, Jacobians, parameter derivatives, the radial map, its validity radius, and the default undistortion |
| [distortions/](./distortions/README.md) | Concrete distortions |
| [distorted_projection.py](./distorted_projection.py) | `DistortedProjection`: a ray projection followed by a distortion, its chain-rule derivatives, and its inverse |
| [radial_polynomial.py](./radial_polynomial.py) | `RadialPolynomial`: Horner evaluation of even polynomials in the radius, and their first positive root from batched companion matrices |
| [radius_inversion.py](./radius_inversion.py) | `RadiusInversion`: safeguarded Newton with bisection for monotone radial maps |
| [distortion_inversion.py](./distortion_inversion.py) | `DistortionInversion`: damped 2D Newton with backtracking, active-set compaction, and residual-based validity |
| [parameter_rows.py](./parameter_rows.py) | `ParameterRows`: a per-camera parameter table broadcast against points and narrowed to the points still iterating |
| [distortion_derivatives.py](./distortion_derivatives.py) | `DistortionDerivatives`: distorted values with their coordinate and parameter derivatives |
| [normalized_derivatives.py](./normalized_derivatives.py) | `NormalizedDerivatives`: normalized coordinates with their point and parameter derivatives and validity |
