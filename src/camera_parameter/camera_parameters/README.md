# camera_parameters

## Overview

Concrete `CameraParameter` classes for one camera or N cameras.

## Components

| Component | Description |
| --------- | ----------- |
| [single.py](./single.py) | `SingleCameraParameter`: one camera, with decomposition of a projection matrix |
| [batch.py](./batch.py) | `BatchCameraParameter`: N cameras, with gathering, decomposition, indexing, and iteration |
