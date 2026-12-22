# intrinsics

## Overview

Concrete `Intrinsic` classes for one camera or N cameras sharing a camera model type and pixel origin.

## Components

| Component | Description |
| --------- | ----------- |
| [single.py](./single.py) | `SingleIntrinsic`: one camera, with creation from a field of view or COLMAP and sampling maps for undistortion |
| [batch.py](./batch.py) | `BatchIntrinsic`: N cameras, with gathering, indexing, and iteration |
