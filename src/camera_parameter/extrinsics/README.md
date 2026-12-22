# extrinsics

## Overview

Concrete `Extrinsic` classes for one camera or N cameras sharing a handedness.

## Components

| Component | Description |
| --------- | ----------- |
| [single.py](./single.py) | `SingleExtrinsic`: one pose, with creation from matrices, camera-to-world poses, and look-at |
| [batch.py](./batch.py) | `BatchExtrinsic`: N poses, with gathering, creation from matrices, indexing, and iteration |
