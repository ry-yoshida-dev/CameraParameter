from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import FloatArray, IndexArray


@dataclass(frozen=True)
class ParameterRows:
    """
    Parameters of each point of a flattened batch, gathered only for the points asked for.

    Iterative solvers drop points as they finish, so they need the parameters of the
    remaining points only. Materializing one row per point up front would copy the
    parameters of a single camera M times; this keeps one row per camera instead.

    Parameters
    ----------
    table : FloatArray
        Distinct parameter rows with shape (R, E).
    rows : IndexArray
        Row of ``table`` for each flattened point, with shape (K,).
    """

    table: FloatArray
    rows: IndexArray

    @classmethod
    def broadcast(cls, parameters: FloatArray, shape: tuple[int, ...]) -> ParameterRows:
        """
        Spread parameters with shape (..., E) over points of shape ``shape``.

        Parameters
        ----------
        parameters : FloatArray
            Parameters whose leading shape broadcasts to ``shape``.
        shape : tuple[int, ...]
            Shape of the batch of points before flattening.
        """
        leading = parameters.shape[:-1]
        # NumPy types shapes as tuple[Any, ...].
        width = cast(int, parameters.shape[-1])
        table = parameters.reshape((-1, width))
        rows = np.broadcast_to(
            np.arange(table.shape[0]).reshape(leading), shape
        ).ravel()
        return cls(table=table, rows=rows)

    def select(self, indices: IndexArray) -> FloatArray:
        """
        Return the parameters of the flattened points ``indices``.

        Parameters
        ----------
        indices : IndexArray
            Flattened point indices with shape (K,).

        Returns
        -------
        FloatArray
            Parameters with shape (K, E), or (1, E) when every point shares one row.
        """
        if self.table.shape[0] == 1:
            return self.table
        return self.table[self.rows[indices]]
