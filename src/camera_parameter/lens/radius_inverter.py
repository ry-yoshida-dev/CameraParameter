from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray

from .parameter_rows import ParameterRows

type RadialMap = Callable[[FloatArray, FloatArray], tuple[FloatArray, FloatArray]]
"""Map ``(radius (K,), parameters (K or 1, E))`` to its values and derivatives (K,)."""

_STEP_TOLERANCE = 4.0 * float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class RadiusInverter:
    """
    Safeguarded Newton solver for an increasing radial map on ``[0, upper]``.

    Each point keeps a bracket ``[lower, upper]`` of its solution. A Newton step that
    leaves the bracket is replaced by bisection, or by doubling while the bracket is
    unbounded, so the iteration converges for every monotone map and quadratically
    near the root. Targets beyond the image of ``[0, upper]`` are rejected before
    iterating, and converged points leave the iteration, so a few hard points never
    slow down the rest.

    Parameters
    ----------
    maximum_iterations : int, default 100
        Iterations before a point counts as unsolved.
    tolerance : float, default 1e-9
        Largest residual, relative to the target, of a valid solution.
    step_tolerance : float, default 4 · machine epsilon
        Relative step below which a point has converged. A coarser value suffices
        for an initial guess that another solver refines.
    """

    maximum_iterations: int = 100
    tolerance: float = 1e-9
    step_tolerance: float = _STEP_TOLERANCE

    def solve(
        self,
        radial_map: RadialMap,
        targets: FloatArray,
        parameters: FloatArray,
        upper: FloatArray,
    ) -> tuple[FloatArray, BoolArray]:
        """
        Solve ``radial_map(radius) = target`` for each target.

        Parameters
        ----------
        radial_map : RadialMap
            Map that is 0 at 0 and strictly increasing on ``[0, upper]``.
        targets : FloatArray
            Target values with shape (...,).
        parameters : FloatArray
            Parameters of the map with shape (..., E), broadcasting with ``targets``.
        upper : FloatArray
            Upper end of the monotone domain, possibly infinite, broadcasting with
            ``targets``.

        Returns
        -------
        tuple[FloatArray, BoolArray]
            Radii in ``[0, upper]`` with the broadcast shape, and whether each one
            solves its equation within ``tolerance``.
        """
        is_bounded = np.isfinite(upper)
        upper_value, _ = radial_map(np.where(is_bounded, upper, 0.0), parameters)
        # A map increasing from 0 is positive at the end of its domain, so any other
        # value means that rounding put ``upper`` on or just past a pole.
        upper_value = np.where(is_bounded & (upper_value > 0.0), upper_value, np.inf)
        shape = np.broadcast_shapes(targets.shape, parameters.shape[:-1], upper.shape)
        all_targets = np.broadcast_to(targets, shape).ravel()
        all_upper = np.broadcast_to(upper, shape).ravel()
        all_upper_value = np.broadcast_to(upper_value, shape).ravel()
        rows = ParameterRows.broadcast(parameters, shape)
        radii = np.where(all_targets < all_upper, all_targets, 0.5 * all_upper)
        residuals = np.full(radii.shape, np.inf)
        active = np.flatnonzero((all_targets >= 0.0) & (all_targets <= all_upper_value))
        point_parameters = rows.select(active)
        radius = radii[active]
        target = all_targets[active]
        lower = np.zeros_like(radius)
        higher = all_upper[active]
        is_running = np.ones(active.shape, dtype=np.bool_)
        for _ in range(self.maximum_iterations):
            value, derivative = radial_map(radius, point_parameters)
            residual = value - target
            is_below = residual < 0.0
            lower = np.where(is_below, radius, lower)
            higher = np.where(is_below, higher, radius)
            with np.errstate(divide="ignore", invalid="ignore"):
                updated = radius - residual / derivative
            # A Newton step at rounding level has converged, even onto a bracket end.
            is_done = is_running & (
                (np.abs(updated - radius) <= self.step_tolerance * updated)
                | (
                    higher - lower
                    <= _STEP_TOLERANCE * np.where(higher < np.inf, higher, -1.0)
                )
            )
            is_outside = ~(is_done | ((updated > lower) & (updated < higher)))
            if np.any(is_outside):
                # Bisect a bounded bracket; double the radius while it is unbounded.
                updated = np.where(
                    is_outside,
                    np.where(
                        np.isfinite(higher),
                        0.5 * (lower + higher),
                        2.0 * np.maximum(radius, lower),
                    ),
                    updated,
                )
            if np.any(is_done):
                finished = active[is_done]
                radii[finished] = updated[is_done]
                residuals[finished] = np.abs(residual[is_done])
                is_running &= ~is_done
            radius = updated
            running_count = np.count_nonzero(is_running)
            if running_count == 0:
                break
            if 2 * running_count <= is_running.size:
                active = active[is_running]
                if point_parameters.shape[0] > 1:
                    point_parameters = point_parameters[is_running]
                radius = radius[is_running]
                target = target[is_running]
                lower = lower[is_running]
                higher = higher[is_running]
                is_running = np.ones(active.shape, dtype=np.bool_)
        unfinished = active[is_running]
        if unfinished.size > 0:
            value, _ = radial_map(
                radius[is_running],
                point_parameters
                if point_parameters.shape[0] == 1
                else point_parameters[is_running],
            )
            radii[unfinished] = radius[is_running]
            residuals[unfinished] = np.abs(value - target[is_running])
        is_valid = residuals <= self.tolerance * all_targets
        return radii.reshape(shape), is_valid.reshape(shape)
