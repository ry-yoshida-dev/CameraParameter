from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray

from .parameter_rows import ParameterRows

type DistortionMap = Callable[[FloatArray, FloatArray], FloatArray]
"""Map ``(coordinates (K, 2), parameters (K or 1, E))`` to distorted coordinates (K, 2)."""

type DistortionJacobian = Callable[
    [FloatArray, FloatArray], tuple[FloatArray, FloatArray]
]
"""Map ``(coordinates (K, 2), parameters (K or 1, E))`` to values (K, 2) and Jacobians (K, 2, 2)."""

_SQUARED_STEP_TOLERANCE = (4.0 * float(np.finfo(np.float64).eps)) ** 2
_BOUNDARY_MARGIN = 4.0 * float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class DistortionInversion:
    """
    Damped Newton solver for a two-dimensional distortion with an analytic Jacobian.

    A Newton step is taken when it lowers the residual and stays within the radius
    limit; otherwise it is halved until it does, so the iteration never diverges.
    Points leave the iteration once their step falls to rounding level or no
    shortened step lowers the residual any more, and the arrays of the remaining
    points are compacted once at most half of them still iterate, so one hard point
    never slows down the rest. A solution is valid when its residual is small
    relative to the target, it lies within the radius limit, and the Jacobian there
    has a positive determinant, so the distortion does not fold over at it.

    Parameters
    ----------
    maximum_iterations : int, default 50
        Newton iterations before a point counts as unsolved.
    maximum_halvings : int, default 30
        Halvings of one step before the point counts as stalled.
    tolerance : float, default 1e-9
        Largest residual, relative to the length of the target, of a valid solution.
    """

    maximum_iterations: int = 50
    maximum_halvings: int = 30
    tolerance: float = 1e-9

    def solve(
        self,
        distort: DistortionMap,
        jacobian: DistortionJacobian,
        targets: FloatArray,
        parameters: FloatArray,
        initial: FloatArray,
        upper: FloatArray,
        is_selected: BoolArray,
    ) -> tuple[FloatArray, BoolArray]:
        """
        Solve ``distort(coordinates) = target`` for the selected points.

        Parameters
        ----------
        distort : DistortionMap
            The distortion.
        jacobian : DistortionJacobian
            The distortion with its derivative with respect to the coordinates.
        targets : FloatArray
            Distorted coordinates with shape (..., 2).
        parameters : FloatArray
            Parameters with shape (..., E), broadcasting with the points.
        initial : FloatArray
            Initial guesses with shape S + (2,), the broadcast shape of the points.
        upper : FloatArray
            Largest valid length of the solutions, broadcasting with the points.
        is_selected : BoolArray
            Points to solve, with shape S.

        Returns
        -------
        tuple[FloatArray, BoolArray]
            Solutions with shape S + (2,), equal to ``initial`` where not selected, and
            whether each selected solution is valid, with shape S (False elsewhere).
        """
        shape = initial.shape[:-1]
        solutions = initial.reshape(-1, 2).copy()
        count = solutions.shape[0]
        all_targets = np.broadcast_to(targets, (*shape, 2)).reshape(-1, 2)
        all_upper = np.broadcast_to(upper, shape).ravel()
        squared_residuals = np.full(count, np.inf)
        determinants = np.zeros(count)
        selected = np.flatnonzero(is_selected)
        rows = ParameterRows.broadcast(parameters, shape)
        # None stands for every point in order, which spares gathers and scatters.
        active: IndexArray | None = None if selected.size == count else selected
        point_parameters = rows.select(selected)
        coordinates = self._take(solutions, active)
        target = self._take(all_targets, active)
        squared_limit = self._take(all_upper, active) ** 2
        values, derivatives = jacobian(coordinates, point_parameters)
        residual = values - target
        squared_residual = self._squared_lengths(residual)
        # Results of finished points, aligned with the current arrays until scattered.
        record_coordinates = np.empty_like(coordinates)
        record_squared = np.empty_like(squared_residual)
        record_determinants = np.empty_like(squared_residual)
        is_running = np.ones(squared_residual.shape, dtype=np.bool_)
        for _ in range(self.maximum_iterations):
            step = self._newton_step(derivatives, residual)
            # A step at rounding level has converged and needs no line search.
            is_converged = is_running & (
                self._squared_lengths(step)
                <= _SQUARED_STEP_TOLERANCE * self._squared_lengths(coordinates)
            )
            if np.any(is_converged):
                np.copyto(
                    record_coordinates,
                    coordinates + step,
                    where=is_converged[:, np.newaxis],
                )
                np.copyto(record_squared, squared_residual, where=is_converged)
                np.copyto(
                    record_determinants,
                    self._determinants(derivatives),
                    where=is_converged,
                )
                is_running &= ~is_converged
            running_count = np.count_nonzero(is_running)
            if running_count == 0:
                break
            if 2 * running_count <= is_running.size:
                is_finished = ~is_running
                self._scatter(solutions, active, is_finished, record_coordinates)
                self._scatter(squared_residuals, active, is_finished, record_squared)
                self._scatter(determinants, active, is_finished, record_determinants)
                active = (
                    np.flatnonzero(is_running) if active is None else active[is_running]
                )
                if point_parameters.shape[0] > 1:
                    point_parameters = point_parameters[is_running]
                coordinates = coordinates[is_running]
                target = target[is_running]
                squared_limit = squared_limit[is_running]
                squared_residual = squared_residual[is_running]
                derivatives = derivatives[is_running]
                step = step[is_running]
                record_coordinates = record_coordinates[is_running]
                record_squared = record_squared[is_running]
                record_determinants = record_determinants[is_running]
                is_running = np.ones(running_count, dtype=np.bool_)
            step = self._clamp(coordinates, step, squared_limit)
            candidate = coordinates + step
            values, candidate_derivatives = jacobian(candidate, point_parameters)
            candidate_residual = values - target
            candidate_squared = self._squared_lengths(candidate_residual)
            is_better = (candidate_squared < squared_residual) & (
                self._squared_lengths(candidate) <= squared_limit
            )
            rejected = np.flatnonzero(is_running & ~is_better)
            if rejected.size > 0:
                shortened, is_found = self._backtrack(
                    distort,
                    coordinates[rejected],
                    step[rejected],
                    target[rejected],
                    squared_limit[rejected],
                    squared_residual[rejected],
                    point_parameters
                    if point_parameters.shape[0] == 1
                    else point_parameters[rejected],
                )
                found = rejected[is_found]
                if found.size > 0:
                    found_values, found_derivatives = jacobian(
                        shortened[is_found],
                        point_parameters
                        if point_parameters.shape[0] == 1
                        else point_parameters[found],
                    )
                    candidate[found] = shortened[is_found]
                    candidate_derivatives[found] = found_derivatives
                    candidate_residual[found] = found_values - target[found]
                    candidate_squared[found] = self._squared_lengths(
                        candidate_residual[found]
                    )
                    is_better[found] = True
            # Points that no shortened step improves have stalled at their best point.
            is_stalled = is_running & ~is_better
            if np.any(is_stalled):
                np.copyto(
                    record_coordinates, coordinates, where=is_stalled[:, np.newaxis]
                )
                np.copyto(record_squared, squared_residual, where=is_stalled)
                np.copyto(
                    record_determinants,
                    self._determinants(derivatives),
                    where=is_stalled,
                )
                is_running &= ~is_stalled
            coordinates = candidate
            residual = candidate_residual
            squared_residual = candidate_squared
            derivatives = candidate_derivatives
        if np.any(is_running):
            np.copyto(record_coordinates, coordinates, where=is_running[:, np.newaxis])
            np.copyto(record_squared, squared_residual, where=is_running)
            np.copyto(
                record_determinants, self._determinants(derivatives), where=is_running
            )
        is_everything = np.ones(record_squared.shape, dtype=np.bool_)
        self._scatter(solutions, active, is_everything, record_coordinates)
        self._scatter(squared_residuals, active, is_everything, record_squared)
        self._scatter(determinants, active, is_everything, record_determinants)
        squared_targets = self._squared_lengths(all_targets)
        is_valid = (
            is_selected.ravel()
            & (squared_residuals <= self.tolerance**2 * squared_targets)
            & (squared_targets < np.inf)
            & (determinants > 0.0)
            & (self._squared_lengths(solutions) <= all_upper**2)
        )
        return solutions.reshape((*shape, 2)), is_valid.reshape(shape)

    @staticmethod
    def _clamp(
        coordinates: FloatArray, step: FloatArray, squared_limit: FloatArray
    ) -> FloatArray:
        """
        Shorten steps that leave the radius limit so that they end on its boundary.

        A point on the boundary whose Newton step points outward then gets a zero
        step and stalls at once, instead of creeping along the boundary.
        """
        is_outside = (
            DistortionInversion._squared_lengths(coordinates + step) > squared_limit
        )
        if not np.any(is_outside):
            return step
        outside = np.flatnonzero(is_outside)
        start = coordinates[outside]
        direction = step[outside]
        # Smallest positive root of |start + t·direction|² = limit², written without cancellation.
        quadratic = DistortionInversion._squared_lengths(direction)
        half_linear = start[:, 0] * direction[:, 0] + start[:, 1] * direction[:, 1]
        constant = np.minimum(
            DistortionInversion._squared_lengths(start) - squared_limit[outside], 0.0
        )
        root = np.sqrt(half_linear * half_linear - quadratic * constant)
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = -constant / (half_linear + root)
        fraction = np.where(np.isfinite(fraction), fraction, 0.0) * (
            1.0 - _BOUNDARY_MARGIN
        )
        clamped = step.copy()
        clamped[outside] = direction * fraction[:, np.newaxis]
        return clamped

    @staticmethod
    def _take(array: FloatArray, active: IndexArray | None) -> FloatArray:
        """Return the rows of ``array`` at ``active``, or ``array`` itself for every row."""
        return array if active is None else array[active]

    @staticmethod
    def _scatter(
        destination: FloatArray,
        active: IndexArray | None,
        is_written: BoolArray,
        values: FloatArray,
    ) -> None:
        """Write ``values[is_written]`` to the rows of ``destination`` they belong to."""
        if active is None:
            if np.all(is_written):
                destination[...] = values
            else:
                destination[is_written] = values[is_written]
        else:
            destination[active[is_written]] = values[is_written]

    def _backtrack(
        self,
        distort: DistortionMap,
        coordinates: FloatArray,
        step: FloatArray,
        target: FloatArray,
        squared_limit: FloatArray,
        squared_residual: FloatArray,
        parameters: FloatArray,
    ) -> tuple[FloatArray, BoolArray]:
        """Halve rejected steps until they lower the residual within the limit."""
        shortened = coordinates.copy()
        is_found = np.zeros(squared_residual.shape, dtype=np.bool_)
        pending: IndexArray = np.flatnonzero(np.all(np.isfinite(step), axis=-1))
        fraction = 0.5
        for _ in range(self.maximum_halvings):
            if pending.size == 0:
                break
            candidate = coordinates[pending] + fraction * step[pending]
            values = distort(
                candidate,
                parameters if parameters.shape[0] == 1 else parameters[pending],
            )
            is_better = (
                self._squared_lengths(values - target[pending])
                < squared_residual[pending]
            ) & (self._squared_lengths(candidate) <= squared_limit[pending])
            better = pending[is_better]
            shortened[better] = candidate[is_better]
            is_found[better] = True
            pending = pending[~is_better]
            fraction *= 0.5
        return shortened, is_found

    @staticmethod
    def _newton_step(derivatives: FloatArray, residual: FloatArray) -> FloatArray:
        """Return ``-J⁻¹ residual`` by the adjugate of each 2x2 Jacobian."""
        a = derivatives[:, 0, 0]
        b = derivatives[:, 0, 1]
        c = derivatives[:, 1, 0]
        d = derivatives[:, 1, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse_determinant = 1.0 / (a * d - b * c)
        step = np.empty_like(residual)
        step[:, 0] = (b * residual[:, 1] - d * residual[:, 0]) * inverse_determinant
        step[:, 1] = (c * residual[:, 0] - a * residual[:, 1]) * inverse_determinant
        return step

    @staticmethod
    def _determinants(derivatives: FloatArray) -> FloatArray:
        """Return the determinants of 2x2 matrices with shape (K, 2, 2)."""
        return (
            derivatives[:, 0, 0] * derivatives[:, 1, 1]
            - derivatives[:, 0, 1] * derivatives[:, 1, 0]
        )

    @staticmethod
    def _squared_lengths(vectors: FloatArray) -> FloatArray:
        """Return the squared lengths of vectors with shape (K, 2)."""
        return vectors[:, 0] * vectors[:, 0] + vectors[:, 1] * vectors[:, 1]
