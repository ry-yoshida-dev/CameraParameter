from __future__ import annotations

from enum import Enum


class DerivativeMethod(Enum):
    """
    How the derivatives of a projection are computed.

    Attributes
    ----------
    ANALYTIC : DerivativeMethod
        Closed-form derivatives of every camera model, computed in one pass with the
        projection. Exact to rounding, including on the optical axis and at parameter
        bounds, and the fastest. The default.
    CENTRAL_DIFFERENCE : DerivativeMethod
        Central differences of the map to normalized coordinates, with steps relative
        to each point and parameter. Costs 6 + 2E projections and carries a truncation
        error of about the squared step, so it serves to verify the analytic
        derivatives rather than to replace them.
    """

    ANALYTIC = "analytic"
    CENTRAL_DIFFERENCE = "central_difference"

    @property
    def is_exact(self) -> bool:
        """
        Whether the derivatives are exact up to rounding.

        Returns
        -------
        bool
            ``False`` only for ``CENTRAL_DIFFERENCE``.
        """
        return self is not DerivativeMethod.CENTRAL_DIFFERENCE
