# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Free design variables of continuous designs (#270)."""

from __future__ import annotations

from dataclasses import dataclass

from mxlpy._planned import planned, todo

__all__ = ["Free"]


@planned(270)
@dataclass(frozen=True)
class Free:
    """A free design variable with bounds, allowed in `Candidate` fields.

    `times=Free([5, 10, 20, 40], bounds=(0, 60))` frees n = len(value) sampling
    times (`min_spacing` applies), `y0={"S": Free(1.0, (0.1, 10))}` an initial
    value, `parameters={"k_in": Free(...)}` a parameter (incl. `fns_input`
    parameters) and a `Free` cell in a `protocol` a protocol value.
    `design.optimise` optimises them; `information` / `batch` raise on
    candidates that still contain one.

    Parameters
    ----------
    value
        Start value (a list for several sampling times)
    bounds
        Lower and upper bound of every value

    """

    value: float | list[float]
    bounds: tuple[float, float]

    @property
    def size(self) -> int:
        """Number of scalar design variables."""
        todo(270, self.value)
