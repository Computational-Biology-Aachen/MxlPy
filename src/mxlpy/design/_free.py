# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Free design variables of continuous designs (#270)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mxlpy.fit.abstract import Setting

__all__ = ["Free"]


@dataclass(frozen=True)
class Free:
    """A free design variable with bounds, allowed in `Candidate` fields.

    `times=Free([5, 10, 20, 40], bounds=(0, 60))` frees n = len(value) sampling
    times (`min_spacing` applies), `y0={"S": Free(1.0, (0.1, 10))}` an initial
    value, `parameters={"k_in": Free(...)}` a parameter (incl. `fns_input`
    parameters), a `Free` cell in a `protocol` a protocol value, and a
    `Free` in a protocol's index a step duration (switch times, #288 Phase
    3b): with one there, the index holds every step's duration (fixed ones
    as numbers / Timedeltas, in seconds) instead of its end, and the steps
    end at their cumulative sums. Free durations need a lower bound >= 0, and
    >= `min_spacing` in a `Candidate` that sets one.
    `design.optimise` optimises them; `information` / `batch` raise on
    candidates that still contain one.

    In `times` a float is one free sampling time and a list several; `y0`,
    `parameters` and protocol cells take a float only.

    Parameters
    ----------
    value
        Start value (a list for several sampling times: non-empty and
        strictly increasing)
    bounds
        Lower and upper bound of every value (finite, lower < upper)

    """

    value: float | list[float]
    bounds: tuple[float, float]

    def __post_init__(self) -> None:
        """Check the bounds and that the value lies within them."""
        if len(self.bounds) != 2:  # noqa: PLR2004
            msg = f"Free bounds must be (lower, upper), got {self.bounds!r}"
            raise ValueError(msg)
        lo, hi = (float(b) for b in self.bounds)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            msg = f"Free bounds must be finite with lower < upper, got {self.bounds!r}"
            raise ValueError(msg)
        object.__setattr__(self, "bounds", (lo, hi))
        if isinstance(self.value, (list, tuple, np.ndarray)):
            values = [float(v) for v in np.asarray(self.value, dtype=float).ravel()]
            if not values:
                msg = "A Free list value must not be empty"
                raise ValueError(msg)
            if (np.diff(values) <= 0).any():
                msg = f"A Free list value must be strictly increasing, got {values}"
                raise ValueError(msg)
            value: float | list[float] = values
        else:
            values = [float(self.value)]
            value = values[0]
        if not all(math.isfinite(v) and lo <= v <= hi for v in values):
            msg = f"Free value {value!r} must be finite and within the bounds {self.bounds}"
            raise ValueError(msg)
        object.__setattr__(self, "value", value)

    @property
    def size(self) -> int:
        """Number of scalar design variables."""
        return len(self.value) if isinstance(self.value, list) else 1


type _Location = (
    tuple[Literal["times"]]
    | tuple[Literal["y0", "parameters"], str]
    | tuple[Literal["protocol"], int, int]
    | tuple[Literal["durations"], int]
)
"""Where a free variable sits: `times`, a y0 / parameters key, a protocol cell (row, column), a step duration (row)."""


def _free_locations(setting: Setting) -> list[tuple[str, _Location, Free]]:
    """(path, location, free variable) of a setting, in a fixed order.

    Paths: `times`, `y0.<name>`, `parameters.<name>`,
    `protocol.<column>[<row>]` and `durations.<row>` (rows by position).
    """
    out: list[tuple[str, _Location, Free]] = []
    times: Any = getattr(setting, "times", None)
    if isinstance(times, Free):
        out.append(("times", ("times",), times))
    for field in ("y0", "parameters"):
        values: Mapping[str, Any] = getattr(setting, field) or {}
        out.extend(
            (f"{field}.{k}", (field, k), v)
            for k, v in values.items()
            if isinstance(v, Free)
        )
    if setting.protocol is not None:
        # a step is at least a candidate's min_spacing long (its switch times
        # are sampling times too), and never negative
        least = getattr(setting, "min_spacing", None) or 0.0
        for i, d in enumerate(setting.protocol.index):
            if isinstance(d, Free):
                if d.bounds[0] < least:
                    msg = (
                        f"A free step duration needs a lower bound >= {least}"
                        f" (0, or the candidate's min_spacing), not {d.bounds}"
                    )
                    raise ValueError(msg)
                out.append((f"durations.{i}", ("durations", i), d))
        cells = setting.protocol.to_numpy(dtype=object)
        for j, column in enumerate(setting.protocol.columns):
            out.extend(
                (f"protocol.{column}[{i}]", ("protocol", i, j), v)
                for i, v in enumerate(cells[:, j])
                if isinstance(v, Free)
            )
    return out


def _free_paths(setting: Setting) -> list[tuple[str, Free]]:
    """(field path, free variable) of a setting (see `_free_locations`)."""
    return [(path, free) for path, _, free in _free_locations(setting)]
