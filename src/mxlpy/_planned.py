# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Markers for planned API that exists as type-checked skeleton code.

The roadmap's API is written down as real code before it is implemented, so
pyright checks the whole call graph. A planned function sketches its call
sequence with typed calls and ends in `todo(N, ...)`; a planned class is
decorated with `@planned(N)`. `scripts/graph.py` reads both markers
(`query planned '#N'` lists what an issue still has to implement).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["planned", "todo"]


def todo(issue: int, *uses: object) -> NoReturn:
    """Stop a planned function: not implemented yet (MxlPy issue `issue`).

    `uses` takes the sketched intermediate values, so they count as used.
    """
    msg = f"planned: MxlPy #{issue}"
    raise NotImplementedError(msg)


def planned[T: type](issue: int) -> Callable[[T], T]:  # noqa: ARG001
    """Mark a class as planned API of MxlPy issue `issue` (identity decorator)."""

    def mark(cls: T) -> T:
        return cls

    return mark
