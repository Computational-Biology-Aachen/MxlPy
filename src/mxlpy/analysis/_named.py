# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Named ops: the non-scalar data handling of an analysis' scenarios.

Each op takes its op-spec dict (arguments are plain column names) and the
scenario's `OpContext`, and returns its result columns. They port the
numpy/scipy reference sources of green-sloth's `validation/ops.ts`;
``validation-ops.json`` (copied into the tests) pins them to numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mxlpy.types import Array

__all__: list[str] = []


@dataclass
class OpContext:
    """What an op sees of its scenario.

    Attributes
    ----------
    column
        Evaluates a column name or an expression tree to an array.
    protocol
        The scenario's protocol steps (``{"duration", "set", "points"?}``),
        or None if it wasn't simulated with a protocol.

    """

    column: Callable[[Mapping[str, Any] | str], Array]
    protocol: list[dict[str, Any]] | None


type Op = Callable[[Mapping[str, Any], OpContext], dict[str, Array]]


def _left_bases(x: Array, peaks: list[int]) -> list[int]:
    """Left bases of `scipy.signal.peak_prominences` (default `wlen`)."""
    out = []
    for peak in peaks:
        base = peak
        lowest = x[peak]
        i = peak
        while i >= 0 and x[i] <= x[peak]:
            if x[i] < lowest:
                lowest = x[i]
                base = i
            i -= 1
        out.append(base)
    return out


def pam_npq(args: Mapping[str, Any], ctx: OpContext) -> dict[str, Array]:
    """Fm per saturating pulse, NPQ = (Fm0 - Fm) / Fm, Fo and PhiPSII."""
    if ctx.protocol is None:
        msg = "pamNpq needs a protocol simulation"
        raise ValueError(msg)
    fluo = ctx.column(args["fluo"])
    time = ctx.column("time")
    pulse: Mapping[str, float] = args["pulse"]
    durations = np.array([step["duration"] for step in ctx.protocol], dtype=float)
    ends = np.cumsum(durations)
    starts = ends - durations
    spans = [
        (s, e)
        for s, e, step in zip(starts, ends, ctx.protocol, strict=True)
        if all(step["set"].get(k) == v for k, v in pulse.items())
    ]
    if args.get("window", "pulse") == "pulse":
        # A sample at a step's start belongs to the previous step.
        windows = [
            (int(np.argmax(time > s)), int(np.searchsorted(time, e, side="right")))
            for s, e in spans
        ]
    else:
        # Half-way to the neighbouring pulses, indexed by each pulse's end time.
        c = [int(np.argmin(np.abs(time - e))) for _, e in spans]
        windows = [
            (
                0 if i == 0 else c[i] - (c[i] - c[i - 1]) // 2,
                len(time) - 1 if i == len(c) - 1 else c[i] + (c[i + 1] - c[i]) // 2,
            )
            for i in range(len(c))
        ]
    for lo, hi in windows:
        if lo >= hi:
            msg = f"pamNpq: a pulse window holds no samples (indices {lo}..{hi})"
            raise ValueError(msg)
    peaks = [lo + int(np.argmax(fluo[lo:hi])) for lo, hi in windows]
    fm = fluo[peaks]
    fo = fluo[_left_bases(fluo, peaks)]
    with np.errstate(all="ignore"):
        return {
            "time": time[peaks],
            "Fm": fm,
            "Fo": fo,
            "value": (fm[0] - fm) / fm if len(fm) else fm,
            "phiPSII": (fm - fo) / fm,
        }


def peaks(args: Mapping[str, Any], ctx: OpContext) -> dict[str, Array]:
    """Times and values of the local maxima of `of`."""
    x = ctx.column(args["of"])
    idx, _ = find_peaks(x)
    return {"time": ctx.column("time")[idx], "value": x[idx]}


def valleys(args: Mapping[str, Any], ctx: OpContext) -> dict[str, Array]:
    """Times and values of the local minima of `of`."""
    x = ctx.column(args["of"])
    idx, _ = find_peaks(-x)
    return {"time": ctx.column("time")[idx], "value": x[idx]}


def gaussian_smooth(args: Mapping[str, Any], ctx: OpContext) -> dict[str, Array]:
    """`of` smoothed by `scipy.ndimage.gaussian_filter1d` with `sigma`."""
    return {"value": gaussian_filter1d(ctx.column(args["of"]), args["sigma"])}


def gradient(args: Mapping[str, Any], ctx: OpContext) -> dict[str, Array]:
    """d(of)/d(x); `x` defaults to time."""
    y = ctx.column(args["of"])
    x = ctx.column(args.get("x", "time"))
    with np.errstate(all="ignore"):
        return {"value": np.gradient(y, x, edge_order=1)}


def diff(args: Mapping[str, Any], ctx: OpContext) -> dict[str, Array]:
    """First differences divided by the time step, starting at 0."""
    y = ctx.column(args["of"])
    t = ctx.column("time")
    with np.errstate(all="ignore"):
        rate = np.diff(y) / np.diff(t)
    return {"value": np.concatenate([[0.0], rate])}


def cum_trapz(args: Mapping[str, Any], ctx: OpContext) -> dict[str, Array]:
    """Cumulative trapezoid of `of` over time, starting at 0."""
    y = ctx.column(args["of"])
    return {"value": cumulative_trapezoid(y, ctx.column("time"), initial=0)}


def ojip(args: Mapping[str, Any], ctx: OpContext) -> dict[str, Array]:
    """Times and values of the O, J, I and P steps of a fluorescence rise.

    O and P are the global minimum and maximum, J and I the first two local
    minima of the smoothed derivative over log time between them.
    """
    f = ctx.column(args["of"])
    time = ctx.column("time")
    i_o, i_p = int(np.argmin(f)), int(np.argmax(f))
    with np.errstate(all="ignore"):
        slope = np.gradient(gaussian_filter1d(f, args["sigma"]), np.log10(time))
    found, _ = find_peaks(-slope)
    between = [int(v) for v in found if i_o < v < i_p]
    if len(between) < 2:  # noqa: PLR2004
        msg = f"ojip: found {len(between)} of the J and I steps between O and P"
        raise ValueError(msg)
    idx = [i_o, between[0], between[1], i_p]
    return {"time": time[idx], "value": f[idx]}


def value_range(args: Mapping[str, Any], ctx: OpContext) -> dict[str, Array]:
    """Max - min of `of` over `from <= time <= to`."""
    t = ctx.column("time")
    mask = (t >= args.get("from", -np.inf)) & (t <= args.get("to", np.inf))
    y = ctx.column(args["of"])[mask]
    if len(y) == 0:
        msg = "range: no samples in the time window"
        raise ValueError(msg)
    return {"value": np.array([y.max() - y.min()])}


OPS: dict[str, Op] = {
    "pamNpq": pam_npq,
    "peaks": peaks,
    "valleys": valleys,
    "gaussianSmooth": gaussian_smooth,
    "gradient": gradient,
    "diff": diff,
    "cumTrapz": cum_trapz,
    "ojip": ojip,
    "range": value_range,
}
