# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Step 4: Fisher information, pulling test and profile likelihoods."""

from __future__ import annotations

import itertools
import logging
import time
import warnings
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from mxlpy import identify
from mxlpy.identify._profile import _range
from mxlpy.lab._core import (
    Current,
    LabState,
    Option,
    StepResult,
    pair_label,
    parse_pair,
    time_limit,
)
from mxlpy.parallel import Cancelled

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    from mxlpy.lab._core import LabConfig

__all__ = ["ON_REQUEST", "apply", "extend", "pending", "run"]

# Gate options computed on request (`extend`): they change no later step
ON_REQUEST = ("profiles_2d",)

_LOGGER = logging.getLogger(__name__)


def _common(current: Current, config: LabConfig, callback: Any) -> dict[str, Any]:
    return {
        "runner": current.runner,
        "bounds": current.bounds(config),
        "transform": current.transform(),
        "parallel": config.parallel,
        "max_workers": config.max_workers,
        "callback": callback,
    }


def run(state: LabState) -> StepResult:
    """Escalating identifiability analysis of the estimates."""
    config = state.config
    current = state.current("identifiability")
    callback = state.callback("identifiability")
    names = list(current.estimates)
    messages: list[str] = []
    summary: dict[str, Any] = {}
    artifacts: dict[str, Any] = {}

    fim = identify.fisher_information(
        current.model,
        current.conditions,
        current.estimates,
        runner=current.runner,
        transform=current.transform(),
    )
    null = fim.non_identifiable()
    artifacts["fisher"] = fim
    summary["fisher"] = {
        "rank": fim.rank,
        "std_errors": fim.std_errors,
        "wald_ci": fim.wald_ci(),
        "null_directions": null,
    }
    messages.append(f"Fisher information: rank {fim.rank} of {len(names)}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        test = identify.identifiability_test(
            current.model,
            current.conditions,
            current.estimates,
            n_starts=config.n_pull_starts,
            recursive=True,
            alpha=1 - config.significance,
            seed=config.seed,
            **_common(current, config, callback),
        )
    inconclusive = [str(w.message) for w in caught]
    artifacts["pulling"] = test
    summary["pulling"] = {
        "non_identifiable": test.non_identifiable,
        "displacement": test.displacement,
        "warnings": inconclusive,
    }
    if test.non_identifiable:
        messages.append(
            f"Pulling test: non-identifiable {', '.join(test.non_identifiable)}"
        )
    else:
        messages.append("Pulling test: all estimates identifiable")

    flagged = list(dict.fromkeys([*test.non_identifiable, *_null_names(null, names)]))
    profiled = names if config.profile == "all" else flagged
    fix: list[str] = []
    if profiled:
        profiles = identify.profile_likelihood(
            current.model,
            current.conditions,
            current.estimates,
            names=profiled,
            alpha=1 - config.significance,
            **_common(current, config, callback),
        )
        artifacts["profiles"] = profiles
        ci = profiles.ci
        summary["profiles"] = {"ci": ci, "better_optimum": profiles.better_optimum}
        non_identifiable = [
            k for k in profiled if profiles[k].identifiability != "identifiable"
        ]
        if profiles.better_optimum:
            messages.append(
                "The profiles found a better optimum: the fit stopped in a local one"
            )
        if non_identifiable:
            related = identify.related_parameters(profiles)
            artifacts["related"] = related
            summary["related"] = [str(r) for r in related.relations]
            messages.append(
                "Profiles: not identifiable "
                + ", ".join(
                    f"{k} ({profiles[k].identifiability})" for k in non_identifiable
                )
            )
            messages.extend(f"Identifiable combination: {r}" for r in related.relations)
            # Every related group keeps its most sensitive member; the others,
            # and non-identifiable estimates in no group, are fixed
            importance = cast(
                dict[str, float],
                state.results["parameters"].artifacts.get("importance", {}),
            )
            grouped: set[str] = set()
            for group in related.groups:
                members = [k for k in group if k in current.estimates]
                grouped |= set(members)
                ranked = sorted(members, key=lambda k: -importance.get(k, 0.0))
                fix.extend(ranked[1:])
            fix.extend(k for k in non_identifiable if k not in grouped)
            fix = list(dict.fromkeys(fix))
        else:
            messages.append("Profiles: all profiled estimates identifiable")
    passed = not fix
    if fix:
        messages.append(f"Proposed: fix {', '.join(fix)} at their values and refit")
    return StepResult(
        step="identifiability",
        passed=passed,
        summary=summary,
        proposal={"fix": fix, "refit": bool(fix), "profiles_2d": []},
        options={
            "fix": Option(
                "subset", tuple(names), "Estimates fixed at their values from now on"
            ),
            "refit": Option("flag", description="Refit the others after fixing"),
            "profiles_2d": Option(
                "subset",
                tuple(pair_label(a, b) for a, b in itertools.combinations(names, 2)),
                "Pairs of estimates to profile jointly (2D profiles, computed "
                "when the run goes on)",
            ),
        },
        messages=messages,
        artifacts=artifacts,
    )


def _null_names(null: pd.DataFrame, names: list[str]) -> list[str]:
    """Estimates with large weights in the null directions of the Fisher information."""
    if null.empty:
        return []
    weights = null.abs().max(axis=0)
    return [str(k) for k, v in weights.items() if v > 0.3 and k in names]  # noqa: PLR2004


def _profile_2d(
    current: Current, config: LabConfig, callback: Any, x: str, y: str
) -> identify.ProfileLikelihood2D | None:
    """2D profile (slices) of `x` and `y`, None if it took longer than `config.timeout`."""
    with time_limit(config.timeout) as expired:
        try:
            return identify.profile_likelihood_2d(
                current.model,
                current.conditions,
                current.estimates,
                x=x,
                y=y,
                method="slices",
                alpha=1 - config.significance,
                **_common(current, config, callback),
            )
        except Cancelled:
            if not expired():
                raise
            return None


def pending(
    result: StepResult, decision: dict[str, Any], config: LabConfig
) -> list[str]:
    """Requested 2D profiles not computed yet.

    A pair stopped at the time limit counts as computed only under the same
    `config.timeout`.
    """
    cache = result.artifacts.get("profiles_2d", {})
    return [
        label
        for label in dict.fromkeys(decision.get("profiles_2d") or [])
        if label not in cache
        or (
            cache[label] is not None
            and cache[label]["profile"] is None
            and cache[label]["timeout"] != config.timeout
        )
    ]


def extend(
    result: StepResult,
    decision: dict[str, Any],
    state: LabState,
    save: Callable[[StepResult], None],
) -> None:
    """Compute the requested 2D profiles (slices), each under `config.timeout`.

    Cached in the step's result (`artifacts["profiles_2d"]`: None for a
    failed one, `{"profile": None, "timeout": ...}` for one stopped at the
    time limit), which `save` gets after every pair as a new result, so
    readers of the old one never see it change.
    """
    config = state.config
    current = state.current("identifiability")
    callback = state.callback("identifiability")
    for label in pending(result, decision, config):
        t0 = time.perf_counter()
        x, y = parse_pair(label)
        entry: dict[str, Any] | None = None
        summary: dict[str, Any] | None = None
        message: str | None = None
        if x in current.estimates and y in current.estimates:
            try:
                profile = _profile_2d(current, config, callback, x, y)
            except Exception as e:  # noqa: BLE001
                message = f"2D profile {label} failed: {e}"
            else:
                if profile is None:
                    entry = {"profile": None, "timeout": config.timeout}
                    message = (
                        f"2D profile {label}: stopped at the time limit "
                        f"({config.timeout:.0f} s)"
                    )
                else:
                    x_bounds = _range(
                        profile.optimum[x],
                        current.bounds(config).get(x),
                        log=profile.log_x,
                    )
                    entry = {"profile": profile, "x_bounds": x_bounds}
                    summary = {
                        "region": profile.region(),
                        "n_points": len(profile.points),
                    }
                    message = f"2D profile {label}: {len(profile.points)} points"
        summaries = dict(result.summary.get("profiles_2d", {}))
        if summary is not None:
            summaries[label] = summary
        result = replace(
            result,
            artifacts=result.artifacts
            | {"profiles_2d": result.artifacts.get("profiles_2d", {}) | {label: entry}},
            summary=result.summary | {"profiles_2d": summaries},
            messages=[*result.messages, *([message] if message else [])],
            duration=result.duration + time.perf_counter() - t0,
        )
        save(result)


def apply(
    current: Current | None,
    result: StepResult,
    decision: dict[str, Any],
    state: LabState,
) -> Current:
    """Fix the decided estimates, and refit the others."""
    assert current is not None  # noqa: S101
    fix = [k for k in decision.get("fix", []) if k in current.estimates]
    if not fix:
        return current
    out = current.copy()
    fixed = {k: out.estimates.pop(k) for k in fix}
    out.fixed |= fixed
    # Fixed values go into the model, or the conditions for local names
    addressable = set(out.model.get_addressable_names())
    out.model.update_addressable({k: v for k, v in fixed.items() if k in addressable})
    if variables := {
        k: v for k, v in fixed.items() if k in out.model.get_variable_names()
    }:
        out.model.update_variables(variables)
    for name, cond in out.conditions.items():
        if cond.local and (gone := {k: v for k, v in cond.local.items() if v in fixed}):
            out.conditions[name] = replace(
                cond,
                local={k: v for k, v in cond.local.items() if k not in gone} or None,
                parameters={
                    **(cond.parameters or {}),
                    **{k: fixed[v] for k, v in gone.items()},
                },
            )
    if decision.get("refit", True) and out.estimates:
        # Cached on the result, as every later step replays the gates
        refits = result.artifacts.setdefault("refits", {})
        key = tuple(sorted(fix))
        if key not in refits:
            problem = out.problem(state.config)
            res = problem.fit_result(deepcopy(problem.model), {}, dict(out.estimates))
            if res is None:
                _LOGGER.warning(
                    "Refitting with %s fixed failed, keeping the estimates", fix
                )
                refits[key] = dict(out.estimates)
            else:
                refits[key] = {k: float(res.parameters[k]) for k in out.estimates}
        out.estimates = dict(refits[key])
    return out
