# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Executable analyses: mxl-schemas analysis files run by MxlPy.

An analysis file (mxl-schemas ADR 0012) describes what to run with a model:
scenarios (parameters, initial values, structural edits, unrecorded `pre`
runs, a recorded simulation or a chain of `stages`), scans, metabolic control
analysis, stability, per-scenario data handling and checks against stored
reference values. The same file runs in mxlweb-core.

A scenario may continue `from` another scenario's final state (ADR 0016), so
a shared pre-equilibration runs once for every scenario continuing from it.
Scenarios also serve as fit conditions: `fit.Condition(data, scenario=...)`.

Structural (EFM / conservation) analysis: `mxlpy.structural`.

Examples
--------
    >>> from mxlpy import analysis
    >>> [a] = analysis.from_file("light_response.analysis.json")
    >>> res = analysis.execute(model, a)
    >>> res.scenarios["high"]  # time, variables and derived values
    >>> analysis.check(res, golden)  # max relative error per golden series

"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from mxlpy._steady_state_builder import SteadyStateModelBuilder
from mxlpy.analysis import _expr, _frame, _model, _ops
from mxlpy.analysis._integrator import Fallbacks, default_integrator
from mxlpy.analysis._spec import Analysis, Scenario, from_file
from mxlpy.analysis._switch_times import bind_durations

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from os import PathLike

    from mxlpy.analysis._spec import Node
    from mxlpy.integrators.abstract import IntegratorType
    from mxlpy.types import AnyModel, DynamicModel

__all__ = [
    "Analysis",
    "AnalysisResult",
    "Scenario",
    "check",
    "execute",
    "from_file",
]


@dataclass
class AnalysisResult:
    """Results of one executed analysis.

    Attributes
    ----------
    analysis
        The analysis executed
    scenarios
        One table per scenario, indexed by time: variables, derived values
        and the columns its data handling added (NaN if it failed with
        `allowFailure`). Columns are analysis ids
    tables
        Scans, response coefficients, elasticities, stability and `collect`
        tables, each with an `x` column
    derived
        The analysis' `derive` columns

    """

    analysis: Analysis
    scenarios: dict[str, pd.DataFrame]
    tables: dict[str, pd.DataFrame]
    derived: dict[str, np.ndarray]
    _value: Callable[[Node], Any] = field(repr=False)

    def value(self, node: Mapping[str, Any]) -> float | np.ndarray:
        """Evaluate an expression node over scenarios, tables and derived columns."""
        return self._value(node)


def _point_model(
    model: DynamicModel, setup: Node, data: Mapping[str, tuple[float, ...]]
) -> DynamicModel:
    """A copy of `model` with an mca / stability setup's edits and values."""
    base = _model.Ids.of(model)
    parameters = model.get_parameter_values()
    variables = model.get_initial_conditions()
    m = _model.apply_edits(model, list(setup.get("edits", [])), data)
    if m is model:
        from copy import deepcopy  # noqa: PLC0415

        m = deepcopy(model)
    if values := setup.get("set"):
        m.update_parameters(
            {
                base.name(k): _model.evaluate_value(v, parameters, variables, base)
                for k, v in values.items()
            }
        )
    if values := setup.get("initial"):
        m.update_variables(
            {
                base.name(k): _model.evaluate_value(v, parameters, variables, base)
                for k, v in values.items()
            }
        )
    return m


def _steady_state(m: DynamicModel, integrator: IntegratorType) -> dict[str, float]:
    from mxlpy.simulator import Simulator  # noqa: PLC0415

    res = Simulator(m, integrator=integrator).simulate_to_steady_state().get_result()
    return res.unwrap_or_err().get_new_y0()


def _elasticities(
    model: DynamicModel, spec: Node, integrator: IntegratorType, data: Any
) -> pd.DataFrame:
    from mxlpy import mca  # noqa: PLC0415

    m = _point_model(model, spec, data)
    ids = _model.Ids.of(m)
    y = _steady_state(m, integrator) if spec.get("at") == "steadyState" else None
    fn = (
        mca.variable_elasticities
        if spec["type"] == "variableElasticities"
        else mca.parameter_elasticities
    )
    coefs = fn(
        m,  # type: ignore[arg-type]
        to_scan=[ids.name(k) for k in spec["wrt"]],
        variables=y,
        normalized=bool(spec.get("normalized", True)),
        displacement=float(spec.get("displacement", 1e-4)),
    ).T
    table = {"x": np.arange(len(coefs))}
    table |= {out: coefs[ids.name(out)].to_numpy() for out in spec["outputs"]}
    return pd.DataFrame(table)


def _stability(
    model: DynamicModel, setup: Node, integrator: IntegratorType, data: Any
) -> pd.DataFrame:
    from mxlpy import mca  # noqa: PLC0415

    m = _point_model(model, setup, data)
    y = _steady_state(m, integrator)
    eig = np.sort_complex(mca.steady_state_stability(m, y).eigenvalues)
    return pd.DataFrame({"x": np.arange(len(eig)), "real": eig.real, "imag": eig.imag})


def _evaluated(model: SteadyStateModelBuilder, a: Analysis) -> dict[str, pd.DataFrame]:
    """Scenarios of a steady-state model: its assignments at their parameters."""
    out: dict[str, pd.DataFrame] = {}
    ids = _model.Ids.of(model)
    for name, s in a.scenarios.items():
        kind = None if s.simulate is None else s.simulate.get("kind")
        if kind != "steadyState" or s.stages or s.pre or s.from_ or s.initial:
            msg = f"{name}: a steady-state model only takes a steadyState simulation"
            raise ValueError(msg)
        m = _model.ieee_copy(_model.apply_edits(model, s.edits, s.data))
        defaults = _model.parameter_values(m)
        m.update_parameters(
            {
                ids.name(k): np.float64(_model.evaluate_value(v, defaults, {}, ids))
                for k, v in s.parameters.items()
            }
        )
        with np.errstate(all="ignore"):
            out[name] = m.evaluate().to_frame().T.set_axis([0.0])
    return out


def _initial(model: AnyModel) -> dict[str, float]:
    with np.errstate(all="ignore"):
        return dict(model.get_initial_conditions())  # type: ignore[union-attr]


def _with_ids(df: pd.DataFrame, ids: _model.Ids) -> pd.DataFrame:
    return df.rename(columns=lambda c: ids.id(str(c)))


def execute(
    model: AnyModel,
    analysis: Analysis,
    *,
    integrator: IntegratorType | None = None,
) -> AnalysisResult:
    """Run an analysis on `model`.

    Scenarios lower to op trees and run once each; a scenario others continue
    `from` runs once for all of them. Then elasticities and stability are
    computed and the data handling (`deriveEach`, `ops`, `collect`, `derive`)
    runs as in green-sloth's engine.

    Examples
    --------
        >>> res = analysis.execute(model, a)
        >>> res.scenarios["wt"]["x"]

    Parameters
    ----------
    model
        The model analysed; ids of the analysis are its names or their
        canonical identifiers
    analysis
        The analysis, see `from_file`
    integrator
        Integrator of every simulation. By default the analysis' method hint
        (`exportMethod`, default Radau) and tolerances (default 1e-8): Radau
        and LSODA run on Native if a backend is installed (`mxlpy[native]`),
        with Scipy repeating any solve it can't do; other methods, Radau
        tolerances below ~1e-11 (RADAU5's limit), and every method without
        Native, run on Scipy (as the notebooks exported from analyses do)

    Returns
    -------
    AnalysisResult
        Scenario tables, tables and derived columns

    """
    ids = _model.Ids.of(model)
    base = _model.ieee_copy(model)
    defaults = _model.parameter_values(base)
    default = partial(default_integrator, fallbacks=Fallbacks())
    if isinstance(model, SteadyStateModelBuilder):
        if analysis.elasticities or analysis.stability:
            msg = "MCA elasticities and stability need a model with variables"
            raise TypeError(msg)
        raw = _evaluated(model, analysis)
    else:
        choose = default if integrator is None else (lambda _: integrator)
        executor = _ops.Executor(model, choose)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            raw = executor.execute(
                _ops.lower(bind_durations(analysis.scenarios, model)),
                set(analysis.scenarios),
            )
    columns = next((df.columns for df in raw.values() if df is not None), pd.Index([]))
    scenarios: dict[str, pd.DataFrame] = {}
    for name in analysis.scenarios:
        df = raw.get(name)
        if df is None:
            df = pd.DataFrame(np.nan, index=[np.nan], columns=columns)
        scenarios[name] = _with_ids(df.rename_axis("time"), ids)

    tables: dict[str, dict[str, np.ndarray]] = {}
    if not isinstance(model, SteadyStateModelBuilder):
        some = next(iter(analysis.scenarios.values()), None)
        settings = some if some is not None else Scenario(name="")
        point_integrator = default(settings) if integrator is None else integrator
        data = settings.data
        for name, spec in analysis.elasticities.items():
            df = _elasticities(model, spec, point_integrator, data)
            tables[name] = {str(c): df[c].to_numpy() for c in df.columns}
        for name, setup in analysis.stability.items():
            df = _stability(model, setup, point_integrator, data)
            tables[name] = {str(c): df[c].to_numpy() for c in df.columns}

    states = {
        name: _frame.ScenarioFrame(
            frame={"time": df.index.to_numpy(dtype=float)}
            | {str(c): df[c].to_numpy(dtype=float) for c in df.columns},
            ops={},
            protocol=cast(Any, analysis.scenarios[name].protocol),
            params={ids.id(k): v for k, v in defaults.items()},
            init=(
                {}
                if isinstance(model, SteadyStateModelBuilder)
                else {ids.id(k): v for k, v in _initial(base).items()}
            ),
        )
        for name, df in scenarios.items()
    }
    derived, tables = _frame.run_data_handling(
        analysis.spec, states, tables, analysis.collect
    )
    resolve = _frame.global_resolver(states, tables, derived, analysis.spec.get("data"))

    def value(node: Node) -> Any:
        return _expr.evaluate(node, resolve)

    return AnalysisResult(
        analysis=analysis,
        scenarios={
            name: pd.DataFrame(
                {k: v for k, v in st.frame.items() if k != "time"},
                index=pd.Index(st.frame["time"], name="time"),
            )
            for name, st in states.items()
        },
        tables={name: pd.DataFrame(t) for name, t in tables.items()},
        derived=derived,
        _value=value,
    )


def check(
    result: AnalysisResult,
    golden: Mapping[str, Any] | str | PathLike[str],
) -> pd.DataFrame:
    """Compare a result with stored reference series.

    The error of a series is max |sim - reference| / range(reference)
    (at least 1e-3 of max |reference|), at the simulated point nearest to each
    reference x (or point by point with `byIndex`), as green-sloth compares.
    A series passes if its error is within its `tolerance` (default 0.01);
    NaN fails.

    Examples
    --------
        >>> checked = analysis.check(res, "validation.golden.json")
        >>> checked[~checked["passed"]]

    Parameters
    ----------
    result
        An executed analysis
    golden
        `{analysis id: {series: {"x": [...], "y": [...]}}}` or its file

    Returns
    -------
    pd.DataFrame
        Per golden series of the analysis: `error`, `tolerance`, `passed`

    """
    if not isinstance(golden, dict):
        golden = json.loads(Path(golden).read_text(encoding="utf-8"))  # type: ignore[arg-type]
    spec = result.analysis.spec
    errors = _frame.check(spec, golden, result.value)  # type: ignore[arg-type]
    tolerances = {
        k: float(v.get("tolerance", _frame.DEFAULT_TOLERANCE))
        for k, v in spec.get("golden", {}).items()
    }
    out = pd.DataFrame(
        {
            "error": pd.Series(errors, dtype=float),
            "tolerance": pd.Series(tolerances, dtype=float),
        }
    ).rename_axis("series")
    out["passed"] = out["error"] <= out["tolerance"]
    return out
