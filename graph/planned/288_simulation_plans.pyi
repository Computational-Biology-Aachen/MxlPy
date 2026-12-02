"""Executable analyses: mxl-schemas analysis files lowered to one shared op executor.

Module: mxlpy.analysis
Issue: 288
Title: simulation_plans

Grill 2026-12-02 (replaces the 2026-12-01 "lazy Simulator + public plan IR" design):
the mxl-schemas analysis file (ADR 0012) is the one shareable description of what to
run; `Simulator` stays plain and eager (no plan facade, no `Simulator.plan`). An
analysis is lowered per model structure (scenario `edits`) to a private op tree
(`_ops`: SetValues / IntegrateTo / ToSteadyState, branches) executed through one
contract `run(ops, checkpoint) -> (results, checkpoint)`. Shared prefixes are explicit:
`scenario.from` continues from another scenario's final checkpoint (same structure, no
child edits, no cycles). Fits / OED stay host APIs taking scenarios as conditions.
Python executor first (blocks #260); C executor in mxl-solvers + conformance vectors
after. Cross-language conformance at the analysis level in mxl-e2e (MxlPy ==
mxlweb-core interpreter).
"""

from collections.abc import Mapping
from os import PathLike
from typing import Any

import pandas as pd

from mxlpy.fit import Condition
from mxlpy.integrators.abstract import IntegratorType
from mxlpy.simulation import Simulation
from mxlpy.types import AnyModel, Result

class Scenario:
    """One scenario of an analysis file (parameters, initial, edits, pre, stages/simulate, from)."""

    name: str
    from_: str | None
    parameters: dict[str, float]
    initial: dict[str, float]

class Analysis:
    """One entry of an mxl-schemas analysis file: scenarios, scans, mca, stability."""

    id: str
    scenarios: dict[str, Scenario]

class AnalysisResult:
    """Results of one executed analysis: one simulation per scenario, one table per scan / mca / stability."""

    scenarios: dict[str, Result[Simulation]]
    tables: dict[str, pd.DataFrame]

def from_file(source: str | PathLike[str] | Mapping[str, Any]) -> list[Analysis]:
    """Read and validate an analysis file (`kind: "analysis"`, ADR 0012) or its parsed JSON."""

def execute(
    model: AnyModel,
    analysis: Analysis,
    *,
    integrator: IntegratorType | None = None,
) -> AnalysisResult:
    """Lower `analysis` to op trees (one per model structure) and execute them.

    A scenario with `from` starts from that scenario's final checkpoint, so a shared
    pre-equilibration runs once.

    Calls: simulator.Simulator
    Provides: shared_prefix_execution
    """

class Condition:
    """Extends `fit.Condition`: a condition may name an analysis scenario.

    The scenario's settings (and its `from` prefix, run once for all conditions
    sharing it) replace `y0` / `protocol` / `parameters`.

    Requires: shared_prefix_execution
    """

    scenario: Scenario | None
