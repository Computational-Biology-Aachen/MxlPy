# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""The op tree scenarios lower to, and the Python executor running it.

Not a public format: the contract is `run(ops, checkpoint) -> (results,
checkpoint)`. A run (`Restart` ... `Emit` / `Discard`) integrates on its own
clock from 0; recorded output is shifted by the checkpoint's `offset`, which
moves on to the run's last output time (mxl-schemas ADR 0016). Branches only
happen between runs, so a checkpoint never holds anything of an integrator.

Ops are executed through `Simulator`, one per run, with the same calls the
notebooks exported from analyses make, so results equal them exactly.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from mxlpy.analysis._model import (
    Ids,
    apply_edits,
    evaluate_value,
    ieee_copy,
    parameter_values,
)
from mxlpy.simulation import Simulation
from mxlpy.simulator import Simulator

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mxlpy.analysis._spec import Node, Scenario, Value
    from mxlpy.integrators.abstract import IntegratorType
    from mxlpy.types import DynamicModel

__all__ = [
    "Checkpoint",
    "Discard",
    "Edit",
    "Emit",
    "EmitState",
    "Executor",
    "IntegrateTo",
    "Op",
    "Pop",
    "Push",
    "Restart",
    "SetValues",
    "ToSteadyState",
    "TreeNode",
    "lower",
]

_LOGGER = logging.getLogger(__name__)

type Structure = tuple[str, ...]
"""The edits applied to the base model, each as canonical JSON."""


###############################################################################
# Ops
###############################################################################


@dataclass(frozen=True)
class SetValues:
    """Set parameters, then variables (absolute values).

    Expressions resolve `param.` / `init.` against the incoming checkpoint.
    With `initialise`, the variables are first reset to the model's initial
    values under the new parameters (a scenario's root).
    """

    parameters: Mapping[str, Value] = field(default_factory=dict)
    variables: Mapping[str, Value] = field(default_factory=dict)
    initialise: bool = False


@dataclass(frozen=True)
class Edit:
    """Switch to the base model with these edits applied."""

    structure: Structure


@dataclass(frozen=True)
class Restart:
    """Start a run: its clock starts at 0."""


@dataclass(frozen=True)
class IntegrateTo:
    """Integrate to `t_end` on the run's clock (`steps` samples or at `t_eval`)."""

    t_end: float
    steps: int | None = None
    t_eval: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ToSteadyState:
    """Integrate to a steady state; the clock doesn't move."""

    tolerance: float | None = None


@dataclass(frozen=True)
class Push:
    """Remember the parameter values (for a `pre` run's `set`)."""


@dataclass(frozen=True)
class Pop:
    """Restore the parameter values remembered by the matching `Push`."""


@dataclass(frozen=True)
class Emit:
    """End a recorded run: append its output (at `keep`, if given) to `scenario`."""

    scenario: str
    keep: tuple[float, ...] | None = None
    first: bool = True


@dataclass(frozen=True)
class EmitState:
    """Record the current state as one row of `scenario` (a pure prefix)."""

    scenario: str


@dataclass(frozen=True)
class Discard:
    """End an unrecorded run, handing on its final state."""


type Op = (
    SetValues | Edit | Restart | IntegrateTo | ToSteadyState | Push | Pop | Emit
    | EmitState | Discard
)  # fmt: skip


@dataclass
class TreeNode:
    """One scenario's ops; its children continue from its final checkpoint."""

    scenario: Scenario
    ops: list[Op]
    children: list[TreeNode] = field(default_factory=list)


@dataclass(frozen=True)
class Checkpoint:
    """Everything a run hands on: no integrator state.

    Attributes
    ----------
    offset
        Time recorded output is shifted by
    variables
        State, by model name
    parameters
        Parameter values, by model name
    structure
        Edits applied to the base model
    stack
        Parameter values saved by `Push`

    """

    offset: float
    variables: Mapping[str, float]
    parameters: Mapping[str, float]
    structure: Structure = ()
    stack: tuple[Mapping[str, float], ...] = ()


###############################################################################
# Lowering
###############################################################################


def _structure(edits: tuple[Node, ...] | list[Node]) -> Structure:
    return tuple(json.dumps(e, sort_keys=True) for e in edits)


def _protocol_ops(sim: Node) -> tuple[list[Op], tuple[float, ...] | None]:
    """A protocol as the steps `simulate_protocol(_time_course)` takes."""
    steps = list(sim["steps"])
    ends = np.cumsum([float(s["duration"]) for s in steps])
    ops: list[Op] = []
    if (t_eval := sim.get("tEval")) is not None:
        grid = np.union1d(ends, np.asarray(t_eval, dtype=float))
        t_start = 0.0
        for step, t_end in zip(steps, ends, strict=True):
            points = grid[(grid > t_start) & (grid <= t_end)]
            ops += [
                SetValues(parameters=dict(step["set"])),
                IntegrateTo(float(t_end), t_eval=tuple(float(t) for t in points)),
            ]
            t_start = float(t_end)
        return ops, tuple(float(t) for t in t_eval)
    per_step = int(sim.get("pointsPerStep", 10))
    for step, t_end in zip(steps, ends, strict=True):
        ops += [
            SetValues(parameters=dict(step["set"])),
            IntegrateTo(float(t_end), steps=int(step.get("points", per_step))),
        ]
    return ops, None


def _run_ops(sim: Node) -> tuple[list[Op], tuple[float, ...] | None]:
    """The ops of one run, and the output times it keeps."""
    match sim["kind"]:
        case "timeCourse":
            t_eval = tuple(float(t) for t in sim["tEval"])
            return [IntegrateTo(t_eval[-1], t_eval=t_eval)], t_eval
        case "protocol":
            return _protocol_ops(sim)
        case "steadyState":
            return [ToSteadyState(sim.get("tol"))], None
        case kind:
            msg = f"Unknown simulation kind {kind!r}"
            raise ValueError(msg)


def _scenario_ops(s: Scenario, structure: Structure) -> tuple[list[Op], Structure]:
    """A scenario's own ops (after its prefix) and the structure it ends with."""
    ops: list[Op] = []
    if s.from_ is None:
        structure = _structure(s.edits)
        ops += [
            Edit(structure),
            SetValues(dict(s.parameters), dict(s.initial), initialise=True),
        ]
    elif s.parameters or s.initial:
        ops.append(SetValues(dict(s.parameters), dict(s.initial)))
    for pre in s.pre:
        run, _ = _run_ops(pre)
        ops += [Push(), SetValues(dict(pre.get("set", {}))), Restart(), *run]
        ops += [Discard(), Pop()]
    if s.stages is not None:
        base = structure
        for i, stage in enumerate(s.stages):
            structure = (*base, *_structure(stage.get("edits", [])))
            run, keep = _run_ops(stage["simulate"])
            if stage["simulate"]["kind"] == "steadyState":
                msg = f"scenario {s.name!r}: a steady state can't be a stage of a chain"
                raise ValueError(msg)
            ops += [Edit(structure), Restart(), *run, Emit(s.name, keep, first=i == 0)]
    elif s.simulate is not None:
        run, keep = _run_ops(s.simulate)
        ops += [Restart(), *run, Emit(s.name, keep)]
    else:
        ops.append(EmitState(s.name))
    return ops, structure


def lower(scenarios: Mapping[str, Scenario]) -> list[TreeNode]:
    """The op trees of `scenarios`: one root per scenario without `from`.

    A scenario named as `from` but not in `scenarios` (e.g. a fit condition's
    prefix) is lowered too, without being reported.
    """
    nodes: dict[int, TreeNode] = {}
    ends: dict[int, Structure] = {}
    roots: list[TreeNode] = []

    def node(s: Scenario) -> TreeNode:
        if (n := nodes.get(id(s))) is not None:
            return n
        parent = None if s.from_ is None else node(s.from_)
        ops, end = _scenario_ops(s, () if s.from_ is None else ends[id(s.from_)])
        n = nodes[id(s)] = TreeNode(s, ops)
        ends[id(s)] = end
        (roots if parent is None else parent.children).append(n)
        return n

    for s in scenarios.values():
        node(s)
    return roots


###############################################################################
# Executor
###############################################################################


@dataclass
class _Run:
    simulator: Simulator[Any] | None = None
    t: float = 0.0


def _raw(m: DynamicModel) -> dict[str, Any]:
    """Parameter values or initial assignments, without evaluating the model."""
    return {k: p.value for k, p in m.get_raw_parameters().items()}


class ScenarioFailed(Exception):
    """A scenario's simulation failed."""


class Executor:
    """Runs op trees on one base model with the Python integrators.

    Parameters
    ----------
    model
        The base model; edits work on copies
    integrator
        Integrator of every scenario, or a function of the scenario giving it

    """

    def __init__(
        self,
        model: DynamicModel,
        integrator: Callable[[Scenario], IntegratorType],
    ) -> None:
        """Run scenarios of `model`."""
        self.model = model
        self.integrator = integrator
        self._models: dict[Structure, DynamicModel] = {}
        self._defaults: dict[Structure, Checkpoint] = {}
        self._data: Mapping[str, tuple[float, ...]] = {}

    # Models ###################################################################

    def model_for(self, structure: Structure) -> DynamicModel:
        """A working copy of the base model with `structure`'s edits (cached).

        The base model itself is never changed; working copies take the values
        of each op, so their defaults are captured when they are created.
        """
        if (m := self._models.get(structure)) is None:
            edits = [json.loads(e) for e in structure]
            m = ieee_copy(apply_edits(self.model, edits, self._data))
            self._models[structure] = m
            with np.errstate(all="ignore"):
                variables = dict(m.get_initial_conditions())
            self._defaults[structure] = Checkpoint(
                offset=0.0,
                variables=variables,
                parameters=parameter_values(m),
                structure=structure,
            )
        return m

    def initial(self, structure: Structure = ()) -> Checkpoint:
        """The checkpoint of the (edited) model's own values at t = 0."""
        self.model_for(structure)
        return self._defaults[structure]

    def _sync(self, m: DynamicModel, parameters: Mapping[str, float]) -> None:
        current = _raw(m)
        if changed := {
            k: np.float64(v)
            for k, v in parameters.items()
            if k in current and current[k] != v
        }:
            m.update_parameters(changed)

    # Ops ######################################################################

    def run(
        self,
        node: TreeNode,
        checkpoint: Checkpoint,
        out: dict[str, list[pd.DataFrame]],
    ) -> Checkpoint:
        """Execute one node's ops from `checkpoint`; append output to `out`."""
        s = node.scenario
        self._data = s.data
        run = _Run()
        cp = checkpoint
        for op in node.ops:
            match op:
                case Edit(structure=structure):
                    cp = self._edit(cp, structure)
                case SetValues():
                    cp = self._set(cp, op)
                    if run.simulator is not None:
                        self._sync(run.simulator.model, cp.parameters)
                case Push():
                    cp = replace(cp, stack=(*cp.stack, dict(cp.parameters)))
                case Pop():
                    cp = replace(cp, parameters=cp.stack[-1], stack=cp.stack[:-1])
                case Restart():
                    run = _Run()
                case IntegrateTo() | ToSteadyState():
                    cp = self._integrate(s, cp, run, op)
                case Emit():
                    cp = self._emit(s, cp, run, op, out)
                    run = _Run()
                case EmitState(scenario=name):
                    out.setdefault(name, []).append(self._state_frame(cp))
                case Discard():
                    run = _Run()
        return cp

    def _edit(self, cp: Checkpoint, structure: Structure) -> Checkpoint:
        if structure == cp.structure:
            return cp
        self.model_for(structure)
        defaults = self._defaults[structure].variables
        parameters = self._defaults[structure].parameters
        return replace(
            cp,
            structure=structure,
            variables={k: cp.variables.get(k, v) for k, v in defaults.items()},
            parameters={k: cp.parameters.get(k, v) for k, v in parameters.items()},
        )

    def _set(self, cp: Checkpoint, op: SetValues) -> Checkpoint:
        m = self.model_for(cp.structure)
        ids = Ids.of(m)
        known = set(cp.parameters)
        parameters = {
            ids.name(k): evaluate_value(v, cp.parameters, cp.variables, ids)
            for k, v in op.parameters.items()
        }
        variables = {
            ids.name(k): evaluate_value(v, cp.parameters, cp.variables, ids)
            for k, v in op.variables.items()
        }
        if unknown := sorted(set(parameters) - known):
            msg = f"Unknown parameters {unknown}"
            raise KeyError(msg)
        new_parameters = {**cp.parameters, **parameters}
        new_variables = dict(cp.variables)
        if op.initialise:
            self._sync(m, new_parameters)
            with np.errstate(all="ignore"):
                new_variables = dict(m.get_initial_conditions())
            self._sync(m, cp.parameters)
        if unknown := sorted(set(variables) - set(new_variables)):
            msg = f"Unknown variables {unknown}"
            raise KeyError(msg)
        new_variables |= variables
        return replace(cp, parameters=new_parameters, variables=new_variables)

    def _integrate(
        self,
        s: Scenario,
        cp: Checkpoint,
        run: _Run,
        op: IntegrateTo | ToSteadyState,
    ) -> Checkpoint:
        m = self.model_for(cp.structure)
        self._sync(m, cp.parameters)
        if run.simulator is None:
            run.simulator = Simulator(
                m, y0=dict(cp.variables), integrator=self.integrator(s)
            )
        sim = run.simulator
        try:
            match op:
                case IntegrateTo(t_eval=None, t_end=t_end, steps=steps):
                    sim.simulate(t_end, steps=steps)
                case IntegrateTo(t_eval=t_eval):
                    sim.simulate_time_course(np.asarray(t_eval, dtype=float))
                case ToSteadyState(tolerance=tolerance):
                    sim.simulate_to_steady_state(
                        1e-6 if tolerance is None else float(tolerance)
                    )
        except (ArithmeticError, ValueError, RuntimeError) as e:
            # integrators raise on non-finite states (scipy's LU)
            msg = f"{s.name}: {type(e).__name__}: {e}"
            raise ScenarioFailed(msg) from e
        if sim._errors or sim.variables is None:  # noqa: SLF001
            msg = f"{s.name}: {sim._errors[0] if sim._errors else 'no result'}"  # noqa: SLF001
            raise ScenarioFailed(msg)
        last = sim.variables[-1].iloc[-1]
        return replace(cp, variables={k: float(v) for k, v in last.items()})

    def _frame(self, s: Scenario, sim: Simulator) -> pd.DataFrame:
        res = sim.get_result().unwrap_or_err()
        df = res.get_combined()
        if s.return_rhs:
            df = pd.concat(
                [df, res.get_right_hand_side().add_prefix("ddt.")],  # type: ignore[union-attr]
                axis=1,
            )
        return df

    def _emit(
        self,
        s: Scenario,
        cp: Checkpoint,
        run: _Run,
        op: Emit,
        out: dict[str, list[pd.DataFrame]],
    ) -> Checkpoint:
        if run.simulator is None:
            msg = f"{s.name}: nothing was simulated"
            raise ScenarioFailed(msg)
        df = self._frame(s, run.simulator)
        steady = s.simulate is not None and s.simulate.get("kind") == "steadyState"
        if steady and s.stages is None:
            df.index = pd.Index([0.0] * len(df), dtype=float)
        elif op.keep is not None:
            df = df.reindex(pd.Index(op.keep, dtype=float), method="nearest")
        df.index = df.index + cp.offset
        frames = out.setdefault(op.scenario, [])
        frames.append(df if op.first or not frames else df.iloc[1:])
        return replace(cp, offset=float(df.index[-1]))

    def _state_frame(self, cp: Checkpoint) -> pd.DataFrame:
        m = self.model_for(cp.structure)
        self._sync(m, cp.parameters)
        names = m.get_variable_names()
        variables = pd.DataFrame(
            [[cp.variables[k] for k in names]], index=[cp.offset], columns=names
        )
        sim = Simulation(
            model=m,  # type: ignore[arg-type]
            raw_variables=[variables],
            raw_parameters=[m.get_addressable_values()],
        )
        return sim.get_combined()

    # Trees ####################################################################

    def execute(
        self,
        roots: list[TreeNode],
        report: set[str] | None = None,
    ) -> dict[str, pd.DataFrame | None]:
        """Execute op trees; a scenario's output by name (None if it failed).

        A failed scenario with `allowFailure` gives None, its continuations too;
        any other failure raises.
        """
        out: dict[str, list[pd.DataFrame]] = {}
        failed: set[str] = set()

        def walk(node: TreeNode, cp: Checkpoint | None) -> None:
            s = node.scenario
            end: Checkpoint | None = None
            if cp is not None:
                try:
                    end = self.run(node, cp, out)
                except ScenarioFailed:
                    if not s.allow_failure:
                        raise
                    _LOGGER.debug("Scenario %s failed", s.name, exc_info=True)
            if end is None:
                failed.add(s.name)
                out.pop(s.name, None)
            for child in node.children:
                walk(child, end)

        for root in roots:
            walk(root, self.initial())
        names = report if report is not None else set(out) | failed
        return {
            name: None if name in failed else pd.concat(out[name], axis=0)
            for name in names
            if name in out or name in failed
        }
