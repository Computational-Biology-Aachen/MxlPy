"""Simulation plans: backend-neutral operations executed by every integrator.

Module: mxlpy.plan
Issue: 288
Title: simulation_plans

Design discussion 2026-12-01: a plan is a tree of ops bound to one model structure
(branches continue from a shared prefix's checkpoint). Executor contract
`run(ops, checkpoint) -> (results, checkpoint)`; every op starts a fresh IVP from the
checkpoint, ops are never coalesced and carry snapshotted absolute values, so per-op
(eager, MxlPy `Simulator`) and whole-plan (lazy, mxlweb-core) execution agree. Plan
fields are bindable from v1 (`Bound`), differentiated only from Phase 3. Events stay
inside `IntegrateTo`. Reference executor in C (mxl-solvers) with conformance vectors;
Python executor for Python-rhs backends lands in the same phase.
"""

from collections.abc import Mapping, Sequence
from typing import Protocol

from mxlpy.integrators.abstract import IntegratorType
from mxlpy.simulation import Simulation
from mxlpy.types import AnyModel, Array, Result

class Bound:
    """A named plan field (switch time, level, bolus size) that θ can bind to."""

    name: str
    value: float

class SetValues:
    """Set parameters / states / addressable values to absolute values."""

    values: Mapping[str, float | Bound]

class IntegrateTo:
    """Integrate to `t`, saving output at `save_at` (solver-chosen if None)."""

    t: float | Bound
    save_at: Array | None

class ToSteadyState:
    """Integrate until steady state."""

    tolerance: float

class Reset:
    """Return to the model's initial conditions and values."""

type Op = SetValues | IntegrateTo | ToSteadyState | Reset
"""One plan operation."""

class Checkpoint:
    """Everything that crosses an op boundary; nothing integrator-internal."""

    time: float
    state: Array
    values: dict[str, float]
    fired_events: frozenset[str]
    structure: int

class PlanNode:
    """Handle on a node of a plan tree."""

    def add(self, op: Op) -> PlanNode: ...
    def branch(self, name: str) -> PlanNode: ...

class Plan:
    """A tree of operations; leaves are named by their branch path."""

    def add(self, op: Op) -> PlanNode: ...
    def branch(self, name: str) -> PlanNode: ...
    def leaves(self) -> list[str]: ...
    def bound(self) -> dict[str, float]: ...

class PlanExecutor(Protocol):
    """Backend contract: run ops from a checkpoint."""

    def run(
        self, ops: Sequence[Op], checkpoint: Checkpoint
    ) -> tuple[Result[Simulation], Checkpoint]: ...

def execute(
    model: AnyModel,
    plan: Plan,
    *,
    integrator: IntegratorType | None = None,
) -> dict[str, Result[Simulation]]:
    """Execute every leaf of `plan`; shared prefixes run once.

    Calls: simulator.Simulator
    """
