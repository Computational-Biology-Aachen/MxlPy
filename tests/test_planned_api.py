# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Planned APIs as type-checked skeleton code (OED #260-#271, op-tree derivatives #294).

The `_flow_*` functions are never run: pyright checks
that the results of each step fit the next one (criteria satisfy the
protocols, posteriors are `fit.Posterior`s, the adequacy / proposal / SMC
hand-offs are valid design inputs).
"""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from mxlpy import (
    Model,
    adjoint_sensitivities,
    design,
    distributions,
    fit,
    identify,
    plot,
    select,
)
from mxlpy._planned import planned, todo
from mxlpy.adjoint_sensitivities._tree import OpVjp, _op_vjp
from mxlpy.analysis import Scenario
from mxlpy.analysis._switch_times import adjoint_jump, boundaries
from mxlpy.design._candidate import _times
from mxlpy.fit._gradient import GradientResidual, _ScenarioTree, _shared_roots
from mxlpy.runners import KineticRunner

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mxlpy.analysis._ops import OpRecord
    from mxlpy.types import Array


def test_todo_and_planned_markers() -> None:
    with pytest.raises(NotImplementedError, match=r"planned: MxlPy #260"):
        todo(260, 1.0)

    @planned(260)
    class Plan:
        pass

    assert Plan.__name__ == "Plan"


def test_design_exports_resolve() -> None:
    for name in design.__all__:
        assert getattr(design, name) is not None


def test_flow_continuous_runs_through_train_policy() -> None:
    model = (
        Model()
        .add_parameters({"k": 1.0})
        .add_variables({"x": 1.0})
        .add_reaction("v", lambda k, x: k * x, args=["k", "x"], stoichiometry={"x": -1})
    )
    candidate = design.Candidate(
        name="c", observables=["x"], times=design.Free(0.3, (0.0, 5.0)), noise=0.1
    )
    best = design.optimise(
        model, {"k": 1.0}, candidate, criterion=design.DOptimal(), n_starts=2
    )
    assert best.history is not None
    assert not best.history.empty
    policy = design.train_policy(
        model,
        {"k": distributions.LogNormal(0.0, 0.3)},
        candidate,
        horizon=2,
        n_steps=2,
        batch_size=2,
        n_contrastive=3,
        seed=0,
    )
    nxt = policy(
        [(best.best, pd.DataFrame({"x": [0.5]}, index=list(_times(best.best))))]
    )
    assert nxt.name == "c"


def test_scenario_pullback_is_planned() -> None:
    model = (
        Model()
        .add_parameters({"k": 1.0})
        .add_variables({"x": 1.0})
        .add_reaction("v", lambda k, x: k * x, args=["k", "x"], stoichiometry={"x": -1})
    )
    pre = Scenario(name="pre", simulate={"kind": "timeCourse", "tEval": [0.0, 1.0]})
    leaf = Scenario(
        name="leaf", from_=pre, simulate={"kind": "timeCourse", "tEval": [0.0, 1.0]}
    )
    with pytest.raises(NotImplementedError, match=r"planned: MxlPy #294"):
        adjoint_sensitivities.scenario_pullback(
            model, {"leaf": leaf}, {"leaf": None}, ["k"]
        )


def test_condition_is_a_setting() -> None:
    data = pd.DataFrame({"x": [1.0, 2.0]}, index=[0.0, 1.0])
    c = fit.Condition(data, parameters={"k": 1.0}, noise=0.1)
    assert isinstance(c, fit.Setting)
    assert c.overridden == {"k"}
    restored = pickle.loads(pickle.dumps(c))
    assert restored.parameters == {"k": 1.0}
    assert restored.noise == 0.1
    assert c != fit.Condition(data, parameters={"k": 1.0}, noise=0.1)  # eq=False


###############################################################################
# Type-level hand-offs (checked by pyright, never run)
###############################################################################


def _flow_criteria(
    data: pd.DataFrame, target: identify.Prediction
) -> list[design.DesignCriterion]:
    return [
        design.DOptimal(target=target),
        design.AOptimal(),
        design.EOptimal(),
        design.ModifiedE(),
        design.HunterReiner(),
        design.BoxHill(),
        design.BuzziFerraris(),
        design.KullbackLeibler(),
        design.RobustMaxMin(data=data),
        design.Expected(criterion=design.DOptimal(), aggregate=0.1),
        design.PredictionWidth(data=data),
        design.ExpectedShrinkage(data=data, targets=[target]),
        design.Eig(target=target),
        design.ModelEig(),
        design.PredictiveDivergence(),
        design.CorrectionDetection(weights=["w"], mode="learn"),
        design.Pce(),
    ]


def _flow_stochastic(data: pd.DataFrame) -> list[design.StochasticCriterion]:
    return [
        design.ExpectedShrinkage(data=data, targets=["k"]),
        design.Eig(),
        design.ModelEig(),
        design.PredictiveDivergence(),
        design.Pce(),
    ]


def _flow_parameter_design(
    model: Model,
    data: pd.DataFrame,
    fitted: fit.Fit,
    candidates: list[design.Candidate],
) -> design.Design:
    fim = identify.fisher_information(model, data, fitted)
    posterior = fit.smc(model, data, prior={}).unwrap_or_err()
    samples: list[fit.Posterior] = [design.SigmaPoints(fim), posterior]
    first = design.next_experiment(
        model, fitted, candidates, criterion=design.DOptimal(), prior_information=fim
    )
    robust = design.batch(
        model,
        samples[0],
        candidates,
        k=2,
        criterion=design.Expected(criterion=design.AOptimal()),
        scheduled=first,
        prefilter=(design.DOptimal(), 5),
    )
    measured = robust.best.to_condition(data)
    updated = posterior.update(measured).unwrap_or_err()
    plot.design_scores(robust)
    return design.next_experiment(
        model, updated, candidates, criterion=design.Eig(), budget=10.0
    )


def _flow_discrimination(
    models: dict[str, tuple[Model, fit.Fit]],
    data: pd.DataFrame,
    candidates: list[design.Candidate],
) -> design.Design:
    smc = {
        k: fit.smc(m, data, prior={}).unwrap_or_err() for k, (m, _) in models.items()
    }
    probabilities = select.posterior_probabilities(smc)
    first = design.discriminate(models, candidates)
    # Each rival's posterior cloud gives its predictive distribution
    clouds = {k: (m, smc[k]) for k, (m, _) in models.items()}
    return design.batch(
        clouds,
        None,
        candidates,
        k=1,
        criterion=design.ModelEig(),
        model_weights=probabilities.to_dict(),
        scheduled=first,
    )


def _flow_adequacy(
    model: Model,
    data: pd.DataFrame,
    fitted: fit.Fit,
    candidates: list[design.Candidate],
) -> design.Design:
    check = select.adequacy(
        model, data, fitted, corrections=select.CorrectionLibrary(hidden_states=[1])
    )
    augmented, weights_fit = check.model(check.best)
    detect = design.next_experiment(
        augmented,
        weights_fit,
        candidates,
        criterion=design.CorrectionDetection(weights=check.weights(check.best)),
        wrt=check.weights(check.best),
    )
    plot.adequacy(check)
    proposals = select.propose_mechanisms(check, correction=check.best)
    return design.discriminate(proposals.rivals(), candidates, scheduled=detect)


def _flow_continuous(model: Model, candidate: design.Candidate) -> design.Policy:
    best = design.optimise(model, {"k": 1.0}, candidate, criterion=design.DOptimal())
    sets = [
        identify.profile_wise_prediction(
            model, pd.DataFrame(), {"k": 1.0}, targets=["x"]
        )
    ]
    plot.confidence_sets(sets)
    _ = best.history
    return design.train_policy(
        model, {"k": distributions.LogNormal(0.0, 0.3)}, candidate, horizon=3
    )


def _flow_294_scenario_pullback(
    model: Model,
    scenarios: Mapping[str, Scenario],
    times: Mapping[str, Array | None],
) -> adjoint_sensitivities.AdjointSensitivities:
    pullback = adjoint_sensitivities.scenario_pullback(
        model, scenarios, times, ["k"], method="discrete_adjoint"
    ).unwrap_or_err()
    via_runner = KineticRunner().scenario_pullback(model, scenarios, times, ["k"])
    _ = via_runner.unwrap_or_err().simulated
    # e.g. d (sum of squares) / d values, per scenario
    cotangents = {name: 2 * values for name, values in pullback.simulated.items()}
    one: adjoint_sensitivities.Pullback = pullback.leaf(next(iter(scenarios)))
    _ = one(pd.DataFrame()).unwrap_or_err().gradient
    return pullback(cotangents).unwrap_or_err()


def _flow_294_op_vjp_chain(records: list[OpRecord], points: pd.DataFrame) -> pd.Series:
    """Backwards over a node's records: each op's start adjoint is the next one's end."""
    after = OpVjp(lam=pd.Series({"x": 0.0}), theta=pd.Series({"k": 0.0}))
    for record in reversed(records):
        after = _op_vjp(record, points, after)
    durations = np.array([1.0, 2.0])
    taus, dtau = boundaries(durations, 0.0)
    d_tau = adjoint_jump(after.lam.to_numpy(), np.eye(1), np.ones(1), np.zeros(1))
    return after.theta + float(d_tau * dtau[-1].sum() + taus[-1])


def _flow_294_fit_grouping(
    parts: list[GradientResidual], updates: dict[str, float]
) -> Array:
    gradient = np.zeros(len(updates))
    for group in _shared_roots(parts):
        gradient += _ScenarioTree([parts[i] for i in group]).gradient(updates)
    return gradient
