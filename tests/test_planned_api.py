# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""The planned OED API (#260-#271) as type-checked skeleton code.

The `_flow_*` functions are never run (the skeleton raises): pyright checks
that the results of each step fit the next one (criteria satisfy the
protocols, posteriors are `fit.Posterior`s, the adequacy / proposal / SMC
hand-offs are valid design inputs).
"""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from mxlpy import Model, design, fit, identify, plot, select
from mxlpy._planned import planned, todo

if TYPE_CHECKING:
    from collections.abc import Callable


def test_todo_and_planned_markers() -> None:
    with pytest.raises(NotImplementedError, match=r"planned: MxlPy #260"):
        todo(260, 1.0)

    @planned(260)
    class Plan:
        pass

    assert Plan.__name__ == "Plan"


@pytest.mark.parametrize(
    ("call", "issue"),
    [
        (
            lambda: design.train_policy(
                Model(),
                {},
                design.Candidate(
                    name="c", observables=["x"], times=design.Free(1.0, (0.0, 2.0))
                ),
                horizon=1,
            ),
            271,
        ),
    ],
)
def test_planned_api_raises(call: Callable[[], object], issue: int) -> None:
    with pytest.raises(NotImplementedError, match=rf"planned: MxlPy #{issue}$"):
        call()


def test_design_exports_resolve() -> None:
    for name in design.__all__:
        assert getattr(design, name) is not None


def test_flow_continuous_runs_up_to_train_policy() -> None:
    model = (
        Model()
        .add_parameters({"k": 1.0})
        .add_variables({"x": 1.0})
        .add_reaction("v", lambda k, x: k * x, args=["k", "x"], stoichiometry={"x": -1})
    )
    candidate = design.Candidate(
        name="c", observables=["x"], times=design.Free(0.3, (0.0, 5.0))
    )
    best = design.optimise(
        model, {"k": 1.0}, candidate, criterion=design.DOptimal(), n_starts=2
    )
    assert best.history is not None
    assert not best.history.empty
    with pytest.raises(NotImplementedError, match=r"planned: MxlPy #271$"):
        design.train_policy(model, {}, candidate, horizon=3)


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
        design.Ace(),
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
    return design.train_policy(model, {}, candidate, horizon=3)
