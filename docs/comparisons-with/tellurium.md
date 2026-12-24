# MxlPy or Tellurium?

[Tellurium](https://tellurium.readthedocs.io) is a Python environment built around the Antimony model language and the libRoadRunner simulator. MxlPy describes models in Python itself.

## The task

A substrate turns into an intermediate and then into a product,
`S -> I -> P`. `S` and `P` were measured, and we want the two rate constants.
[`data.csv`](data.csv) has the columns `time,S,P` with 31 time points from 0 to 15,
simulated with `k1 = 0.8`, `k2 = 0.3` plus noise.

## MxlPy

```bash
pip install mxlpy pandas
```

```python
import pandas as pd
from mxlpy import Model, fit, fns


def chain() -> Model:
    return (
        Model()
        .add_variables({"S": 10.0, "I": 0.0, "P": 0.0})
        .add_parameters({"k1": 1.0, "k2": 1.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k1"], stoichiometry={"S": -1, "I": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["I", "k2"], stoichiometry={"I": -1, "P": 1}
        )
    )


data = pd.read_csv("data.csv", index_col="time")
result = fit.time_course(
    chain(),
    p0={"k1": 1.0, "k2": 1.0},
    data=data,
    minimizer=fit.LeastSquaresMinimizer(),
    standard_scale=False,
).unwrap_or_err()
print(result.best_pars)
```

Result: `k1 = 0.8050`, `k2 = 0.3016`.

## Tellurium

```bash
pip install tellurium scipy pandas six
```

```python
import pandas as pd
import tellurium as te
from scipy.optimize import least_squares

model = te.loada("""
    v1: S -> I; k1*S
    v2: I -> P; k2*I
    S = 10; I = 0; P = 0
    k1 = 1; k2 = 1
""")
# tight tolerances: the optimizer differentiates the solution numerically
model.integrator.relative_tolerance = 1e-10
model.integrator.absolute_tolerance = 1e-12
data = pd.read_csv("data.csv")


def residuals(x):
    model.resetAll()
    model.k1, model.k2 = x
    result = model.simulate(times=list(data.time), selections=["S", "P"])
    return (result - data[["S", "P"]].to_numpy()).ravel()


result = least_squares(residuals, [1.0, 1.0], bounds=(0, 100))
print(dict(zip(["k1", "k2"], result.x.tolist())))
```

Result: `k1 = 0.8050`, `k2 = 0.3016`. With the default solver tolerances the optimizer stops at `k1 = 0.798` instead.

## Differences

| | MxlPy | Tellurium |
|---|---|---|
| Model definition | Python functions and reactions | Antimony or SBML |
| SBML | read and write | read and write |
| SED-ML and COMBINE archives | no | yes |
| Stochastic (Gillespie) simulation | no | yes |
| Bifurcation analysis | no | yes |
| Metabolic control analysis | yes | yes |

## Choose Tellurium if

- you need stochastic simulation or bifurcation analysis,
- you exchange simulation experiments as SED-ML or COMBINE archives,
- you like to write models in Antimony.

## Choose MxlPy if

- you want to write rate laws as Python functions and compose models in Python,
- you want to add machine learning to a mechanistic model
  ([hybrid models](../guides/hybrid-ode-neural-network.html),
  [surrogates](../mxl-surrogates.html)),
- you want fitting, [identifiability](../guides/parameter-identifiability.html),
  [model selection](../model-selection.html) and
  [experimental design](../optimal-experimental-design.html) in one package.

---

Compared with Tellurium 2.2.13 on 2026-12-24. Spotted something outdated or
wrong? [Open an issue](https://github.com/Computational-Biology-Aachen/MxlPy/issues).
