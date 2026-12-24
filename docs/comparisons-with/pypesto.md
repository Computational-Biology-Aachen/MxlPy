# MxlPy or pyPESTO?

[pyPESTO](https://pypesto.readthedocs.io) is a toolbox for parameter estimation. It doesn't describe models itself: you pass it an objective function or a PEtab problem. MxlPy covers model building and fitting.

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

## pyPESTO

```bash
pip install pypesto scipy pandas
```

```python
import numpy as np
import pandas as pd
import pypesto
import pypesto.optimize
from scipy.integrate import solve_ivp

data = pd.read_csv("data.csv")


def rhs(t, y, k1, k2):
    s, i, _p = y
    return [-k1 * s, k1 * s - k2 * i, k2 * i]


def cost(x):
    solution = solve_ivp(
        rhs, (0, 15), [10, 0, 0], args=tuple(x), t_eval=data.time, rtol=1e-8, atol=1e-8
    )
    return 0.5 * np.sum((solution.y[[0, 2]].T - data[["S", "P"]].to_numpy()) ** 2)


# the same starting point as for the other tools, plus four random ones
problem = pypesto.Problem(
    objective=pypesto.Objective(fun=cost),
    lb=[1e-3, 1e-3],
    ub=[100, 100],
    x_guesses=[[1.0, 1.0]],
)
result = pypesto.optimize.minimize(problem, n_starts=5, progress_bar=False)
print(dict(zip(["k1", "k2"], result.optimize_result[0].x.tolist())))
```

Result: `k1 = 0.8050`, `k2 = 0.3016`.

## Differences

| | MxlPy | pyPESTO |
|---|---|---|
| Model definition | included | your own code, or AMICI and RoadRunner for SBML |
| PEtab problems | no | yes |
| Multi-start optimization | yes | yes |
| Profile likelihood | yes | yes |
| MCMC sampling | yes | yes, several samplers |

## Choose pyPESTO if

- your estimation problem is specified in PEtab,
- you have a large SBML model and want to use it with AMICI,
- you want to choose among many optimizers and samplers, or your objective
  isn't an ODE model at all.

## Choose MxlPy if

- you want to write rate laws as Python functions and compose models in Python,
- you want to add machine learning to a mechanistic model
  ([hybrid models](../guides/hybrid-ode-neural-network.html),
  [surrogates](../mxl-surrogates.html)),
- you want fitting, [identifiability](../guides/parameter-identifiability.html),
  [model selection](../model-selection.html) and
  [experimental design](../optimal-experimental-design.html) in one package.

---

Compared with pyPESTO 0.8.0 on 2026-12-24. Spotted something outdated or
wrong? [Open an issue](https://github.com/Computational-Biology-Aachen/MxlPy/issues).
