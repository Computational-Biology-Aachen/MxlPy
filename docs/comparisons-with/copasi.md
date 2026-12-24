# MxlPy or COPASI?

[COPASI](https://copasi.org) is an established simulator with a graphical interface. [BasiCO](https://basico.readthedocs.io) is its Python interface.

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

## COPASI

```bash
pip install copasi-basico
```

```python
import basico
import pandas as pd

basico.new_model()
basico.add_reaction("v1", "S -> I")
basico.add_reaction("v2", "I -> P")
basico.set_species("S", initial_concentration=10)
basico.set_species("I", initial_concentration=0)
basico.set_species("P", initial_concentration=0)
basico.set_reaction_parameters(name="(v1).k1", value=1)
basico.set_reaction_parameters(name="(v2).k1", value=1)

# COPASI maps experiment columns to model objects by name
data = pd.read_csv("data.csv").rename(columns={"time": "Time", "S": "[S]", "P": "[P]"})
basico.add_experiment("experiment", data)
basico.set_fit_parameters(
    [
        {"name": "(v1).k1", "lower": 1e-3, "upper": 100, "start": 1},
        {"name": "(v2).k1", "lower": 1e-3, "upper": 100, "start": 1},
    ]
)
print(basico.run_parameter_estimation(method="Levenberg - Marquardt")["sol"])
```

Result: `k1 = 0.8055`, `k2 = 0.3015`. The small difference comes from how the two weight the residuals by default.

## Differences

| | MxlPy | COPASI with BasiCO |
|---|---|---|
| Model definition | Python functions and reactions | reaction strings, COPASI's rate laws and expressions |
| Graphical interface | no | yes (COPASI) |
| SBML | read and write | read and write |
| Stochastic simulation | no | yes |
| Metabolic control analysis | yes | yes |
| Profile likelihood | yes | yes |

## Choose COPASI if

- you or your colleagues want a graphical interface,
- you need stochastic simulation,
- your group already works with COPASI files.

## Choose MxlPy if

- you want to write rate laws as Python functions and compose models in Python,
- you want to add machine learning to a mechanistic model
  ([hybrid models](../guides/hybrid-ode-neural-network.html),
  [surrogates](../mxl-surrogates.html)),
- you want fitting, [identifiability](../guides/parameter-identifiability.html),
  [model selection](../model-selection.html) and
  [experimental design](../optimal-experimental-design.html) in one package.

---

Compared with COPASI BasiCO 0.93 on 2026-12-24. Spotted something outdated or
wrong? [Open an issue](https://github.com/Computational-Biology-Aachen/MxlPy/issues).
