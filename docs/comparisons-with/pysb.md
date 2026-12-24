# MxlPy or PySB?

[PySB](https://pysb.org) is a framework for rule-based models: you describe how
molecules bind and change, and the reaction network is generated from the rules.
In MxlPy you list the reactions and their rate laws.

## The task

A receptor `R` binds a ligand `L` and is phosphorylated while bound.

## PySB

```bash
pip install pysb bionetgen
```

```python
# PySB's Model() declares the components as module globals
import numpy as np
from pysb import Initial, Model, Monomer, Observable, Parameter, Rule
from pysb.simulator import ScipyOdeSimulator

# A protein that binds a ligand and is then phosphorylated
Model()
Monomer("L", ["b"])
Monomer("R", ["b", "state"], {"state": ["u", "p"]})
Parameter("L0", 10)
Parameter("R0", 5)
Initial(L(b=None), L0)
Initial(R(b=None, state="u"), R0)
Parameter("kf", 0.1)
Parameter("kr", 0.5)
Parameter("kp", 0.3)
Rule("bind", L(b=None) + R(b=None) | L(b=1) % R(b=1), kf, kr)
Rule("phosphorylate", R(b=1, state="u") % L(b=1) >> R(b=1, state="p") % L(b=1), kp)
Observable("R_p", R(state="p"))

result = ScipyOdeSimulator(model, tspan=np.linspace(0, 30, 31)).run()
print(len(model.species), "species", len(model.reactions), "reactions")
print("R_p(30) =", result.observables["R_p"][-1])
```

PySB generates 5 species and 5 reactions from the two rules. Result:
`R_p(30) = 4.9508`.

## MxlPy

```bash
pip install mxlpy
```

```python
import numpy as np
from mxlpy import Model, Simulator, fns


def receptor() -> Model:
    return (
        Model()
        .add_variables({"L": 10.0, "R": 5.0, "LR": 0.0, "LRp": 0.0, "Rp": 0.0})
        .add_parameters({"kf": 0.1, "kr": 0.5, "kp": 0.3})
        # PySB derives these five reactions and species from its two rules
        .add_reaction(
            "bind",
            fns.mass_action_2s,
            args=["L", "R", "kf"],
            stoichiometry={"L": -1, "R": -1, "LR": 1},
        )
        .add_reaction(
            "unbind",
            fns.mass_action_1s,
            args=["LR", "kr"],
            stoichiometry={"L": 1, "R": 1, "LR": -1},
        )
        .add_reaction(
            "phosphorylate",
            fns.mass_action_1s,
            args=["LR", "kp"],
            stoichiometry={"LR": -1, "LRp": 1},
        )
        .add_reaction(
            "unbind_p",
            fns.mass_action_1s,
            args=["LRp", "kr"],
            stoichiometry={"L": 1, "Rp": 1, "LRp": -1},
        )
        .add_reaction(
            "bind_p",
            fns.mass_action_2s,
            args=["L", "Rp", "kf"],
            stoichiometry={"L": -1, "Rp": -1, "LRp": 1},
        )
    )


variables, _ = (
    Simulator(receptor())
    .simulate_time_course(np.linspace(0, 30, 31))
    .get_result()
    .unwrap_or_err()
)
# the observable R(state="p") counts free and bound phosphorylated receptor
print("R_p(30) =", variables[["LRp", "Rp"]].iloc[-1].sum())
```

Result: `R_p(30) = 4.9508`.

## Differences

| | MxlPy | PySB |
|---|---|---|
| Model definition | reactions with rate functions | rules on molecules with binding sites |
| Network generation from rules | no | yes (BioNetGen) |
| Stochastic simulation | no | yes |
| Parameter fitting | included | combine with an external optimizer |
| Metabolic control analysis | yes | no dedicated module |
| SBML | read and write | read and write |

## Choose PySB if

- binding sites and modification states would multiply into many species,
- you need stochastic simulation of such a network.

## Choose MxlPy if

- your network is small enough to write down, such as a metabolic pathway,
- your rate laws are not mass action, or are your own functions,
- you want to [fit](../guides/fit-ode-parameters.html) and analyse the model in
  the same package.

---

Compared with PySB 1.17.0 on 2026-12-24. Spotted something outdated or wrong?
[Open an issue](https://github.com/Computational-Biology-Aachen/MxlPy/issues).
