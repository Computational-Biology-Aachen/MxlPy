<p align="center">
    <img src="https://raw.githubusercontent.com/Computational-Biology-Aachen/MxlPy/refs/heads/main/docs/assets/logo-diagram.png" width="600px" alt='mxlpy-logo'>
</p>



# MxlPy

[docs-badge]: https://img.shields.io/badge/docs-main-green.svg?style=flat-square
[docs]: https://cpbl.rwth-aachen.de/MxlPy/latest/index.html

[![pypi](https://img.shields.io/pypi/v/mxlpy.svg)](https://pypi.python.org/pypi/mxlpy)
[![docs][docs-badge]][docs]
![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)
![Coverage](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fgist.github.com%2Fmarvinvanaalst%2F98ab3ce1db511de42f9871e91d85e4cd%2Fraw%2Fcoverage.json&query=%24.message&label=Coverage&color=%24.color&suffix=%20%25)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![security: bandit](https://img.shields.io/badge/security-bandit-yellow.svg)](https://github.com/PyCQA/bandit)
[![PyPI Downloads](https://static.pepy.tech/badge/mxlpy)](https://pepy.tech/projects/mxlpy)
[![mxl-e2e](https://img.shields.io/github/actions/workflow/status/Computational-Biology-Aachen/MxlPy/e2e.yml?branch=main&label=mxl-e2e&style=flat-square)](https://github.com/Computational-Biology-Aachen/MxlPy/actions/workflows/e2e.yml)

MxlPy (pronounced "em axe el pie") is a Python package to build, simulate, fit and analyse ODE and kinetic models, and to combine them with machine learning (mechanistic learning, Mxl) for explainable, data-informed solutions.

```python
from mxlpy import Model, Simulator, fns

model = (
    Model()
    .add_variables({"S": 10.0, "P": 0.0})
    .add_parameters({"k": 0.5})
    .add_reaction(
        "v", fns.mass_action_1s, args=["S", "k"], stoichiometry={"S": -1, "P": 1}
    )
)

concentrations, fluxes = Simulator(model).simulate(10).get_result().unwrap_or_err()
concentrations.plot()
```

Guides:

- [Fit ODE parameters to time-course data](https://cpbl.rwth-aachen.de/MxlPy/latest/guides/fit-ode-parameters.html)
- [Build a kinetic model of a reaction network](https://cpbl.rwth-aachen.de/MxlPy/latest/guides/build-kinetic-model.html)
- [SciPy `solve_ivp` or MxlPy?](https://cpbl.rwth-aachen.de/MxlPy/latest/guides/scipy-solve-ivp-vs-mxlpy.html)
- [Steady states over a range of parameters](https://cpbl.rwth-aachen.de/MxlPy/latest/guides/steady-states-and-scans.html)
- [Metabolic control analysis](https://cpbl.rwth-aachen.de/MxlPy/latest/guides/metabolic-control-analysis.html)
- [Global and local sensitivity analysis](https://cpbl.rwth-aachen.de/MxlPy/latest/guides/sensitivity-analysis.html)
- [Check parameter identifiability](https://cpbl.rwth-aachen.de/MxlPy/latest/guides/parameter-identifiability.html)
- [Combine an ODE model with a neural network](https://cpbl.rwth-aachen.de/MxlPy/latest/guides/hybrid-ode-neural-network.html)
- [Load, simulate and fit an SBML model](https://cpbl.rwth-aachen.de/MxlPy/latest/guides/sbml-simulate-and-fit.html)
- [Solve the same model many times faster](https://cpbl.rwth-aachen.de/MxlPy/latest/guides/speed-up-ode-solving.html)

Comparisons: [Tellurium](https://cpbl.rwth-aachen.de/MxlPy/latest/comparisons-with/tellurium.html), [COPASI](https://cpbl.rwth-aachen.de/MxlPy/latest/comparisons-with/copasi.html), [PySB](https://cpbl.rwth-aachen.de/MxlPy/latest/comparisons-with/pysb.html), [pyPESTO](https://cpbl.rwth-aachen.de/MxlPy/latest/comparisons-with/pypesto.html)

Use it to
[fit parameters to data](https://cpbl.rwth-aachen.de/MxlPy/latest/fitting.html),
[scan parameters](https://cpbl.rwth-aachen.de/MxlPy/latest/scans.html),
run [metabolic control analysis](https://cpbl.rwth-aachen.de/MxlPy/latest/mca.html) and
[sensitivity analysis](https://cpbl.rwth-aachen.de/MxlPy/latest/sensitivity.html),
check [identifiability](https://cpbl.rwth-aachen.de/MxlPy/latest/parameter_identifiability.html)
or train [universal differential equations](https://cpbl.rwth-aachen.de/MxlPy/latest/mxl-ude.html).

## Documentation

You can find extensive documentation directly here on [github][docs]

## Installation

You can install mxlpy using pip: `pip install mxlpy`.

Due to their sizes, the machine learning packages are optional dependencies. You can install them using

```shell
# One of them respectively
pip install mxlpy[torch]
pip install mxlpy[tensorflow]
pip install mxlpy[keras]
pip install mxlpy[jax]
pip install mxlpy[sr]

# together
pip install mxlpy[torch, tensorflow, keras, jax, sr]
```

For the fast `Native` integrator, which compiles your model to machine code and solves it with compiled Radau, LSODA and CVODE solvers, install the `native` extra.
It pulls in [mxlpy-native](https://pypi.org/project/mxlpy-native/) (with `llvmlite`), which has wheels for Linux x86_64 and aarch64, macOS arm64 and Windows amd64 and arm64.
On every other platform it installs a WASM backend (`wasmtime`) instead, which runs the same solvers without a compiler, a little slower.

```shell
pip install mxlpy[native]

# force the WASM backend
pip install mxlpy[native-wasm]
```

If something doesn't load, `python -m mxlpy_native` reports what's installed and how to fix each failure.

For the CVODE solver from the [SUNDIALS](https://computing.llnl.gov/projects/sundials) suite, install the `sundials` extra, which uses the official [sundials4py](https://pypi.org/project/sundials4py/) bindings.
It has wheels for Linux x86_64, macOS and Windows x64; on other platforms (e.g. Linux aarch64) the extra installs nothing and mxlpy falls back to the Scipy integrator.

```shell
pip install mxlpy[sundials]
```

Alternatively, if you want access to the sundials solver suite via the [assimulo](https://jmodelica.org/assimulo/) package, we recommend setting up a virtual environment via [pixi](https://pixi.sh/) or [mamba / conda](https://mamba.readthedocs.io/en/latest/) using the [conda-forge](https://conda-forge.org/) channel.

```bash
pixi init
pixi add python assimulo
pixi add --pypi mxlpy
```

## How to cite

If you use this software in your scientific work, please cite [this article](https://doi.org/10.1101/2025.05.06.652335):

- [doi](https://doi.org/10.1101/2025.05.06.652335)
- [bibtex file](https://github.com/Computational-Biology-Aachen/MxlPy/citation.bibtex)


## Development setup

You have two choices here, using `uv` (pypi-only) or using `pixi` (conda-forge, including assimulo)

### uv

- Install `uv` as described in [the docs](https://docs.astral.sh/uv/getting-started/installation/).
- Run `uv sync --all-extras --all-groups` to install dependencies locally

### pixi

- Install `pixi` as described in [the docs](https://pixi.sh/latest/#installation)
- Run `pixi install --frozen`


## LLMs

We support the [llms.txt](https://llmstxt.org/) convention for making documentation available to large language models and the applications that make use of them. It is located at [docs/llms.txt](https://github.com/Computational-Biology-Aachen/MxlPy/tree/main/docs/llms.txt)

## Tool family 🏠

`MxlPy` is part of a larger family of tools that are designed with a similar set of abstractions. Check them out!

- [MxlBricks](https://github.com/Computational-Biology-Aachen/mxl-bricks) is built on top of `MxlPy` to build mechanistic models composed of pre-defined reactions (bricks)
- [MxlModels](https://github.com/Computational-Biology-Aachen/mxl-models) supplies flat, single-file versions of MxlBricks models for easy inspection
- [MxlWeb](https://github.com/Computational-Biology-Aachen/mxl-web) brings simulation of mechanistic models to the browser!
- [pysbml](https://github.com/Computational-Biology-Aachen/pysbml) simplifies SBML models for import/export with MxlPy
- [Parameteriser](https://gitlab.com/marvin.vanaalst/parameteriser) looks up kinetic parameters from BRENDA and other databases
