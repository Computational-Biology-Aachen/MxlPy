# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from mxlpy import KineticModelBuilder, meta


def add(x: float, y: float) -> float:
    return x + y


def model_1der() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_variable("v1", initial_value=1.0)
        .add_parameter("p1", value=1.0)
        .add_derived(
            "d1",
            fn=add,
            args=["v1", "p1"],
        )
    )


def test_generate_model_code_jax() -> None:
    assert meta.generate_model_code_jax(model_1der()).full().split("\n") == [
        "import jax",
        "import jax.numpy as jnp",
        "import jax.scipy.special",
        "",
        "def model(time: jax.Array, variables: jax.Array, args: jax.Array) -> jax.Array:",
        "    (v1,) = variables",
        "",
        "    dv1dt = 0",
        "    return jnp.array([dv1dt])",
        "",
        "def derived(time: jax.Array, variables: jax.Array, args: jax.Array) -> jax.Array:",
        "    (v1,) = variables",
        "",
        "    p1 = 1.0",
        "    d1 = p1 + v1",
        "    return jnp.array([d1])",
        "",
        "def fluxes(time: jax.Array, variables: jax.Array, args: jax.Array) -> jax.Array:",
        "    (v1,) = variables",
        "",
        "    return jnp.array([])",
        "",
        "def nv(fluxes: jax.Array) -> jax.Array:",
        "    dv1dt = 0",
        "    return jnp.array([dv1dt])",
        "",
        "def inits(time: jax.Array, variables: jax.Array, args: jax.Array) -> tuple[jax.Array, jax.Array]:",
        "    v1 = 1.0",
        "    return (jnp.array([v1]), jnp.array([]))",
    ]


def test_generate_model_code_cpp() -> None:
    assert meta.generate_model_code_cpp(model_1der()).full().split("\n") == [
        "#include <array>",
        "#include <cmath>",
        "#include <utility>",
        "",
        "",
        "std::array<double, 1> model(double time, const std::array<double, 1>& variables) {",
        "    const auto [v1] = variables;",
        "    double dv1dt = 0;",
        "    return {dv1dt};",
        "}",
        "",
        "std::array<double, 1> derived(double time, const std::array<double, 1>& variables) {",
        "    const auto [v1] = variables;",
        "    double p1 = 1.0;",
        "    double d1 = p1 + v1;",
        "    return {d1};",
        "}",
        "",
        "ignored fluxes(double time, const std::array<double, 1>& variables) {",
        "    const auto [v1] = variables;",
        "    return {};",
        "}",
        "",
        "ignored nv(const std::array<double, 1>& fluxes) {",
        "    double dv1dt = 0;",
        "    return {dv1dt};",
        "}",
        "",
        "std::pair<std::array<double, 1>, std::array<double, 0>> inits() {",
        "    double v1 = 1.0;",
        "    return {{v1}, {}};",
        "}",
    ]


def test_generate_model_code_jl() -> None:
    assert meta.generate_model_code_jl(model_1der()).full().split("\n") == [
        "function model(time, variables)",
        "    v1 = variables",
        "    dv1dt = 0",
        "    return [dv1dt]",
        "end",
        "",
        "function derived(time, variables)",
        "    v1 = variables",
        "    p1 = 1.0",
        "    d1 = p1 + v1",
        "    return [d1]",
        "end",
        "",
        "function fluxes(time, variables)",
        "    v1 = variables",
        "    return []",
        "end",
        "",
        "function nv(fluxes)",
        "    dv1dt = 0",
        "    return [dv1dt]",
        "end",
        "",
        "function inits()",
        "    v1 = 1.0",
        "    return ([v1], [])",
        "end",
    ]


def test_generate_model_code_matlab() -> None:
    assert meta.generate_model_code_matlab(model_1der()).full().split("\n") == [
        "function dydt = model(time, variables)",
        "    [v1] = num2cell(variables){:};",
        "    dv1dt = 0;",
        "    dydt = [dv1dt]';",
        "end",
        "",
        "function out = derived(time, variables)",
        "    [v1] = num2cell(variables){:};",
        "    p1 = 1.0;",
        "    d1 = p1 + v1;",
        "    out = [d1];",
        "end",
        "",
        "function out = fluxes(time, variables)",
        "    [v1] = num2cell(variables){:};",
        "    out = [];",
        "end",
        "",
        "function out = nv(fluxes)",
        "    dv1dt = 0;",
        "    out = [dv1dt];",
        "end",
        "",
        "function [vars, pars] = inits()",
        "    v1 = 1.0;",
        "    vars = [v1]';",
        "    pars = []';",
        "end",
    ]


def test_generate_model_code_rs() -> None:
    assert meta.generate_model_code_rs(model_1der()).full().split("\n") == [
        "fn model(time: f64, variables: &[f64; 1]) -> [f64; 1] {",
        "    let [v1] = *variables;",
        "    let dv1dt: f64 = 0.0;",
        "    return [dv1dt]",
        "}",
        "",
        "fn derived(time: f64, variables: &[f64; 1]) -> [f64; 1] {",
        "    let [v1] = *variables;",
        "    let p1: f64 = 1.0;",
        "    let d1: f64 = p1 + v1;",
        "    return [d1]",
        "}",
        "",
        "fn fluxes(time: f64, variables: &[f64; 1]) -> ignored {",
        "    let [v1] = *variables;",
        "    return []",
        "}",
        "",
        "fn nv(fluxes: &[f64; 1]) -> ignored {",
        "    let dv1dt: f64 = 0.0;",
        "    return [dv1dt]",
        "}",
        "",
        "fn inits() -> ([f64; 1], [f64; 0]) {",
        "    let v1: f64 = 1.0;",
        "    return ([v1], [])",
        "}",
    ]


def test_generate_model_code_ts() -> None:
    assert meta.generate_model_code_ts(model_1der()).full().split("\n") == [
        "function model(time: number, variables: number[]): number[] {",
        "    const [v1] = variables;",
        "    const dv1dt: number = 0;",
        "    return [dv1dt];",
        "};",
        "",
        "function derived(time: number, variables: number[]): number[] {",
        "    const [v1] = variables;",
        "    const p1: number = 1.0;",
        "    const d1: number = p1 + v1;",
        "    return [d1];",
        "};",
        "",
        "function fluxes(time: number, variables: number[]): number[] {",
        "    const [v1] = variables;",
        "    return [];",
        "};",
        "",
        "function nv(fluxes: number[]): number[] {",
        "    const dv1dt: number = 0;",
        "    return [dv1dt];",
        "};",
        "",
        "function inits(): [number[], number[]] {",
        "    const v1: number = 1.0;",
        "    return ([v1], []);",
        "};",
    ]


def test_generate_model_code_latex() -> None:
    assert meta.generate_model_code_latex(model_1der()).full().split("\n") == [
        "\\begin{longtable}{c|c}",
        "    Parameter name & Parameter value \\\\",
        "    \\hline",
        "    \\endhead",
        "     $\\mathrm{p1}$ & $1.0$ \\\\",
        "    \\caption[Model parameters]{Model parameters}",
        "    \\label{table:model-pars}",
        "\\end{longtable}",
        "",
        "\\begin{longtable}{c|c}",
        "    Model name & Initial concentration \\\\",
        "    \\hline",
        "    \\endhead",
        "     $\\mathrm{v1}$ & $1.0$ \\\\",
        "    \\caption[Model variables]{Model variables}",
        "    \\label{table:model-vars}",
        "\\end{longtable}",
        "",
        "\\begin{dmath*}",
        "  \\mathrm{d1} = p_{1} + v_{1}",
        "\\end{dmath*}",
        "",
        "\\begin{align*}",
        "  \\frac{d\\ \\mathrm{v1}}{dt} &= 0",
        "\\end{align*}",
    ]
