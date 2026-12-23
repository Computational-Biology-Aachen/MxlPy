# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import ast
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mxlpy import KineticModelBuilder, Simulator, design, fit, fns, lab
from mxlpy.fit import diagnostics
from mxlpy.identify import ProfileLikelihood2D
from mxlpy.lab import report as report_module
from mxlpy.lab import views
from mxlpy.lab._core import STEPS, StepResult, goodness_of_fit
from mxlpy.lab.runtime import Estimate, RuntimeModel, fit_evaluations
from mxlpy.lab.steps import experiment, identifiability
from mxlpy.lab.steps.uncertainty import _predictive
from mxlpy.lab.store import RunLockedError, RunStore, to_json

T = np.linspace(0.25, 8, 20)
SIGMA = 0.01
FAST: dict[str, Any] = {
    "n_samples": 4,
    "n_starts": 3,
    "n_pull_starts": 2,
    "prediction_times": 3,
    "parallel": False,
    "max_hidden": 1,
    "structure_search": False,
}


def _decay(k1: float = 0.5) -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k1": k1, "k2": 2.0})
        .add_variables({"x": 2.0, "y": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k1"], stoichiometry={"x": -1, "y": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["y", "k2"], stoichiometry={"y": -1}
        )
    )


def _data(model: KineticModelBuilder, seed: int, x0: float = 2.0) -> pd.DataFrame:
    model = model.update_variable("x", x0)
    res = Simulator(model).simulate_time_course(T).get_result().unwrap_or_err()
    d = res.variables.loc[T, ["x", "y"]]
    return d + np.random.default_rng(seed).normal(0, SIGMA, d.shape)


###############################################################################
# Statistics, runtime, store
###############################################################################


def test_estimate_sigma_from_replicates_and_differences() -> None:
    rng = np.random.default_rng(0)
    t = np.repeat(np.linspace(0, 10, 30), 3)
    clean = pd.DataFrame({"a": np.sin(t), "b": t})
    noisy = clean + rng.normal(0, [0.05, 0.2], clean.shape)
    noisy.index = t
    replicates = diagnostics.estimate_sigma(noisy).to_dict()
    assert replicates["a"] == pytest.approx(0.05, rel=0.25)
    assert replicates["b"] == pytest.approx(0.2, rel=0.25)
    # without replicates: pseudo-residuals, accurate for densely sampled data
    t_dense = np.linspace(0, 10, 200)
    dense = pd.DataFrame(
        {"a": np.sin(t_dense) + rng.normal(0, 0.05, t_dense.size)}, index=t_dense
    )
    assert diagnostics.estimate_sigma(dense).to_dict()["a"] == pytest.approx(
        0.05, rel=0.2
    )
    # exactly smooth data: a fraction of the RMS instead of zero
    linear = pd.DataFrame({"a": np.linspace(1, 2, 10)}, index=np.arange(10.0))
    assert diagnostics.estimate_sigma(linear).to_dict()["a"] > 0


def test_residual_tests() -> None:
    rng = np.random.default_rng(1)
    white = rng.normal(size=200)
    structured = np.sin(np.linspace(0, 6, 200)) + 0.1 * white
    assert diagnostics.runs_test(white) > 0.01
    assert diagnostics.runs_test(structured) < 1e-6
    assert diagnostics.ljung_box(white) > 0.01
    assert diagnostics.ljung_box(structured) < 1e-6
    check = diagnostics.check_residuals(
        {"d": pd.DataFrame({"w": white, "s": structured})}, significance=0.05
    )
    assert not check.passed
    assert list(check.flagged.index) == [("d", "s")]
    standardised = pd.DataFrame({"x": np.full(100, 1.0)})
    gof = diagnostics.chi2_test(standardised, n_parameters=2)
    assert gof.chi2 == 100.0
    assert gof.dof == 98
    assert gof.passed(0.05)


def test_runtime_model() -> None:
    runtime = RuntimeModel()
    runtime.seed(simulation=0.01, sensitivity=0.05, n_reference=4)
    typical, high = runtime.per_evaluation(4)
    assert typical == pytest.approx(0.02 + 0.04)
    assert high > typical
    est = runtime.estimate(fit_evaluations(4), 4)
    assert est.low < est.typical < est.high
    for _ in range(10):
        runtime.observe(0.2, 4)
    assert runtime.per_evaluation(4)[0] == pytest.approx(0.2)
    # other parameter counts are scaled by how far off the seed was
    assert runtime.per_evaluation(2)[0] > runtime._seeded(2)
    restored = RuntimeModel.from_dict(json.loads(json.dumps(runtime.to_dict())))
    assert restored.per_evaluation(4) == runtime.per_evaluation(4)
    total = Estimate(1, 2, 3) + Estimate(1, 1, 1)
    assert (total.low, total.typical, total.high) == (2, 3, 4)
    assert "s" in str(total)


def test_store(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "run")
    store.write_decision("fit", {"values": {"a": 1}, "source": "user"})
    assert store.decisions() == {"fit": {"values": {"a": 1}, "source": "user"}}
    store.drop_decision("fit")
    assert store.decisions() == {}
    store.append_event({"kind": "x"})
    with store.events_file.open("a") as f:
        f.write('{"kind": "partial"')  # a line still being written
    events, offset = store.read_events()
    assert [e["kind"] for e in events] == ["x"]
    again, offset2 = store.read_events(offset)
    assert again == []
    assert offset2 == offset
    assert to_json({"a": math.nan, "b": np.float64(1.5), "c": pd.Series({"x": 1})}) == {
        "a": None,
        "b": 1.5,
        "c": {"x": 1},
    }


def test_config_of_old_run_directories_loads() -> None:
    config = lab.LabConfig.from_dict({"sigma": {"a": 0.1}, "n_pull_fits": 3})
    assert config.noise == {"a": 0.1}
    assert config.n_pull_starts == 3


def test_parse_duration() -> None:
    from mxlpy.lab._core import parse_duration  # noqa: PLC0415

    assert parse_duration("2h") == 7200
    assert parse_duration("30min") == 1800
    assert parse_duration("90 s") == 90
    assert parse_duration(12) == 12
    assert parse_duration(None) is None
    with pytest.raises(ValueError, match="Can't read"):
        parse_duration("soon")


###############################################################################
# The lab
###############################################################################


@pytest.fixture(scope="module")
def two_sets() -> dict[str, fit.Condition | pd.DataFrame]:
    scaled = _data(_decay(), 2, x0=3.0).rename(columns={"y": "y_au"})
    scaled["y_au"] *= 5
    return {"a": _data(_decay(), 1), "b": fit.Condition(scaled, y0={"x": 3.0})}


def test_lab_runs_to_the_fit(tmp_path: Path, two_sets: dict) -> None:
    events: list[lab.LabEvent] = []
    run = lab.FittingLab(
        _decay(),
        two_sets,
        tmp_path / "run",
        observables={"y_au": lab.Observable("y", scale=True)},
        **FAST,
    )
    run.on_event(events.append)
    setup = run.step0_setup()
    assert setup.summary["targets"] == {"x": "x", "y": "y", "y_au": "y"}
    # y and y_au are different columns, x is pooled over both data sets
    assert setup.summary["sigma_source"] == {
        "a": "estimated (pooled)",
        "b": "estimated (pooled)",
    }
    assert setup.summary["sigma"]["a"]["x"] == setup.summary["sigma"]["b"]["x"]
    assert "scale_y_au" in setup.summary["candidates"]
    # the scale starts at the data's ratio
    current = setup.artifacts["current"]
    assert current.estimates["scale_y_au"] == pytest.approx(5.0, rel=0.1)
    # a failed simulation ("b") makes χ² infinite, with the dof of the others
    data_a = current.conditions["a"].data
    failed = goodness_of_fit(current, {"a": data_a * 0.0}, 1)
    assert failed.chi2 == math.inf
    assert failed.dof == int(np.isfinite(data_a.to_numpy()).sum()) - 1

    params = run.step1_select_parameters()
    assert set(params.proposal["parameters"]) == {"k1", "k2", "scale_y_au"}
    assert params.summary["rank"] == 3

    res = run.step2_fit()
    assert res.passed
    assert res.proposal["next"] == "identifiability"
    assert res.summary["estimates"]["scale_y_au"] == pytest.approx(5.0, rel=0.05)
    assert run.decisions()["parameters"]["source"] == "implicit"
    # constant noise: χ² of the standardised residuals is twice the NLL
    joint = res.summary["joint"]
    assert joint["chi2"] == pytest.approx(2 * joint["nll"])
    assert {e.kind for e in events} >= {"started", "progress", "finished"}
    assert all(e.step in {"setup", "parameters", "fit"} for e in events)

    # the run directory holds everything
    store = run.store
    assert json.loads(store.config_file.read_text())["n_starts"] == 3
    assert (store.step_dir("fit") / "result.json").exists()
    lines = store.events_file.read_text().splitlines()
    assert any(json.loads(i).get("step") == "fit" for i in lines)

    # resuming reuses the results
    resumed = lab.FittingLab.resume(tmp_path / "run")
    assert resumed.is_current("fit")
    assert resumed.step2_fit().summary == res.summary

    # a different decision makes the later steps outdated
    resumed.decide("parameters", parameters=["k1", "scale_y_au"])
    assert resumed.is_current("parameters")
    assert not resumed.is_current("fit")
    refit = resumed.step2_fit()
    assert set(refit.summary["estimates"]) == {"k1", "scale_y_au"}
    with pytest.raises(ValueError, match="decides"):
        resumed.decide("parameters", nope=1)


def test_run_stops_at_open_gates(tmp_path: Path) -> None:
    run = lab.FittingLab(_decay(), _data(_decay(), 3), tmp_path / "run", **FAST)
    first = run.run()
    assert first is not None
    assert first.step == "setup"
    second = run.run()
    assert second is not None
    assert second.step == "setup"  # still undecided
    run.decide("setup")
    assert run.run().step == "parameters"  # type: ignore[union-attr]
    assert "gate: user" in repr(run)


def test_inputs_are_checked(tmp_path: Path) -> None:
    data = _data(_decay(), 4).rename(columns={"y": "unknown"})
    run = lab.FittingLab(_decay(), data, tmp_path / "a", **FAST)
    with pytest.raises(ValueError, match="no model output"):
        run.step0_setup()
    run = lab.FittingLab(_decay(), _data(_decay(), 4).iloc[-1], tmp_path / "b", **FAST)
    with pytest.raises(TypeError, match="time courses"):
        run.step0_setup()
    with pytest.raises(KeyError, match="unknown data sets"):
        lab.FittingLab(_decay(), _data(_decay(), 4), tmp_path / "c", noise={"x": 1.0})
    with pytest.raises(FileNotFoundError):
        lab.FittingLab.resume(tmp_path / "missing")


def test_identifiability_proposes_fixing(tmp_path: Path) -> None:
    # Only the product k1 * k3 enters the dynamics
    model = (
        KineticModelBuilder()
        .add_parameters({"k1": 0.5, "k3": 2.0})
        .add_variables({"x": 2.0})
        .add_reaction(
            "v", fns.mass_action_2s, args=["x", "k1", "k3"], stoichiometry={"x": -1}
        )
    )
    res = Simulator(model).simulate_time_course(T).get_result().unwrap_or_err()
    data = res.variables.loc[T, ["x"]] + np.random.default_rng(5).normal(
        0, SIGMA, (len(T), 1)
    )
    run = lab.FittingLab(model, data, tmp_path / "run", **FAST)
    run.step1_select_parameters()
    # step 1 drops one of the collinear pair; force both to test step 4
    run.decide("parameters", parameters=["k1", "k3"])
    ident = run.step4_identifiability()
    assert not ident.passed
    assert len(ident.proposal["fix"]) == 1
    assert ident.proposal["refit"]
    assert any("combination" in m for m in ident.messages)
    result = run.step5_uncertainty()
    current = run._state().current("uncertainty")
    assert set(current.fixed) == set(ident.proposal["fix"])
    assert len(current.estimates) == 1
    assert len(result.summary["bands"]) == 1


def test_collinear_parameters_are_dropped(tmp_path: Path) -> None:
    model = (
        KineticModelBuilder()
        .add_parameters({"k1": 0.5, "k3": 2.0})
        .add_variables({"x": 2.0})
        .add_reaction(
            "v", fns.mass_action_2s, args=["x", "k1", "k3"], stoichiometry={"x": -1}
        )
    )
    res = Simulator(model).simulate_time_course(T).get_result().unwrap_or_err()
    run = lab.FittingLab(model, res.variables.loc[T, ["x"]], tmp_path / "run", **FAST)
    params = run.step1_select_parameters()
    assert len(params.proposal["parameters"]) == 1
    statuses = {v["status"] for v in params.summary["parameters"].values()}
    assert any(s.startswith("collinear with") for s in statuses)


def test_condition_specific_parameters(tmp_path: Path) -> None:
    data = {"wt": _data(_decay(0.5), 1), "mut": _data(_decay(1.5), 2)}
    run = lab.FittingLab(_decay(), data, tmp_path / "run", **FAST)
    res = run.step2_fit()
    assert res.proposal["local"] == {"mut": {"k1": "k1__mut"}}
    assert res.passed
    current = run._state().current("identifiability")
    assert current.estimates["k1__mut"] == pytest.approx(1.5, rel=0.05)
    assert current.estimates["k1"] == pytest.approx(0.5, rel=0.05)
    # declining the structure keeps the parameters shared
    run.decide("fit", local={})
    current = run._state().current("identifiability")
    assert "k1__mut" not in current.estimates


def test_condition_specific_skips_linear_and_negative_estimates(
    tmp_path: Path,
) -> None:
    # The negative offset is fitted linearly, x0 is an initial value: neither
    # can get a fold-change
    data = {}
    for name, k1, seed in (("wt", 0.5, 1), ("mut", 1.5, 2)):
        d = _data(_decay(k1), seed).rename(columns={"y": "y_bg"})
        d["y_bg"] -= 0.5
        data[name] = d
    run = lab.FittingLab(
        _decay(),
        data,
        tmp_path / "run",
        parameters=["k1", "k2", "x"],
        observables={"y_bg": lab.Observable("y", offset=True)},
        **FAST,
    )
    run.step0_setup()
    run.decide("parameters", parameters=["k1", "k2", "x", "offset_y_bg"])
    res = run.step2_fit()
    assert res.summary["estimates"]["offset_y_bg"] < 0
    specific = res.artifacts["condition_specific"]
    assert set(specific.path.columns.get_level_values("parameter")) == {"k1", "k2"}
    assert res.proposal["local"] == {"mut": {"k1": "k1__mut"}}


def test_diagnose_missing_delay(tmp_path: Path) -> None:
    truth = (
        KineticModelBuilder()
        .add_parameters({"k": 1.0, "kx": 0.7})
        .add_variables({"S": 1.0, "X": 0.0, "P": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k"], stoichiometry={"S": -1, "X": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["X", "kx"], stoichiometry={"X": -1, "P": 1}
        )
    )
    mech = (
        KineticModelBuilder()
        .add_parameters({"k": 1.0})
        .add_variables({"S": 1.0, "P": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k"], stoichiometry={"S": -1, "P": 1}
        )
    )
    res = Simulator(truth).simulate_time_course(T).get_result().unwrap_or_err()
    data = res.variables.loc[T, ["S", "P"]]
    data += np.random.default_rng(0).normal(0, SIGMA, data.shape)
    settings: dict[str, Any] = {**FAST, "structure_search": True}
    run = lab.FittingLab(mech, data, tmp_path / "run", **settings)
    assert not run.step2_fit().passed
    diag = run.step3_diagnose()
    assert diag.summary["chosen_hidden"] == 1
    assert diag.proposal["model"] == "delay[P]"
    current = run._state().current("identifiability")
    assert "kdelay_P" in current.estimates
    assert "P_delay1" in current.model.get_variable_names()


_EXTERNAL = (
    re.compile(
        r"""(?:src|href|action|srcset)\s*=\s*["']?\s*(?:https?:)?//""", re.IGNORECASE
    ),
    re.compile(r"""url\(\s*["']?\s*(?:https?:)?//""", re.IGNORECASE),
    re.compile(r"@import", re.IGNORECASE),
    re.compile(r"<link\b", re.IGNORECASE),
    re.compile(r"<script[^>]*\bsrc=", re.IGNORECASE),
)
_DATA = re.compile(
    r'<script type="application/json" id="report-data">(.*?)</script>', re.DOTALL
)
# A typical lab report, bundle and views, stays below this (bytes)
_REPORT_BUDGET = 2_000_000


def _assert_self_contained(page: str) -> None:
    for pattern in _EXTERNAL:
        assert not pattern.search(page), pattern.pattern


@pytest.mark.timeout(300)
def test_report(tmp_path: Path) -> None:
    run = lab.FittingLab(_decay(), _data(_decay(), 6), tmp_path / "run", **FAST)
    run.run(auto=True)
    path = run.report()
    page = path.read_text(encoding="utf-8")
    _assert_self_contained(page)
    assert 'style="color-scheme: light"' in page  # light also in a dark OS
    # design's font, inlined: report.html opens offline
    assert re.search(
        r'@font-face\{[^}]*src:url\(data:font/woff2;base64,[^}]*font-family:"?Space Grotesk',
        page,
    )
    match = _DATA.search(page)
    assert match is not None
    data = json.loads(match.group(1))
    assert [v["step"] for v in data["steps"]] == list(STEPS)
    fit_view = data["steps"][2]
    assert [c["id"] for c in fit_view["charts"]][-1] == "waterfall"
    # report.json carries the same views
    report = json.loads((tmp_path / "run" / "report.json").read_text())
    assert set(report["steps"]) >= {"setup", "parameters", "fit"}
    assert report["views"] == data
    # without JavaScript: the findings and tables
    noscript = page[page.index("<noscript>") : page.index("</noscript>")]
    assert "2 · Fit" in noscript
    assert "<table>" in noscript
    bundle = sum(
        (report_module.BUNDLE / f).stat().st_size for f in ("report.js", "report.css")
    )
    print(  # noqa: T201
        f"report.html: {len(page.encode()) / 1e3:.0f} kB "
        f"(bundle {bundle / 1e3:.0f} kB, views {len(match.group(1)) / 1e3:.0f} kB), "
        f"budget {_REPORT_BUDGET / 1e3:.0f} kB"
    )
    assert len(page.encode()) <= _REPORT_BUDGET
    # only report.json
    path.unlink()
    assert run.report(html=False) == path
    assert not path.exists()
    assert (tmp_path / "run" / "report.json").exists()


def test_report_escapes_script_and_non_finite_values() -> None:
    nasty = "</script><!-- <script>alert(1)</script>"
    data = {
        "run_dir": nasty,
        "overview": {"active_time": 1.0, "time_budget": None, "steps": []},
        "steps": [
            {
                "step": "fit",
                "number": 2,
                "title": "Fit",
                "status": "done",
                "current": True,
                "decision": None,
                "result": {"messages": [nasty], "skipped": False, "duration": 1.0},
                "charts": [
                    views.chart(
                        "c", nasty, [views.series(nasty, [0, 1], [math.nan, 1.0])]
                    )
                ],
                "tables": [
                    {
                        "id": "t",
                        "title": nasty,
                        "columns": ["a"],
                        "rows": [[math.inf], [-math.inf], [math.nan]],
                    }
                ],
            }
        ],
    }
    page = report_module.render_report(data)
    _assert_self_contained(page)
    # the data block and the bundle end only where they should
    assert page.count("</script") == 2
    assert "<!--" not in page
    assert "<script>alert" not in page
    match = _DATA.search(page)
    assert match is not None
    parsed = json.loads(match.group(1))
    assert parsed["run_dir"] == nasty
    assert parsed["steps"][0]["charts"][0]["series"][0]["y"] == [None, 1.0]
    assert parsed["steps"][0]["tables"][0]["rows"] == [[None], [None], [None]]


def test_report_needs_no_matplotlib() -> None:
    source = Path(report_module.__file__).read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            imported |= {f"{node.module}.{a.name}" for a in node.names}
    assert "matplotlib" not in imported
    assert not any(name.startswith("mxlpy.plot") for name in imported)
    assert "mxlpy.plot" not in imported


###############################################################################
# Review regressions
###############################################################################


def test_accepted_proposals_expire_with_their_result(tmp_path: Path) -> None:
    data = {"wt": _data(_decay(0.5), 1), "mut": _data(_decay(1.5), 2)}
    run = lab.FittingLab(_decay(), data, tmp_path / "run", **FAST)
    run._prepare("diagnose", "implicit")
    assert run.decision("fit") == run["fit"].proposal
    run.decide("parameters", parameters=["k2"])
    refit = run.step2_fit()
    # the implicit decision was made on the old result, the new one is open
    assert run.decision("fit") is None
    run.step4_identifiability()
    assert run.decision("fit") == refit.proposal
    current = run._state().current("identifiability")
    assert set(current.estimates) <= {"k2", "k2__mut"}
    assert run.decision(1) == {"parameters": ["k2"]}
    assert run[2] is run["step2_fit"]


def test_negative_offsets_and_user_local_and_terms(tmp_path: Path) -> None:
    model = _decay().add_parameter("kleak", 0.0)
    model.add_term(
        "leak",
        fns.mass_action_1s,
        args=["x", "kleak"],
        target="x",
        mechanism="additive",
    )
    base = _data(_decay(), 1)
    shifted = base.rename(columns={"y": "y_bg"})
    shifted["y_bg"] -= 0.5
    shifted["leak"] = 0.0
    data = {
        "a": fit.Condition(base),
        "b": fit.Condition(shifted, local={"k2": "k2_b"}),
    }
    run = lab.FittingLab(
        model,
        data,
        tmp_path / "run",
        parameters=["k1", "k2"],
        observables={"y_bg": lab.Observable("y", offset=True)},
        **FAST,
    )
    setup = run.step0_setup()
    assert "k2_b" in setup.summary["candidates"]
    run.decide("parameters", parameters=["k1", "k2", "k2_b", "offset_y_bg"])
    res = run.step2_fit()
    assert res.summary["estimates"]["offset_y_bg"] == pytest.approx(-0.5, abs=0.05)
    assert res.summary["estimates"]["k2_b"] == pytest.approx(2.0, rel=0.05)


def test_budget_counts_computing_time(tmp_path: Path) -> None:
    run = lab.FittingLab(
        _decay(), _data(_decay(), 7), tmp_path / "run", time_budget=3600, **FAST
    )
    run.step1_select_parameters()
    assert run["parameters"].summary["limits"]["time_budget"] >= 2
    assert run.active_time < 60


###############################################################################
# Gate options, pause, waiting runs, the run lock
###############################################################################


def _wait_for(condition, timeout: float = 60.0) -> None:  # noqa: ANN001
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            msg = "condition not reached"
            raise TimeoutError(msg)
        time.sleep(0.05)


def test_options_check_decisions(tmp_path: Path) -> None:
    run = lab.FittingLab(_decay(), _data(_decay(), 7), tmp_path / "run", **FAST)
    run.step2_fit()
    options = run["parameters"].options["parameters"]
    assert options.kind == "subset"
    assert set(options.choices) == {"k1", "k2"}
    with pytest.raises(ValueError, match="not in"):
        run.decide("parameters", parameters=["k1", "nope"])
    with pytest.raises(TypeError, match="list"):
        run.decide("parameters", parameters="k1")
    with pytest.raises(ValueError, match="one of"):
        run.decide("fit", next="nowhere")
    with pytest.raises(TypeError, match="mapping"):
        run.decide("fit", local=["k1"])
    run.decide("fit", next="diagnose")
    assert run.decision("fit")["next"] == "diagnose"  # type: ignore[index]
    assert run["fit"].to_dict()["options"]["next"]["kind"] == "choice"
    run.reopen(2)
    assert run.decision("fit") is None


def test_pause_stops_before_the_next_step(tmp_path: Path) -> None:
    # seed 7: the fit passes, so the diagnosis is skipped
    run = lab.FittingLab(_decay(), _data(_decay(), 7), tmp_path / "run", **FAST)
    run.pause()
    assert run.paused
    with pytest.warns(UserWarning, match="paused"):
        assert run.run(auto=True) is None
    assert run.results == {}
    run.unpause()
    run.step0_setup()
    run.pause()
    # the up-to-date setup is kept, the parameters step doesn't start
    with pytest.warns(UserWarning, match="paused"):
        last = run.run(auto=True)
    assert last is not None
    assert last.step == "setup"
    assert "parameters" not in run.results
    # a stop ends the run before its next step as well
    run.unpause()
    stop = threading.Event()
    stop.set()
    assert run.run(auto=True, stop=stop).step == "setup"  # type: ignore[union-attr]
    assert "parameters" not in run.results
    # the fit passes, so the diagnosis is skipped
    run.run(auto=True)
    kinds = [e["kind"] for e in run.store.read_events()[0]]
    assert {"paused", "unpaused", "step_skipped", "run_finished"} <= set(kinds)


def test_failed_steps_are_reported(tmp_path: Path) -> None:
    data = _data(_decay(), 4).rename(columns={"y": "unknown"})
    run = lab.FittingLab(_decay(), data, tmp_path / "run", **FAST)
    with pytest.raises(ValueError, match="no model output"):
        run.step1_select_parameters()
    events = run.store.read_events()[0]
    # the setup, run as a requirement of step 1, failed
    assert [(e["kind"], e["step"]) for e in events if e.get("source") == "lab"] == [
        ("step_started", "setup"),
        ("step_failed", "setup"),
    ]
    assert "no model output" in events[-1]["message"]


def test_waiting_run_goes_on_after_decisions(tmp_path: Path) -> None:
    run = lab.FittingLab(_decay(), _data(_decay(), 3), tmp_path / "run", **FAST)
    stop = threading.Event()
    thread = threading.Thread(target=lambda: run.run(wait=True, stop=stop))
    thread.start()
    try:

        def gates() -> list[str]:
            return [
                e["step"]
                for e in run.store.read_events()[0]
                if e["kind"] == "gate_open"
            ]

        _wait_for(lambda: gates() == ["setup"])
        # another process (or the web UI) decides through the run directory
        other = lab.FittingLab.resume(tmp_path / "run")
        with pytest.raises(RunLockedError):
            other.step1_select_parameters()
        other.decide("setup")
        _wait_for(lambda: gates() == ["setup", "parameters"])
        assert "parameters" in run.results
    finally:
        stop.set()
        thread.join(30)
    assert not thread.is_alive()
    # the lock is released once the run returns
    lab.FittingLab.resume(tmp_path / "run").step1_select_parameters()


@pytest.mark.timeout(
    180
)  # ~25 s locally, profile bands dominate; slow runners hit 60 s
def test_mcmc_samples_all_data_sets(tmp_path: Path) -> None:
    data = {
        "a": _data(_decay(), 11),
        "b": fit.Condition(_data(_decay(), 12, x0=3.0), y0={"x": 3.0}),
    }
    settings: dict[str, Any] = {**FAST, "mcmc": True, "mcmc_samples": 30}
    run = lab.FittingLab(_decay(), data, tmp_path / "run", **settings)
    res = run.step5_uncertainty()
    assert "Posterior sampled with MCMC" in res.messages
    assert set(res.artifacts["mcmc"].parameter_names) >= {"k1", "k2"}
    assert res.artifacts["mcmc"].data_set_names == ["a", "b"]
    assert res.artifacts["mcmc"].log_likelihood.shape[-1] == 2


###############################################################################
# Scenario conditions
###############################################################################


def _scenario_data() -> tuple[dict[str, fit.Condition], dict[str, Any]]:
    """Two data sets as scenarios: a time course, and a bolus continuing from it."""
    from mxlpy import analysis  # noqa: PLC0415
    from mxlpy.analysis import _conditions  # noqa: PLC0415
    from mxlpy.runners import default_runner  # noqa: PLC0415

    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "start": {
                            "initial": {"x": 2.0},
                            "simulate": {"kind": "timeCourse", "tEval": list(T)},
                        },
                        "bolus": {
                            "from": "start",
                            "initial": {
                                "x": {
                                    "type": "Add",
                                    "children": [
                                        {"type": "Name", "value": "init.x"},
                                        {"type": "Num", "value": 1.0},
                                    ],
                                }
                            },
                            "simulate": {"kind": "timeCourse", "tEval": list(T)},
                        },
                    },
                }
            ],
        }
    )
    sc = a.scenarios
    rng = np.random.default_rng(21)
    conditions = {}
    for name, times, local in [
        ("wt", T, None),
        ("bolus", T + T[-1], {"k1": "k1_mut"}),
    ]:
        m = _decay()
        sim = _conditions.simulate(
            m, sc[name if name != "wt" else "start"], times, default_runner(m)
        )
        d = sim.unwrap_or_err().get_variables().loc[times, ["x", "y"]]
        d = d + rng.normal(0, SIGMA, d.shape)
        conditions[name] = fit.Condition(
            d, scenario=sc[name if name != "wt" else "start"], local=local
        )
    return conditions, sc


@pytest.mark.timeout(300)
def test_lab_with_scenario_conditions(tmp_path: Path) -> None:
    """Setup, fit, identifiability (fixing a local name) and uncertainty in scenarios."""
    from mxlpy.analysis import _conditions  # noqa: PLC0415
    from mxlpy.runners import default_runner  # noqa: PLC0415

    conditions, sc = _scenario_data()
    run = lab.FittingLab(_decay(), conditions, tmp_path / "run", **FAST)
    setup = run.step0_setup()
    assert set(setup.summary["candidates"]) == {"k1", "k2", "k1_mut"}
    run.step1_select_parameters()
    run.decide("parameters", parameters=["k1", "k2", "k1_mut"])

    res = run.step2_fit()
    assert res.passed
    for k in ("k1", "k1_mut"):
        assert res.summary["estimates"][k] == pytest.approx(0.5, rel=0.05)
    assert res.summary["estimates"]["k2"] == pytest.approx(2.0, rel=0.05)
    ev = res.artifacts["evaluation"]
    # the scenario's run at exactly the data's (output) times
    for name, cond in conditions.items():
        assert list(ev.predictions[name].index) == list(cond.data.index)
        assert list(ev.residuals[name].index) == list(cond.data.index)
    m = _decay().update_parameters(
        {k: v for k, v in res.summary["estimates"].items() if k != "k1_mut"}
    )
    m.update_parameter("k1", res.summary["estimates"]["k1_mut"])
    times = np.asarray(conditions["bolus"].data.index)
    expected = _conditions.simulate(m, sc["bolus"], times, default_runner(m))
    expected = expected.unwrap_or_err().get_variables().loc[times, ["x", "y"]]
    rel = np.abs(ev.predictions["bolus"].to_numpy() - expected.to_numpy()).max()
    assert rel / np.abs(expected.to_numpy()).max() < 1e-4

    run.step4_identifiability()
    run.decide("identifiability", fix=["k1_mut"], refit=True)
    result = run.step5_uncertainty()
    current = run._state().current("uncertainty")
    bolus = current.conditions["bolus"]
    # the fixed local name became a parameter of the scenario condition
    assert bolus.scenario is sc["bolus"]
    assert not bolus.local
    assert set(bolus.parameters or {}) == {"k1"}
    assert "k1_mut" in current.fixed
    assert set(result.summary["bands"]) == {"wt/x", "wt/y", "bolus/x", "bolus/y"}
    band = result.artifacts["bands"]["bolus"]["x"]
    assert band.value.index.min() >= T[-1]
    assert (band.lower <= band.value).all()
    assert (band.value <= band.upper).all()
    # the band predicts the scenario, in the data set's condition
    m = _decay().update_parameters(dict(current.estimates))
    m.update_parameters(dict(bolus.parameters or {}))
    grid = np.asarray(band.value.index)
    expected = _conditions.simulate(m, sc["bolus"], grid, default_runner(m))
    expected_x = expected.unwrap_or_err().get_variables().loc[grid, "x"].to_numpy()
    assert np.abs(band.value.to_numpy() - expected_x).max() / expected_x.max() < 1e-4

    # the next experiment, also about the local name fixed in step 4; a
    # scenario sets its times and start amounts, so it is only repeated
    planned = run.step6_next_experiment()
    assert set(planned.summary["intervals"]) == {"k1", "k2", "k1_mut"}
    names = list(planned.summary["ranking"])
    assert [k for k in names if k.startswith("bolus")] == ["bolus: repeat"]
    after = planned.summary["after"]
    assert after["bolus: repeat"]["k1_mut"]["narrower"] > 0.2
    assert after["wt: repeat"]["k1_mut"]["narrower"] < 0.1

    resumed = lab.FittingLab.resume(tmp_path / "run")
    assert resumed.is_current("uncertainty")
    assert resumed.conditions["bolus"].scenario is not None


def test_diagnose_trains_hidden_states_with_scenarios(tmp_path: Path) -> None:
    conditions, sc = _scenario_data()
    data = {
        "wt": conditions["wt"],
        "bolus": fit.Condition(conditions["bolus"].data, scenario=sc["bolus"]),
    }
    run = lab.FittingLab(_decay(), data, tmp_path / "run", **FAST)
    res = run.step3_diagnose()
    assert not any("skipped" in m for m in res.messages)
    assert res.summary["hidden"]
    assert all(math.isfinite(v["loss"]) for v in res.summary["hidden"].values())
    # the bolus is predicted at its (output) times, after the `start` prefix
    aug = res.artifacts["augmented"][res.summary["chosen_hidden"]]
    assert list(aug.predictions["bolus"].index) == list(data["bolus"].data.index)


def test_structural_variants_use_the_scenario_clock() -> None:
    """Spline knots span the data on the run's own clock, not the output clock."""
    from types import SimpleNamespace  # noqa: PLC0415

    from mxlpy.lab.steps.diagnose import _time_span  # noqa: PLC0415

    conditions, _ = _scenario_data()
    bolus = conditions["bolus"]
    # its output starts after the `start` prefix
    assert float(bolus.data.index.min()) > T[-1] - 1e-12
    span = _time_span(SimpleNamespace(conditions={"bolus": bolus}))  # type: ignore[arg-type]
    assert span == pytest.approx((float(T.min()), float(T.max())))


def test_names_a_scenario_sets_are_no_candidates(tmp_path: Path) -> None:
    from dataclasses import replace  # noqa: PLC0415

    conditions, sc = _scenario_data()
    sets_k2 = replace(sc["start"], parameters={"k2": 2.0})
    data = {"wt": fit.Condition(conditions["wt"].data, scenario=sets_k2)}
    run = lab.FittingLab(_decay(), data, tmp_path / "run", **FAST)
    assert run.step0_setup().summary["candidates"] == ["k1"]


def _param(name: str, factor: float) -> dict[str, Any]:
    """`factor * param.<name>` as a scenario value."""
    return {
        "type": "Mul",
        "children": [
            {"type": "Num", "value": factor},
            {"type": "Name", "value": f"param.{name}"},
        ],
    }


@pytest.mark.parametrize(
    ("sets", "expected"),
    [
        # A scaling still reads the estimate
        ({"k2": _param("k2", 2.0)}, ["k1", "k2"]),
        # k1 is read by the value that replaces k2
        ({"k2": _param("k1", 4.0)}, ["k1"]),
        ({"k1": 0.5, "k2": _param("k1", 4.0)}, []),
    ],
)
def test_candidates_with_values_computed_by_a_scenario(
    tmp_path: Path, sets: dict[str, Any], expected: list[str]
) -> None:
    from dataclasses import replace  # noqa: PLC0415

    conditions, sc = _scenario_data()
    scenario = replace(sc["start"], parameters=sets)
    data = {"wt": fit.Condition(conditions["wt"].data, scenario=scenario)}
    run = lab.FittingLab(_decay(), data, tmp_path / "run", **FAST)
    assert run.step0_setup().summary["candidates"] == expected


def test_estimates_replaced_in_one_data_set_have_to_be_asked_for(
    tmp_path: Path,
) -> None:
    """k2 is read by two data sets, and replaced by 4 k1 in the third."""
    from dataclasses import replace  # noqa: PLC0415

    from mxlpy.lab.steps.fit import _candidates  # noqa: PLC0415

    conditions, sc = _scenario_data()
    wt = conditions["wt"]
    computed = replace(sc["start"], parameters={"k2": _param("k1", 4.0)})
    scaled = replace(sc["start"], parameters={"k1": _param("k1", 1.0)})
    data = {
        "wt": wt,
        "computed": fit.Condition(wt.data, scenario=computed),
        "scaled": fit.Condition(wt.data, scenario=scaled),
    }
    run = lab.FittingLab(_decay(), data, tmp_path / "default", **FAST)
    assert run.step0_setup().summary["candidates"] == ["k1"]

    both = ["k1", "k2"]
    run = lab.FittingLab(_decay(), data, tmp_path / "both", parameters=both, **FAST)
    assert run.step0_setup().summary["candidates"] == both
    # Only k1 can differ between all data sets
    run.step1_select_parameters()
    run.decide("parameters", parameters=both)
    current = run._state().current("fit")
    assert _candidates(current, current.estimates) == ["k1"]
    # The fit's own check accepts them
    assert run.step2_fit().passed


###############################################################################
# Views of posteriors and 2D profiles
###############################################################################


def _posterior(n_parameters: int, n_draws: int = 1200) -> fit.McmcResult:
    rng = np.random.default_rng(0)
    chains = np.exp(rng.normal(0, 0.3, (4, n_draws, n_parameters)))
    # one chain stuck elsewhere: R-hat of p0 flagged
    chains[0, :, 0] += 5
    return fit.McmcResult(
        parameter_names=[f"p{i}" for i in range(n_parameters)],
        chains=chains,
        log_posterior=np.zeros((4, n_draws)),
        acceptance_rates=np.array([0.3, 0.25, 0.4, 0.2]),
        log_likelihood=np.zeros((4, n_draws, 1)),
        data_set_names=["data"],
    )


@pytest.mark.timeout(60)
def test_mcmc_view_schema_and_caps() -> None:
    res = _posterior(8)
    result = StepResult("uncertainty", artifacts={"mcmc": res})
    charts, tables = views.mcmc(result)
    by_id = {c["id"]: c for c in charts}
    for name in res.parameter_names:
        trace = by_id[f"mcmc/trace/{name}"]
        assert len(trace["series"]) == 4  # every chain
        assert all(len(s["x"]) <= 500 for s in trace["series"])
        assert trace["series"][0]["x"][-1] == 1199  # the last draw is kept
        hist = by_id[f"mcmc/marginal/{name}"]["series"][0]
        assert hist["type"] == "hist"
        assert len(hist["x"]) == len(hist["y"]) + 1
    corner = by_id["mcmc/corner"]
    assert corner["kind"] == "grid"
    assert corner["note"] == "showing 6 of 8 parameters"
    cells = corner["cells"]
    assert len(cells) == 6
    assert all(len(row) == 6 for row in cells)
    assert cells[0][1] is None  # upper triangle empty
    assert cells[2][2]["series"][0]["type"] == "hist"
    scatter = cells[3][1]["series"][0]
    assert scatter["type"] == "points"
    assert len(scatter["x"]) <= 1000
    assert cells[3][1]["x"]["label"] == "p1"
    assert cells[3][1]["y"]["label"] == "p3"
    diagnostics_table, acceptance = tables
    assert diagnostics_table["columns"] == ["parameter", "R-hat", "bulk ESS"]
    assert [0, 1] in diagnostics_table["flagged"]
    assert not any(cell == [1, 1] for cell in diagnostics_table["flagged"])
    assert [row[1] for row in acceptance["rows"]] == [0.3, 0.25, 0.4, 0.2]
    # no raw chain: at most the thinned draws
    n_values = sum(len(s["y"]) for c in charts for s in c["series"])
    n_values += sum(
        len(s["y"])
        for row in cells
        for cell in row
        if cell is not None
        for s in cell["series"]
    )
    assert n_values < res.chains.size
    json.dumps(to_json(charts), allow_nan=False)

    # chosen parameters, in order, without a note; unknown names are ignored
    charts, _ = views.mcmc(result, parameters=["p7", "p2", "nope"])
    corner = next(c for c in charts if c["id"] == "mcmc/corner")
    assert "note" not in corner
    assert [row[i]["title"] for i, row in enumerate(corner["cells"])] == ["p7", "p2"]


def _profile_2d(
    statuses: list[tuple[str, str]],
    x_status: tuple[str, str] | None = ("threshold", "threshold"),
) -> ProfileLikelihood2D:
    """Profile of delta = (a - 1)² + b² on slices at a = 0, 0.5, ..., 2."""
    xs = np.linspace(0, 2, len(statuses))
    rows, slices = [], []
    for i, (x, (lower, upper)) in enumerate(zip(xs, statuses, strict=True)):
        rows.extend(
            {"x": x, "y": y, "delta": (x - 1) ** 2 + y**2, "slice": i}
            for y in np.linspace(-2.5, 2.5, 11)
        )
        slices.append(
            {
                "x": x,
                "delta": (x - 1) ** 2,
                "lower_status": lower,
                "upper_status": upper,
            }
        )
    points = pd.DataFrame(rows)
    return ProfileLikelihood2D(
        x="a",
        y="b",
        method="slices",
        optimum={"a": 1.0, "b": 0.0},
        objective=0.0,
        threshold=3.0,
        alpha=0.95,
        log_x=False,
        log_y=False,
        points=points,
        parameters=pd.DataFrame(index=points.index),
        slices=pd.DataFrame(slices),
        n_repaired=0,
        x_status=x_status,
    )


def test_profile_2d_view_closed_region_has_an_outline() -> None:
    chart = views.profile_likelihood_2d(
        _profile_2d([("threshold", "threshold")] * 5), x_bounds=(-1.0, None)
    )
    by_label: dict[str, list[dict[str, Any]]] = {}
    for s in chart["series"]:
        by_label.setdefault(s["label"], []).append(s)
    assert by_label["Δ objective"][0]["type"] == "scatter"
    assert len(by_label["Δ objective"][0]["value"]) == 55
    assert len(by_label["slices"]) == 5
    assert len(by_label["boundary"][0]["x"]) == 10
    assert "boundary (open)" not in by_label
    (outline,) = by_label["region"]
    assert outline["type"] == "path"
    assert (outline["x"][0], outline["y"][0]) == (outline["x"][-1], outline["y"][-1])
    assert len(outline["x"]) == 11
    assert by_label["optimum"][0]["x"] == [1.0]
    assert "note" not in chart


def test_profile_2d_view_region_on_a_bound_is_open() -> None:
    # b stopped at its bound above every slice
    chart = views.profile_likelihood_2d(
        _profile_2d([("threshold", "bound")] * 5), x_bounds=(None, None)
    )
    labels = [s["label"] for s in chart["series"]]
    assert "region" not in labels
    (open_points,) = [s for s in chart["series"] if s["label"] == "boundary (open)"]
    assert open_points["hollow"] is True
    assert open_points["y"] == [2.5] * 5  # the last point of each slice
    assert "not closed" in chart["note"]
    # the outermost slice on the bound of a: open as well
    chart = views.profile_likelihood_2d(
        _profile_2d([("threshold", "threshold")] * 5), x_bounds=(0.0, None)
    )
    labels = [s["label"] for s in chart["series"]]
    assert "region" not in labels
    (open_points,) = [s for s in chart["series"] if s["label"] == "boundary (open)"]
    assert open_points["x"] == [0.0, 0.0]


def test_profile_2d_view_region_open_in_x_has_no_outline() -> None:
    # the profile of a stopped before the threshold above the last slice
    chart = views.profile_likelihood_2d(
        _profile_2d([("threshold", "threshold")] * 5, ("threshold", "max_steps"))
    )
    labels = [s["label"] for s in chart["series"]]
    assert "region" not in labels
    (open_points,) = [s for s in chart["series"] if s["label"] == "boundary (open)"]
    assert open_points["x"] == [2.0, 2.0]
    assert "not closed" in chart["note"]
    # unknown x statuses (older profiles) aren't verifiably closed either
    chart = views.profile_likelihood_2d(
        _profile_2d([("threshold", "threshold")] * 5, None)
    )
    assert "region" not in [s["label"] for s in chart["series"]]


@pytest.mark.timeout(300)
def test_uncertainty_samples_posterior_predictive(tmp_path: Path) -> None:
    run = lab.FittingLab(
        _decay(),
        _data(_decay(), 6),
        tmp_path / "run",
        **{**FAST, "mcmc": True, "mcmc_samples": 60},
    )
    result = run.step5_uncertainty()
    s = result.summary["mcmc"]
    assert (
        set(s["r_hat"])
        == set(s["ess_bulk"])
        == set(result.artifacts["mcmc"].parameter_names)
    )
    assert len(s["acceptance"]) == s["n_chains"]
    assert s["predictive"]
    for band in s["predictive"].values():
        assert band["n_draws"] <= 100
        assert len(band["time"]) == FAST["prediction_times"]
        assert np.all(band["lower"] <= band["median"] + 1e-12)
        assert np.all(band["median"] <= band["upper"] + 1e-12)
    assert result.proposal["corner"] == []
    view = views.step_view(run, "uncertainty")
    ids = {c["id"] for c in view["charts"]}
    assert {"mcmc/corner", "mcmc/trace/k1"} <= ids
    assert any(i.startswith("mcmc/predictive/") for i in ids)
    assert "mcmc/diagnostics" in {t["id"] for t in view["tables"]}

    # without time left no draw is simulated
    again = lab.FittingLab.resume(tmp_path / "run")
    again.config.timeout = 0.0
    current = again._state().current("uncertainty")
    times = next(iter(s["predictive"].values()))["time"]
    out, n, planned = _predictive(
        current, result.artifacts["mcmc"], {"data": np.asarray(times)}, again.config
    )
    assert (n, planned, out) == (0, 100, {})


@pytest.mark.timeout(300)
def test_profiles_2d_on_request(tmp_path: Path) -> None:
    run = lab.FittingLab(_decay(), _data(_decay(), 6), tmp_path / "run", **FAST)
    ident = run.step4_identifiability()
    assert ident.proposal["profiles_2d"] == []
    assert ident.options["profiles_2d"].choices == ("k1 vs k2",)
    assert "profiles_2d" not in ident.artifacts
    run.step5_uncertainty()
    duration = run["identifiability"].duration
    run.decide("identifiability", profiles_2d=["k1 vs k2"])
    # computed as part of step 4: step 5 stays current
    assert run.is_current("uncertainty")
    run.step5_uncertainty()
    ident = run["identifiability"]
    assert ident.duration > duration
    entry = ident.artifacts["profiles_2d"]["k1 vs k2"]
    assert entry["profile"].method == "slices"
    assert entry["profile"].x_status is not None
    assert "k1 vs k2" in ident.summary["profiles_2d"]
    # saved with the result: a resumed run has it without recomputing
    resumed = lab.FittingLab.resume(tmp_path / "run")
    assert "k1 vs k2" in resumed["identifiability"].artifacts["profiles_2d"]
    view = views.step_view(resumed, "identifiability")
    (chart,) = [c for c in view["charts"] if c["id"] == "profile_2d/k1 vs k2"]
    assert {s["label"] for s in chart["series"]} >= {"Δ objective", "optimum"}


def test_profiles_2d_stopped_at_the_time_limit_retry_with_another() -> None:
    result = StepResult(
        "identifiability",
        artifacts={
            "profiles_2d": {
                "a vs b": {"profile": None, "timeout": 5.0},
                "a vs c": None,
            }
        },
    )
    decision = {"profiles_2d": ["a vs b", "a vs c", "b vs c"]}
    config = lab.LabConfig(timeout=5.0)
    assert identifiability.pending(result, decision, config) == ["b vs c"]
    config.timeout = 60.0
    assert identifiability.pending(result, decision, config) == ["a vs b", "b vs c"]


###############################################################################
# Step 6: next experiment
###############################################################################


def _hidden_product() -> tuple[KineticModelBuilder, pd.DataFrame]:
    """A model whose data (x) determine only k1 * k3; z would determine k3."""
    model = (
        KineticModelBuilder()
        .add_parameters({"k1": 0.5, "k3": 2.0})
        .add_variables({"x": 2.0, "z": 1.0})
        .add_reaction(
            "v", fns.mass_action_2s, args=["x", "k1", "k3"], stoichiometry={"x": -1}
        )
        .add_reaction(
            "w", fns.mass_action_1s, args=["z", "k3"], stoichiometry={"z": -1}
        )
    )
    res = Simulator(model).simulate_time_course(T).get_result().unwrap_or_err()
    noise = np.random.default_rng(5).normal(0, SIGMA, (len(T), 1))
    return model, res.variables.loc[T, ["x"]] + noise


def test_next_experiment_of_variations(tmp_path: Path) -> None:
    run = lab.FittingLab(_decay(), _data(_decay(), 1), tmp_path / "run", **FAST)
    result = run.step6_next_experiment()
    ranking = result.summary["ranking"]
    assert set(ranking) == {
        "data: repeat",
        "data: twice as long",
        "data: half as long",
        "data: twice the x at the start",
        "data: half the x at the start",
    }
    # twice the data: intervals narrower by 1 - 1/sqrt(2), for every parameter
    assert ranking["data: repeat"]["narrower"] == pytest.approx(1 - 2**-0.5, rel=1e-3)
    for ci in result.summary["after"]["data: repeat"].values():
        assert ci["narrower"] == pytest.approx(1 - 2**-0.5, rel=1e-3)
    assert all(r["cost"] == 2 for r in ranking.values())
    # the first is proposed, the ranking is in order of the gain
    best = next(iter(ranking))
    assert result.proposal == {"experiments": [best], "simulate": []}
    gains = [r["gain"] for r in ranking.values()]
    assert gains == sorted(gains, reverse=True)
    assert result.summary["undetermined"] == []
    text = "\n".join(result.messages)
    assert f"Do next: {best!r}" in text
    assert "narrower on average" in text
    assert run["step6_next_experiment"] is run["experiment"]
    assert run[6] is run["experiment"]

    view = views.step_view(run, "experiment")
    json.dumps(view, allow_nan=False)
    assert [c["id"] for c in view["charts"]] == [
        "ranking",
        f"intervals/{best}",
        f"outcome/{best}",
    ]
    assert [t["id"] for t in view["tables"]] == ["ranking", f"intervals/{best}"]
    # the decision picks what is shown, without running the step again
    run.decide("experiment", experiments=["data: repeat", "data: twice as long"])
    assert run.is_current("experiment")
    view = views.step_view(run, "experiment")
    assert len(view["charts"]) == 5
    assert view["charts"][0]["series"][0]["x"] == [
        k for k in ranking if k in ("data: repeat", "data: twice as long")
    ]
    assert lab.FittingLab.resume(tmp_path / "run").is_current("experiment")


def test_next_experiment_counts_replicates(tmp_path: Path) -> None:
    data = pd.concat([_data(_decay(), seed) for seed in (1, 2, 3)]).sort_index()
    run = lab.FittingLab(_decay(), data, tmp_path / "run", **FAST)
    ranking = run.step6_next_experiment().summary["ranking"]
    assert ranking["data: repeat"]["narrower"] == pytest.approx(1 - 2**-0.5, rel=1e-3)


def test_next_experiment_of_columns_in_separate_rows(tmp_path: Path) -> None:
    # Two rows per time, but one measurement of each quantity
    data = _data(_decay(), 1)
    split = pd.concat([data[["x"]], data[["y"]]]).sort_index()
    assert experiment._replicates(split) == {"x": 1, "y": 1}
    run = lab.FittingLab(
        _decay(), split, tmp_path / "run", noise={"data": 0.01}, **FAST
    )
    result = run.step6_next_experiment()
    repeat = result.summary["ranking"]["data: repeat"]
    assert repeat["narrower"] == pytest.approx(1 - 2**-0.5, rel=1e-3)
    assert any("gaps" in m for m in result.messages)


def test_halves_of_a_data_set_keep_their_noise() -> None:
    data = pd.concat([_data(_decay(), seed) for seed in (1, 2)]).sort_index()
    sigma = pd.DataFrame(
        np.arange(1.0, data.size + 1).reshape(data.shape),
        index=data.index,
        columns=data.columns,
    )
    whole = fit.Condition(data, y0={"x": 2.0}, noise=fit.Noise(absolute=sigma))
    halves = experiment._several({"a": whole})
    assert len(halves) == 2
    loss = 0.0
    for c in halves.values():
        loss += c.loss(None)(c.data * 1.01, c.data)
    assert loss == pytest.approx(whole.loss(None)(data * 1.01, data))


def test_next_experiment_determines_what_the_data_do_not(tmp_path: Path) -> None:
    model, data = _hidden_product()
    # in its setting: a single data set with settings can be simulated too
    run = lab.FittingLab(
        model,
        fit.Condition(data, y0={"x": 2.0}),
        tmp_path / "run",
        experiment_draws=1,
        **FAST,
    )
    run.step1_select_parameters()
    run.decide("parameters", parameters=["k1", "k3"])
    result = run.step6_next_experiment()
    # step 4 fixed one of them, step 6 still asks how to determine it
    assert len(run["identifiability"].proposal["fix"]) == 1
    assert result.summary["undetermined"] == ["k1", "k3"]
    assert result.proposal["experiments"] == ["data: also measure z"]
    best = result.summary["ranking"]["data: also measure z"]
    assert best["determines"] == ["k1", "k3"]
    assert best["narrower"] is None
    assert result.summary["ranking"]["data: repeat"]["determines"] == []
    text = "\n".join(result.messages)
    assert "Your data don't determine k1, k3 yet" in text
    assert "as noisy" in text
    view = views.step_view(run, "experiment")
    # no interval to compare with
    assert [c["id"] for c in view["charts"]] == ["outcome/data: also measure z"]
    rows = view["tables"][1]["rows"]
    assert [r[2] for r in rows] == ["not determined", "not determined"]

    halves = experiment._several(run._state().current("identifiability").conditions)
    assert len(halves) == 2
    assert sum(len(c.data) for c in halves.values()) == len(data)


@pytest.mark.timeout(180)
def test_simulated_experiments_on_request(tmp_path: Path) -> None:
    run = lab.FittingLab(
        _decay(),
        _data(_decay(), 1),
        tmp_path / "run",
        timeout=0.0,
        experiment_draws=2,
        **FAST,
    )
    before = run.step6_next_experiment()
    with pytest.raises(ValueError, match="not in"):
        run.decide("experiment", simulate=["nope"])
    run.decide("experiment", simulate=["data: repeat"])
    stopped = run.step6_next_experiment()
    assert stopped.input_hash == before.input_hash
    assert stopped.summary["simulated"]["data: repeat"]["status"] == "stopped"
    assert "time limit" in stopped.messages[-1]
    # stopped ones are computed again only with another time limit
    decision = run.decision("experiment")
    assert decision is not None
    assert not experiment.pending(stopped, decision, run.config)
    run.config.timeout = None
    done = run.step6_next_experiment()
    entry = done.summary["simulated"]["data: repeat"]
    assert entry["status"] == "done"
    # a linear problem in good approximation: as the Fisher information says
    local = done.summary["ranking"]["data: repeat"]["narrower"]
    assert entry["narrower"] == pytest.approx(local, abs=0.05)
    assert not experiment.pending(done, decision, run.config)
    assert before.summary["simulated"] == {}
    table = views.step_view(run, "experiment")["tables"][0]
    assert table["columns"][-1] == "simulated / %"


def test_next_experiment_of_given_candidates(tmp_path: Path) -> None:
    data = _data(_decay(), 1)
    early = design.Candidate(
        name="early", observables=["y"], times=[0.1, 0.2, 0.4], setup_cost=1.0
    )
    dear = design.Candidate(
        name="dear",
        observables=["x", "y"],
        times=T,
        y0={"x": 20.0},
        setup_cost=5000.0,
    )
    run_dir = tmp_path / "run"
    run = lab.FittingLab(_decay(), data, run_dir, candidates=[early, dear], **FAST)
    result = run.step6_next_experiment()
    assert set(result.summary["ranking"]) == {"early", "dear"}
    assert result.summary["ranking"]["dear"]["cost"] == 5000
    assert "x = 20 at the start" in result.summary["ranking"]["dear"]["what"]
    # the better per cost
    assert result.proposal["experiments"] == ["early"]
    assert lab.FittingLab.resume(run_dir).is_current("experiment")

    # other candidates only outdate this step
    other = lab.FittingLab(_decay(), data, run_dir, candidates=[dear], **FAST)
    assert other.is_current("uncertainty")
    assert not other.is_current("experiment")
    # within a budget the ranking is by gain, as the choice
    within = lab.FittingLab(
        _decay(),
        data,
        run_dir,
        candidates=[early, dear],
        experiment_budget=6000,
        **FAST,
    )
    assert list(within.step6_next_experiment().summary["ranking"]) == ["dear", "early"]
    # a condition-specific name that isn't estimated costs only its candidate
    mutant = design.Candidate(
        name="mutant", observables=["x"], times=T, local={"k1": "k1_new"}
    )
    left = lab.FittingLab(_decay(), data, run_dir, candidates=[dear, mutant], **FAST)
    result = left.step6_next_experiment()
    assert list(result.summary["ranking"]) == ["dear"]
    assert any("Left out" in m and "mutant" in m for m in result.messages)
    # a budget nothing fits into is a finding, not an error
    cheap = lab.FittingLab(
        _decay(), data, run_dir, candidates=[dear], experiment_budget=10.0, **FAST
    )
    none = cheap.step6_next_experiment()
    assert none.proposal == {}
    assert "No experiment to propose" in none.messages[0]
    assert views.step_view(cheap, "experiment")["charts"] == []


def test_candidates_are_checked_at_the_start(tmp_path: Path) -> None:
    data = _data(_decay(), 1)[["x"]]
    y = design.Candidate(name="y", observables=["y"], times=T)
    for bad, match in (
        ([], "empty"),
        ([design.Candidate(name="a", observables=["zz"], noise=1.0)], "zz"),
        ([design.Candidate(name="a", observables=["x"], y0={"q": 1.0})], "'q'"),
        ([design.Candidate(name="a", observables=["x"], parameters={"I": 1})], "'I'"),
        ([y], "give it a noise"),
        ([design.Candidate(name="x", observables=["x"], times=T)] * 2, "named"),
        (
            [
                design.Candidate(
                    name="x", observables=["x"], times=design.Free([1.0], (0, 8))
                )
            ],
            "Free",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            lab.FittingLab(_decay(), data, tmp_path / "run", candidates=bad, **FAST)


def test_corner_parameters_keep_the_next_experiment(tmp_path: Path) -> None:
    run = lab.FittingLab(_decay(), _data(_decay(), 1), tmp_path / "run", **FAST)
    run.step6_next_experiment()
    # only drawn: no later step depends on it
    run.store.write_decision(
        "uncertainty", {"values": {"corner": ["k1"]}, "source": "user", "basis": None}
    )
    assert run.is_current("experiment")


def test_noise_per_column_of_planned_experiments() -> None:
    index = [0.0, 1.0]
    noise = fit.Noise(
        absolute=pd.DataFrame({"x": [3.0, 4.0], "y": [1.0, np.nan]}, index=index),
        relative={"x": 0.1},
        lower_limit={"y": 0.5},
    )
    out = experiment._per_column(noise, ["x", "y"])
    assert out.absolute.to_dict() == pytest.approx({"x": 12.5**0.5, "y": 1.0})  # type: ignore[union-attr]
    assert out.relative.to_dict() == {"x": 0.1, "y": 0.0}  # type: ignore[union-attr]
    assert out.lower_limit.to_dict() == {"x": -math.inf, "y": 0.5}  # type: ignore[union-attr]
    assert out.upper_limit is None
