# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Self-contained HTML and JSON report of a lab run.

`report.html` is the lab's read-only report bundle (built from `web/lab`,
`static/report`) with the run's views (`mxlpy.lab.views`) inlined as JSON:
the same charts and tables as the web UI, in one file that opens offline.
A `<noscript>` section repeats the findings and tables as plain HTML.
"""

from __future__ import annotations

import html as html_lib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mxlpy.lab._core import STEPS, TITLES, step_status
from mxlpy.lab.store import to_json
from mxlpy.lab.views import overview, step_view

if TYPE_CHECKING:
    from mxlpy.lab._lab import FittingLab

__all__ = ["render_report", "report_views", "write_report"]

_LOGGER = logging.getLogger(__name__)

BUNDLE = Path(__file__).parent / "static" / "report"


def report_views(lab: FittingLab) -> dict[str, Any]:
    """Overview and view of every step: what the report draws."""
    steps = []
    for step in STEPS:
        try:
            steps.append(step_view(lab, step))
        except Exception as e:  # noqa: BLE001
            _LOGGER.warning("Views of %s failed: %s", step, e)
            result = lab.results.get(step)
            steps.append(
                to_json(
                    {
                        "step": step,
                        "number": STEPS.index(step),
                        "title": TITLES[step],
                        "status": step_status(result),
                        "current": result is not None and lab.is_current(step),
                        "result": None if result is None else result.to_dict(),
                        "decision": lab.decisions().get(step),
                        "charts": [],
                        "tables": [],
                    }
                )
            )
    return to_json(
        {"run_dir": str(lab.store.root), "overview": overview(lab), "steps": steps}
    )


def _script_json(data: Any) -> str:
    """JSON for a `<script type="application/json">`: no `</script>` or `<!--`.

    Non-finite numbers are `null`; every `<` is escaped as the JSON escape of
    U+003C, which JSON.parse reads back unchanged.
    """
    text = json.dumps(to_json(data), allow_nan=False, separators=(",", ":"))
    return text.replace("<", "\\u003c")


def _script(code: str) -> str:
    """Script source safe inside `<script>`: an escaped `/` reads the same in JS."""
    return code.replace("</script", "<\\/script").replace("<!--", "<\\!--")


def _cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if value is None:
        return ""
    if isinstance(value, dict | list):
        return html_lib.escape(json.dumps(value))
    return html_lib.escape(str(value))


def _noscript(data: dict[str, Any]) -> str:
    """Findings and tables of every step as plain HTML."""
    parts = [f"<h1>Fitting lab</h1><p>{html_lib.escape(data['run_dir'])}</p>"]
    for view in data["steps"]:
        title = html_lib.escape(f"{view['number']} · {view['title']}")
        parts.append(f"<h2>{title}</h2><p>{html_lib.escape(view['status'])}</p>")
        result = view.get("result")
        if result is None or result.get("skipped"):
            continue
        parts.append(
            "<ul>"
            + "".join(f"<li>{html_lib.escape(m)}</li>" for m in result["messages"])
            + "</ul>"
        )
        for table in view["tables"]:
            head = "".join(f"<th>{html_lib.escape(c)}</th>" for c in table["columns"])
            rows = "".join(
                "<tr>" + "".join(f"<td>{_cell(v)}</td>" for v in row) + "</tr>"
                for row in table["rows"]
            )
            parts.append(
                f"<table><caption>{html_lib.escape(table['title'])}</caption>"
                f"<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"
            )
    return "".join(parts)


def render_report(data: dict[str, Any]) -> str:
    """The HTML report of `report_views` data: bundle, data and fallback inlined.

    Raises
    ------
    FileNotFoundError
        If the report bundle isn't built (`npm run build` in `web/lab`)

    """
    js, css = BUNDLE / "report.js", BUNDLE / "report.css"
    if not js.exists() or not css.exists():
        msg = f"The report bundle isn't built: run `npm ci && npm run build` in web/lab ({BUNDLE})"
        raise FileNotFoundError(msg)
    style = css.read_text(encoding="utf-8").replace("</style", "<\\/style")
    return (
        "<!doctype html>\n"
        '<html lang="en" style="color-scheme: light">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light">\n'
        "<title>Fitting lab report</title>\n"
        f"<style>{style}</style>\n</head>\n<body>\n"
        '<div id="report"></div>\n'
        f"<noscript>{_noscript(data)}</noscript>\n"
        '<script type="application/json" id="report-data">'
        f"{_script_json(data)}</script>\n"
        f"<script>{_script(js.read_text(encoding='utf-8'))}</script>\n"
        "</body>\n</html>\n"
    )


def write_report(lab: FittingLab, *, html: bool = True) -> Path:
    """Write `report.json` and (with `html`) `report.html` into the run directory.

    `report.json` holds the config, decisions, step results, runtime model
    and the views (`views`: what the report draws). Returns the path of
    `report.html`, written or not.
    """
    store = lab.store
    data = report_views(lab)
    store.write_json(
        store.root / "report.json",
        {
            "config": lab.config.to_dict(),
            "decisions": lab.decisions(),
            "steps": {k: v.to_dict() for k, v in dict(lab.results).items()},
            "runtime": lab.runtime.to_dict(),
            "active_time": lab.active_time,
            "views": data,
        },
    )
    path = store.root / "report.html"
    if html:
        path.write_text(render_report(data), encoding="utf-8")
    return path
