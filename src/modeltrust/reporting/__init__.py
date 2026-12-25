"""Evaluation report generation."""

from .schema import (
    ReportDocument,
    ReportError,
    build_report,
)

from .json_report import (
    render_json,
    write_json_report,
)

from .html_report import (
    render_html,
    write_html_report,
)

__all__ = [
    "ReportDocument",
    "ReportError",
    "build_report",
    "render_json",
    "write_json_report",
    "render_html",
    "write_html_report",
]
