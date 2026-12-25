"""Deployment-aware ML evaluation and reliability."""

from .api import (
    evaluate,
    EvaluationReport,
    EvaluationAPIError,
)

__all__ = [
    "evaluate",
    "EvaluationReport",
    "EvaluationAPIError",
]
