"""OE3 y OE4: protocolo de evaluacion, metricas y comparacion estadistica."""

from massfeat.evaluation.statistics import (
    ComparisonResult,
    compare_all,
    compare_pair,
    holm_bonferroni,
    to_markdown,
)

__all__ = [
    "ComparisonResult",
    "compare_all",
    "compare_pair",
    "holm_bonferroni",
    "to_markdown",
]
