"""Comparacion estadistica entre familias de extraccion.

La pregunta del objetivo especifico 3 no es cual familia dio el numero mas alto,
sino si la diferencia observada se sostiene. Con cuatro familias hay seis
comparaciones por pares, y a ese ritmo un p-valor por debajo de 0,05 aparece por
azar con facilidad, asi que aqui se corrige siempre por comparaciones multiples.

La eleccion de prueba sigue la del grupo de investigacion, que usa Wilcoxon para
comparar esquemas de clasificacion (Perez et al., FedCSIS 2014):

*   **Wilcoxon de rangos con signo** cuando las mediciones estan pareadas, que es
    el caso normal aqui: todas las familias se evaluan sobre los mismos pliegues
    y las mismas lesiones. Es la prueba que hay que usar por defecto.
*   **Mann-Whitney U** cuando las muestras son independientes.

Ambas son no parametricas a proposito: con cinco o diez pliegues no hay forma de
sostener que los AUC se distribuyen normalmente.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal, Mapping, Sequence

import numpy as np

Alternative = Literal["two-sided", "less", "greater"]


@dataclass
class ComparisonResult:
    """El resultado de comparar dos familias sobre la misma metrica."""

    a: str
    b: str
    test: str
    statistic: float
    p_value: float
    p_adjusted: float
    n: int
    median_a: float
    median_b: float
    effect_size: float
    significant: bool

    @property
    def winner(self) -> str | None:
        if not self.significant:
            return None
        return self.a if self.median_a > self.median_b else self.b

    def to_dict(self) -> dict:
        return {
            "a": self.a,
            "b": self.b,
            "test": self.test,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "p_adjusted": self.p_adjusted,
            "n": self.n,
            "median_a": self.median_a,
            "median_b": self.median_b,
            "effect_size": self.effect_size,
            "significant": self.significant,
            "winner": self.winner,
        }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Correccion de Holm-Bonferroni.

    Se prefiere a Bonferroni simple porque es uniformemente mas potente
    conservando el mismo control del error de tipo I por familia de pruebas.
    """
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = (m - rank) * p_values[idx]
        running = max(running, value)  # monotonia
        adjusted[idx] = min(running, 1.0)
    return adjusted.tolist()


def _rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """Tamano del efecto para datos pareados, en [-1, 1].

    Es la proporcion de pares en que x supera a y menos la inversa. Un p-valor
    dice si la diferencia es detectable; esto dice si es grande.
    """
    diff = x - y
    nonzero = diff[diff != 0]
    if nonzero.size == 0:
        return 0.0
    return float((nonzero > 0).mean() - (nonzero < 0).mean())


def compare_pair(
    name_a: str,
    values_a: Sequence[float],
    name_b: str,
    values_b: Sequence[float],
    *,
    paired: bool = True,
    alternative: Alternative = "two-sided",
) -> tuple[str, float, float, float]:
    """Compara dos muestras. Devuelve (prueba, estadistico, p, tamano del efecto)."""
    from scipy import stats

    x = np.asarray(values_a, dtype=float)
    y = np.asarray(values_b, dtype=float)

    if paired:
        if x.size != y.size:
            raise ValueError(
                f"Comparacion pareada entre {name_a} y {name_b} con {x.size} y {y.size} "
                f"mediciones. Si las familias no se evaluaron sobre los mismos pliegues, "
                f"pasa paired=False y justifica por que."
            )
        if np.allclose(x, y):
            return "wilcoxon", 0.0, 1.0, 0.0
        result = stats.wilcoxon(x, y, alternative=alternative, zero_method="wilcox")
        return "wilcoxon", float(result.statistic), float(result.pvalue), _rank_biserial(x, y)

    result = stats.mannwhitneyu(x, y, alternative=alternative)
    # Tamano del efecto de Vargha-Delaney, reescalado al rango [-1, 1].
    a12 = float(result.statistic) / (x.size * y.size)
    return "mannwhitneyu", float(result.statistic), float(result.pvalue), 2.0 * a12 - 1.0


def compare_all(
    measurements: Mapping[str, Sequence[float]],
    *,
    paired: bool = True,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> list[ComparisonResult]:
    """Compara todas las familias entre si y corrige por comparaciones multiples.

    Args:
        measurements: por cada familia, la metrica medida en cada pliegue. Por
            ejemplo ``{"handcrafted": [0.81, 0.79, ...], "cnn": [...]}``.
        paired: True cuando todas se evaluaron sobre los mismos pliegues.
        alpha: nivel tras la correccion de Holm.

    Returns:
        Una comparacion por par, ordenada por p-valor corregido.
    """
    names = sorted(measurements)
    if len(names) < 2:
        raise ValueError("Hacen falta al menos dos familias que comparar.")

    raw: list[tuple[str, str, str, float, float, float]] = []
    for a, b in combinations(names, 2):
        test, statistic, p, effect = compare_pair(
            a, measurements[a], b, measurements[b], paired=paired, alternative=alternative
        )
        raw.append((a, b, test, statistic, p, effect))

    adjusted = holm_bonferroni([row[4] for row in raw])

    results = [
        ComparisonResult(
            a=a,
            b=b,
            test=test,
            statistic=statistic,
            p_value=p,
            p_adjusted=p_adj,
            n=len(measurements[a]),
            median_a=float(np.median(measurements[a])),
            median_b=float(np.median(measurements[b])),
            effect_size=effect,
            significant=p_adj < alpha,
        )
        for (a, b, test, statistic, p, effect), p_adj in zip(raw, adjusted)
    ]
    return sorted(results, key=lambda r: r.p_adjusted)


def to_markdown(results: Sequence[ComparisonResult]) -> str:
    """Tabla lista para pegar en la bitacora mientras se itera."""
    header = (
        "| A | B | mediana A | mediana B | prueba | p | p ajustado | efecto | significativo |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = [
        f"| {r.a} | {r.b} | {r.median_a:.4f} | {r.median_b:.4f} | {r.test} | "
        f"{r.p_value:.4f} | {r.p_adjusted:.4f} | {r.effect_size:+.3f} | "
        f"{'si' if r.significant else 'no'} |"
        for r in results
    ]
    return header + "\n".join(rows)
