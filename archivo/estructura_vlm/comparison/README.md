# comparison/

Junta resultados ya generados para producir las tablas y figuras de la tesis.
**Aquí no se entrena nada.**

| Carpeta       | Responsable | Pregunta que responde                                   | Compara                                                         |
|---------------|-------------|---------------------------------------------------------|-----------------------------------------------------------------|
| `vision/`     | Pablo       | ¿Qué tan bien detecta, segmenta y caracteriza las masas? | `baselines/vision/` vs. `proposed_method/vision/`               |
| `language/`   | Johnatan    | Dados unos hallazgos, ¿qué tan bueno es el informe?     | `baselines/language/` vs. `proposed_method/language/`           |
| `end_to_end/` | Compartido  | ¿El sistema completo supera a un VLM directo?           | `proposed_method/end_to_end/` vs. `baselines/end_to_end/`       |

## La tabla que conecta ambos scopes

En `language/`, cada modelo de lenguaje se evalúa con hallazgos de distintas fuentes:

| Modelo de lenguaje | Hallazgos `oracle` | Hallazgos de baseline de visión | Hallazgos de visión propia |
|--------------------|--------------------|---------------------------------|----------------------------|
| Baseline [...]     | ...                | ...                             | ...                        |
| **Propuesta**      | ...                | ...                             | ...                        |

La caída desde la columna `oracle` hacia las demás muestra **cuánto del error del
informe se debe al módulo de visión**.

## Regla

Todas las filas de una tabla usan las **mismas particiones** (`data/splits/`) y las
**mismas métricas** (`shared/`).
