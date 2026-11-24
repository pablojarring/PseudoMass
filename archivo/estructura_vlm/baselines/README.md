# baselines/

Una carpeta por paper que se reimplementa o se ejecuta como punto de comparación,
agrupadas por scope.

| Carpeta       | Responsable | Qué va                                         | Entrada → Salida                     |
|---------------|-------------|------------------------------------------------|--------------------------------------|
| `vision/`     | Pablo       | Detección, segmentación, BI-RADS, extractores  | Imagen → hallazgos (`interface/`)    |
| `language/`   | Johnatan    | Generación de informes con LLM                 | Hallazgos (`interface/`) → informe   |
| `end_to_end/` | Compartido  | VLMs que van directo de la imagen al informe   | Imagen → informe                     |

Cada subcarpeta tiene su propio `README.md` con el índice de sus baselines.

## ¿En qué scope va un paper?

- ¿Recibe una imagen y devuelve cajas, máscaras, descriptores o vectores? → `vision/`
- ¿Recibe hallazgos y devuelve un informe? → `language/`
- ¿Recibe una imagen y devuelve directamente un informe? → `end_to_end/`
- ¿Es una métrica (p. ej. GREEN) o un benchmark (p. ej. MammoVQA)? → no es un
  baseline: la métrica va a `shared/` y el benchmark a `data/`.

## Cómo se conectan los baselines de ambos scopes

Los baselines de lenguaje no usan el **código** de visión, sino sus **archivos de
hallazgos**. Por eso cualquier baseline de lenguaje se puede evaluar con hallazgos
de distintas fuentes:

```
 oracle (anotaciones reales) ─────┐
 baselines/vision/<paper> ────────┼──► hallazgos ──► baselines/language/<paper> ──► informe
 proposed_method/vision/<exp> ────┘   (interface/)
```

Como mínimo, cada baseline de lenguaje se evalúa con hallazgos `oracle`.

## Cómo añadir un paper

1. Copia `_template/` dentro del scope que corresponda y renómbrala como
   `AutorAño_NombreCorto`. Ejemplo: `vision/Ghosh2024_MammoCLIP/`.
2. Llena la ficha de su `README.md`.
3. Usa los datos de `data/`, las particiones de `data/splits/` y las métricas de `shared/`.
4. **Si es de visión**: exporta sus hallazgos en formato `interface/`, con
   `source = "baseline/<Carpeta>"`, para que lenguaje pueda usarlos.
5. Añade una fila al índice del `README.md` de su scope.
