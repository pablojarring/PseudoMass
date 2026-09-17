# proposed_method/vision/ — Pablo

- **Entrada**: imágenes de `data/vision/processed/`.
- **Salida**: `results/visNNN/findings_<split>.jsonl` en formato `interface/`, con
  `source = "proposed/visNNN"`, además de las métricas del experimento.

## Etapas previstas

1. **Detección** de masas.
2. **Segmentación** de cada masa detectada.
3. **Caracterización BI-RADS** (forma, margen, densidad, categoría).
4. **Extracción de características**: comparar familias de extractores según cuánto
   de la información útil llega al LLM (campo `features` del contrato).

Cuando `src/` crezca, se puede dividir por etapa: `detection/`, `segmentation/`,
`birads/`, `features/`. De momento, empezar simple.

## Registro de experimentos

| ID     | Config               | Descripción breve | Resultado principal | ¿Hallazgos exportados? |
|--------|----------------------|-------------------|---------------------|------------------------|
| vis001 | `configs/vis001.yaml` | [...]             | [...]               | [ ]                    |
