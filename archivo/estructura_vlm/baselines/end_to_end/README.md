# baselines/end_to_end/ — Compartido

Modelos visión-lenguaje que van **directo de la imagen al informe**, sin separar
visión y lenguaje ni pasar por el contrato. Son la referencia con la que se compara
el sistema completo (`proposed_method/end_to_end/`).

- **Entrada**: imágenes de `data/vision/processed/`.
- **Salida**: informes y métricas en `results/`, evaluados con las mismas métricas de
  informe que usa lenguaje (`shared/language/`).

## Índice

Candidatos iniciales; ajustar según lo que se decida implementar.

| Carpeta               | Paper                                         | Código / pesos                                   | Estado    |
|-----------------------|-----------------------------------------------|--------------------------------------------------|-----------|
| `Google2025_MedGemma` | MedGemma technical report (arXiv:2507.05201)  | https://huggingface.co/google/medgemma-1.5-4b-it | Pendiente |
| `Sung2025_AMRG`       | AMRG (arXiv:2508.09225)                       | por verificar                                    | Pendiente |
