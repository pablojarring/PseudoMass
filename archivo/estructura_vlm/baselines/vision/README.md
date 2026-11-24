# baselines/vision/ — Pablo

- **Entrada**: imágenes de `data/vision/processed/`.
- **Salida**: métricas en `results/` y hallazgos en
  `results/findings/findings_<split>.jsonl` (formato `interface/`,
  `source = "baseline/<Carpeta>"`).

## Índice

Candidatos iniciales; ajustar según lo que se decida implementar.

| Carpeta                    | Paper                                           | Tarea                                                 | Código original                         | Estado    |
|----------------------------|-------------------------------------------------|-------------------------------------------------------|-----------------------------------------|-----------|
| `Zambrano2026_MassSeg`     | MassSeg-Framework (Life, 2026)                  | Detección + segmentación de masas                     | por verificar                           | Pendiente |
| `Duque2024_DeformableDETR` | Deformable DETR para masas (IEEE ARGENCON 2024) | Detección de masas                                    | por verificar                           | Pendiente |
| `Ghosh2024_MammoCLIP`      | Mammo-CLIP (MICCAI 2024)                        | Extractor de características (llena `features`)       | https://github.com/batmanlab/Mammo-CLIP | Pendiente |
