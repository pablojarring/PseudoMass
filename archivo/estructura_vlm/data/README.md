# data/

| Carpeta               | Responsable | Qué contiene                                                          | ¿Git? |
|-----------------------|-------------|-----------------------------------------------------------------------|-------|
| `splits/`             | Compartido  | Particiones train/val/test por paciente (un CSV por dataset)          | Sí    |
| `vision/raw/`         | Pablo       | Imágenes y anotaciones tal como se descargan. **Nunca se modifican.** | No    |
| `vision/processed/`   | Pablo       | Imágenes preprocesadas y hallazgos oráculo                            | No    |
| `language/raw/`       | Johnatan    | Informes de texto tal como se obtienen. **Nunca se modifican.**       | No    |
| `language/processed/` | Johnatan    | Informes limpios y normalizados                                       | No    |

Dentro de cada una, una subcarpeta por dataset: `vision/raw/vindr_mammo/`,
`language/processed/<dataset>/`, etc.

## Cómo se relacionan visión y lenguaje

La imagen y el informe de un mismo estudio viven en carpetas distintas, pero se
unen por **`study_id`** (y `patient_id`). Esa es la llave de todo el proyecto.

## Particiones (`splits/`): la regla más importante

- Un CSV por dataset, p. ej. `splits/vindr_mammo.csv`, con columnas
  `patient_id, study_id, split`.
- Se divide **por paciente**, no por imagen: todo lo de una paciente queda en la
  misma partición.
- **Visión y lenguaje usan exactamente los mismos splits.** Si el LLM se entrena
  con informes de estudios que visión usa como test, la evaluación del sistema
  completo queda contaminada.
- Se generan una sola vez (semilla fija) y no se cambian sin acuerdo.

## Hallazgos oráculo

`vision/processed/<dataset>/findings_oracle_<split>.jsonl` contiene las anotaciones
reales convertidas al formato de `interface/` (`source = "oracle"`). Pablo los genera
primero: con ellos el módulo de lenguaje se puede desarrollar sin esperar a que
exista un modelo de visión.

## Datasets

| Dataset       | Scope    | Estado                  |
|---------------|----------|-------------------------|
| VinDr-Mammo   | vision   | Seleccionado            |
| EMBED         | vision   | Seleccionado            |
| DMID          | vision   | Seleccionado            |
| CBIS-DDSM     | vision   | Seleccionado            |
| _por definir_ | language | Johnatan                |

Si un dataset trae imágenes **y** texto (informes, notas clínicas), las imágenes van
a `vision/` y el texto a `language/`, con el mismo nombre de subcarpeta.

## Importante

- **OneDrive**: VinDr-Mammo o EMBED ocupan cientos de GB y saturarían la
  sincronización. Guárdalos fuera de OneDrive (o en el servidor con la GPU) y pon
  la ruta en los `configs/`.
- **Licencias**: VinDr-Mammo y EMBED requieren acceso con credenciales y acuerdo de
  uso; no se pueden redistribuir. Cada integrante debe tener su propio acceso.
