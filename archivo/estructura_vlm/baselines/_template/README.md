# [AutorAño_NombreCorto]

> Copia esta carpeta dentro de `vision/`, `language/` o `end_to_end/`, renómbrala y
> reemplaza lo que está entre corchetes.

## Ficha del paper

- **Scope**: [vision / language / end_to_end]
- **Responsable**: [Pablo / Johnatan / Compartido]
- **Cita**: [Autores, título, revista/congreso, año]
- **DOI / enlace**: [...]
- **Código original**: [repo oficial o "no disponible"]
- **Tarea**: [detección / segmentación / BI-RADS / generación de informes / ...]
- **Dataset del paper**: [...]

## Entrada y salida

- **Entrada**: [imagen / hallazgos `interface/` (indicar qué `source`)]
- **Salida**: [hallazgos en `results/findings/` / informes en `results/<source>/` / ...]

## Qué se replica

- [ ] [Ej.: entrenamiento completo / solo inferencia con pesos oficiales]
- [ ] [Ej.: evaluación en nuestras particiones de VinDr-Mammo]

## Contenido de esta carpeta

| Carpeta      | Qué va                                        |
|--------------|-----------------------------------------------|
| `configs/`   | Hiperparámetros y rutas (YAML)                |
| `src/`       | Código del modelo, entrenamiento e inferencia |
| `notebooks/` | Exploración y pruebas rápidas                 |
| `results/`   | Métricas (CSV/JSON), salidas, figuras y logs  |

## Cómo ejecutar

```bash
# [comando de entrenamiento / evaluación]
```

## Resultados

| Métrica | Reportado en el paper | Obtenido aquí | Notas |
|---------|-----------------------|---------------|-------|
| [...]   | [...]                 | [...]         | [...] |

## Diferencias con el paper original

- [Cambios de dataset, resolución, hiperparámetros, etc., y por qué]
