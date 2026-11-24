# proposed_method/

La metodología propia es **un solo sistema** con dos módulos independientes y una
capa que los une:

```
                       proposed_method/end_to_end/  (Compartido)
          ┌───────────────────────────────────────────────────────────┐
          │                                                           │
Imagen ──►│  vision/ (Pablo) ──► hallazgos ──► language/ (Johnatan)   │──► Informe
          │                     interface/                            │
          └───────────────────────────────────────────────────────────┘
```

| Módulo        | Responsable | Entrada                          | Salida                               |
|---------------|-------------|----------------------------------|--------------------------------------|
| `vision/`     | Pablo       | Imágenes                         | Hallazgos en formato `interface/`    |
| `language/`   | Johnatan    | Hallazgos en formato `interface/` | Informe                              |
| `end_to_end/` | Compartido  | Imágenes                         | Informe (llamando a los dos módulos) |

Cada módulo tiene la misma estructura interna (`configs/`, `src/`, `notebooks/`,
`results/`) y su propio `README.md` con su registro de experimentos.

## Reglas de arquitectura

| Módulo        | Puede importar                                        | No puede importar      |
|---------------|-------------------------------------------------------|------------------------|
| `vision/`     | `shared/common/`, `shared/vision/`, `interface/`      | nada de `language/`    |
| `language/`   | `shared/common/`, `shared/language/`, `interface/`    | nada de `vision/`      |
| `end_to_end/` | todo lo anterior, más `vision/` y `language/`         | —                      |

La información pasa de visión a lenguaje **solo** a través de archivos de hallazgos
que cumplen el contrato. Si lenguaje necesita un dato nuevo de visión, se agrega al
contrato (de acuerdo entre ambos), no con un atajo en el código.

## Identificadores de experimentos

Cada módulo numera sus experimentos con su propio prefijo, para que nunca se
confundan en las tablas:

| Módulo        | Prefijo  | Ejemplo  |
|---------------|----------|----------|
| `vision/`     | `vis`    | `vis003` |
| `language/`   | `lang`   | `lang002`|
| `end_to_end/` | `e2e`    | `e2e001` |

Cada experimento tiene su config (`configs/vis003.yaml`) y su carpeta de resultados
(`results/vis003/`).
