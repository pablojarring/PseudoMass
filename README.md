# MammographyVLM

Proyecto integrador compartido: sistema visión-lenguaje (VLM) que genera informes
radiológicos a partir de mamografías.

El sistema tiene **dos módulos con responsables distintos**, unidos por un **contrato**:

```
Mamografía ──► [ Módulo de VISIÓN ] ──► hallazgos ──► [ Módulo de LENGUAJE ] ──► Informe
                      Pablo             interface/            Johnatan
```

## Scopes y responsables

| Scope        | Responsable | Qué resuelve                                                                              |
|--------------|-------------|-------------------------------------------------------------------------------------------|
| `vision`     | Pablo       | Detección, segmentación y caracterización BI-RADS de masas; extracción de características |
| `language`   | Johnatan    | Generación del informe radiológico con LLM a partir de los hallazgos                      |
| `end_to_end` | Compartido  | Sistema completo y comparación con VLMs que van directo de la imagen al informe           |
| `interface/` | Compartido  | El contrato: formato de los hallazgos que pasan de visión a lenguaje                      |

## Estructura

```
MammographyVLM/
├── interface/            ★ Contrato visión → lenguaje (formato de los hallazgos)
├── data/
│   ├── splits/           Particiones por paciente, LAS MISMAS para ambos scopes
│   ├── vision/           Imágenes y anotaciones (cajas, máscaras, BI-RADS)
│   └── language/         Informes radiológicos en texto
├── shared/
│   ├── common/           Utilidades de ambos (splits, semillas, rutas)
│   ├── vision/           Preprocesado y métricas de visión
│   └── language/         Métricas de informes y utilidades de LLM
├── baselines/            Una carpeta por paper, agrupadas por scope
│   ├── _template/
│   ├── vision/
│   ├── language/
│   └── end_to_end/
├── proposed_method/      Metodología propia: UN sistema, dos módulos + integración
│   ├── vision/
│   ├── language/
│   └── end_to_end/
└── comparison/           Tablas y figuras finales, por scope
    ├── vision/
    ├── language/
    └── end_to_end/
```

Para orientarse: **primero la etapa** (`data`, `baselines`, `proposed_method`...),
**luego el scope** (`vision`, `language`, `end_to_end`). Cada carpeta tiene un
`README.md` que explica qué va ahí.

## La idea clave: el contrato

Visión y lenguaje **no se llaman entre sí**. Se comunican con archivos de hallazgos
en el formato definido en `interface/`:

- Todo modelo de visión (baseline o propio) **escribe** hallazgos en ese formato.
- Todo modelo de lenguaje (baseline o propio) **lee** hallazgos en ese formato,
  sin importar qué modelo los generó.

Esto permite:

1. Que lenguaje avance sin esperar a visión, usando hallazgos **oráculo**
   (las anotaciones reales de los radiólogos convertidas al formato).
2. Combinar cualquier modelo de visión con cualquier modelo de lenguaje.
3. Medir cuánto del error del informe viene de visión y cuánto de lenguaje.

## Reglas de colaboración

- **Cada quien trabaja en su scope.** Pablo en las carpetas `vision/`, Johnatan en
  las `language/`. Así casi no hay conflictos en git.
- **Lo compartido se cambia de acuerdo.** `interface/`, `data/splits/`,
  `shared/common/` y las carpetas `end_to_end/` se modifican mediante pull request
  revisado por el otro.
- **Ramas con prefijo de scope**: `vision/<tema>`, `language/<tema>`, `shared/<tema>`.
- **Dependencias en una sola dirección** (ver `proposed_method/README.md`):
  `vision` y `language` nunca se importan entre sí; solo `end_to_end` usa ambos.
- **Mismas particiones y métricas para todos** (`data/splits/` y `shared/`).
  Sin esto la comparación no es justa.
- **Hiperparámetros en `configs/`**, no escritos a mano dentro del código.
- **Notebooks para explorar, `src/` para lo definitivo.**
- Datos y pesos de modelos no se suben a git (ver `.gitignore`).

## Flujo de trabajo

| Paso | Qué                                                                   | Responsable |
|------|-----------------------------------------------------------------------|-------------|
| 1    | Acordar el contrato (`interface/`) y las particiones (`data/splits/`) | Compartido  |
| 2    | Generar hallazgos oráculo desde las anotaciones (desbloquea lenguaje) | Pablo       |
| 3    | Baselines de cada scope, en paralelo                                  | Cada uno    |
| 4    | Método propio de cada módulo, en paralelo                             | Cada uno    |
| 5    | Integración en `proposed_method/end_to_end/`                          | Compartido  |
| 6    | Tablas y figuras en `comparison/`                                     | Compartido  |
