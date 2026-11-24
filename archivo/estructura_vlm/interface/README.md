# interface/ — Contrato visión → lenguaje

**Responsable: Compartido.** Cualquier cambio aquí se acuerda entre ambos.

Define **qué entrega el módulo de visión** y **qué recibe el módulo de lenguaje**.
Es la única conexión entre los dos scopes.

## Archivos

| Archivo                 | Qué es                                                      |
|-------------------------|-------------------------------------------------------------|
| `findings_schema.json`  | Formato oficial (JSON Schema). Es la referencia del contrato |
| `example_findings.json` | Ejemplo de un estudio completo, para entender el formato    |

## Formato (versión 0.1 — borrador para acordar)

Un archivo **JSON Lines** por partición (p. ej. `findings_test.jsonl`), con
**un estudio por línea**:

```
estudio
├── study_id, patient_id, dataset
├── source              quién generó los hallazgos
├── breast_density      composición mamaria BI-RADS (a–d)
└── images[]            una por vista (L/R × CC/MLO)
    ├── image_id, laterality, view
    └── findings[]      masas encontradas en esa imagen
        ├── bbox, score, mask_path
        ├── birads      shape, margin, density, category
        └── features    (opcional) vector de características visuales
```

## Campo `source`: de dónde vienen los hallazgos

| Valor                 | Significado                                            | Para qué sirve                              |
|-----------------------|--------------------------------------------------------|---------------------------------------------|
| `oracle`              | Anotaciones reales convertidas al formato              | Límite superior: lenguaje con visión perfecta |
| `baseline/<Carpeta>`  | Salida de un baseline de visión, p. ej. `baseline/Zambrano2026_MassSeg` | Lenguaje sobre visión del estado del arte |
| `proposed/visNNN`     | Salida de un experimento del módulo de visión propio, p. ej. `proposed/vis003` | El sistema propio |

## Campo `features`

Además de los descriptores BI-RADS (información estructurada), un hallazgo puede
llevar la ruta a un vector de características visuales (p. ej. de Mammo-CLIP).
Sirve para comparar qué familia de extractor preserva mejor la información que usa
el LLM. Es opcional: si es `null`, el LLM trabaja solo con los descriptores.

## Validar un archivo

```python
import json, jsonschema

schema = json.load(open("interface/findings_schema.json", encoding="utf-8"))
with open("ruta/findings_test.jsonl", encoding="utf-8") as f:
    for line in f:
        jsonschema.validate(json.loads(line), schema)
```

## Reglas

- Antes de entregar un archivo de hallazgos, valídalo contra el schema.
- Todo lo que viaja de visión a lenguaje tiene que estar descrito en el schema.
- Si el formato cambia, sube `schema_version` y avisa al otro.
- Cuando haya código para leer/escribir/validar hallazgos, va en esta carpeta.
