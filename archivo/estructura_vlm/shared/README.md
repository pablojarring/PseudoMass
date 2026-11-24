# shared/

Código reutilizable. Aquí no se entrena ni se guardan resultados; solo funciones.

| Carpeta     | Responsable | Qué va                                                                                     | Quién lo usa                     |
|-------------|-------------|--------------------------------------------------------------------------------------------|----------------------------------|
| `common/`   | Compartido  | Lectura de `data/splits/`, semillas, rutas                                                 | Todos                            |
| `vision/`   | Pablo       | Carga y preprocesado de imágenes; métricas de detección, segmentación y BI-RADS; dibujar cajas y máscaras | Baselines y método de visión     |
| `language/` | Johnatan    | Carga de informes; métricas de calidad de informes; utilidades de prompts                 | Baselines y método de lenguaje   |

## ¿Dónde pongo una función?

- La usan varias carpetas **del mismo scope** → `shared/<scope>/`.
- La usan **ambos scopes** → `shared/common/`.
- Lee, escribe o valida **hallazgos** → no va aquí, va en `interface/`.

## Métricas

Baselines y método propio de un mismo scope deben evaluarse con **la misma
función**. Ejemplos (a confirmar por cada responsable):

- `vision/`: sensibilidad y mAP (detección), Dice e IoU (segmentación),
  F1 y AUC (descriptores y categoría BI-RADS).
- `language/`: métricas de informes radiológicos (p. ej. GREEN, RadCliQ) y de texto
  (p. ej. BLEU, ROUGE).
