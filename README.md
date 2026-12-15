# PseudoMass

Detección y segmentación de masas en mamografía. El segmentador se entrena con las máscaras de CBIS-DDSM y con
**pseudo-máscaras que SAM dibuja dentro de las cajas anotadas de VinDr-Mammo**. VinDr es una base digital que trae cajas
de radiólogos pero ninguna máscara. Así el segmentador aprende de mamografía digital sin que nadie haya delineado una
sola masa digital a mano.

Tesis de pregrado de **Pablo Jarrín**, Ingeniería en Ciencias de la Computación, Universidad San Francisco de Quito
(USFQ), 2026. Tutor: Noel Pérez Pérez. El documento final está en
[`entregables/final/latex/main.pdf`](entregables/final/latex/main.pdf) (la versión anterior, la del entregable 3, está en la etiqueta `v1.0-tesis`).
La versión en español para la biblioteca de la USFQ, con las mismas cifras, tiene sus fuentes en [`entregables/biblioteca/`](entregables/biblioteca/README.md).

## El sistema

```
mamografía ──► Fase 1: detección ─────────────────► Fase 2: segmentación ──────────► máscara de cada masa
               4 Faster R-CNN (EfficientNet-B5,       4 U-Net (semillas 1-4) entrenadas
               pesos de Mammo-CLIP) entrenados        con CBIS-DDSM + pseudo-máscaras
               con CBIS-DDSM + cajas de               de SAM sobre VinDr-Mammo;
               VinDr-Mammo; se calibran, se           se promedian sus probabilidades
               fusionan y se reajusta la caja
```

Una detección se acepta si supera el umbral que da 1 falsa alarma por imagen en la validación de esa base.

## Resultados en prueba

Dice de extremo a extremo por masa (una masa no detectada cuenta 0) frente a la línea base, un conjunto de 12 detectores
con un segmentador entrenado solo con película. La prueba se leyó una única vez, el 21-22/11/2026, con los resultados
esperados registrados antes de abrirla. Entre corchetes va el intervalo del 95 % por remuestreo de pacientes.

| Base (masas) | Línea base → PseudoMass | Diferencia | Veredicto |
|---|---|---|---|
| CBIS-DDSM, película (378) | 0,693 → 0,684 | −0,009 [−0,027; +0,009] | no concluyente (no inferioridad con margen 0,02) |
| TOMPEI-CMMD, digital (745) | 0,594 → 0,707 | +0,113 [+0,097; +0,130] | confirmado |
| CDD-CESM, digital (176) | 0,522 → 0,578 | +0,056 [+0,027; +0,086] | confirmado |
| INbreast, digital (83) | 0,805 → 0,861 | +0,056 [+0,035; +0,078] | confirmado |

Dos de los 12 detectores de la línea base también entrenaron con cajas de VinDr-Mammo, así que la comparación es
conservadora.

## Reproducir

```bash
pip install -e ".[dev]"
python scripts/documento/verificar_documento.py     # 3 min, sin GPU ni imágenes
```

Recalcula las tablas de validación y prueba desde los resultados por masa de [`resultados/`](resultados/README.md) y
comprueba cada fila de tabla y cada frase con cifras del documento final; termina con error si alguna no coincide. Para ir de las bases públicas al sistema entrenado:

```bash
scripts/sistema/preparar_datos.sh      # recortes, mamografías reducidas y particiones (10 min)
scripts/sistema/entrenar.sh            # detectores, pseudo-máscaras y U-Net (7 h de una H200)
scripts/linea_base/entrenar.sh         # la línea base (18 h)
scripts/sistema/predecir_val.sh        # predicciones en las cuatro bases
scripts/sistema/e4_saml_val.sh         # evaluación en validación
scripts/sistema/evaluar_prueba.sh congelar|ensayo|prueba   # congelar, ensayar y evaluar una vez en prueba
```

Ningún entrenamiento lee una partición de prueba. Un sistema reentrenado da cifras cercanas a las del documento, no idénticas
(el entrenamiento en GPU no es determinista); el reentrenamiento del 12/12/2026 quedó a 0,007 o menos del Dice de validación de
cada base (`resultados/reentrenamiento/`).

El entorno, la descarga de cada base y de dónde sale cada tabla y figura están en
[`docs/reproducir.md`](docs/reproducir.md). Los estudios que justifican cada decisión de diseño se lanzan con `scripts/estudios/ablaciones.sh`, y
[`docs/experimentos.md`](docs/experimentos.md) lista todos los experimentos, elegidos o no, con su configuración y su resultado.

## Estructura

```
src/pseudomass/         el paquete
├── rutas.py              dónde están los datos, los pesos y las salidas (lee configs/paths.yaml)
├── cli.py                órdenes de preparación y entrenamiento (`pseudomass --help`)
├── datos/                descarga, índices, recortes y particiones por paciente
│   └── externas/           TOMPEI-CMMD, CDD-CESM e INbreast
├── deteccion/            Fase 1: entrenar (detector.py), calibrar y fusionar (wbf.py), reajustar la caja (reajuste.py)
├── segmentacion/         Fase 2: pseudo-máscaras (pseudo_sam.py) y entrenar la U-Net (entrenar_seg.py)
├── evaluacion/           evaluar el sistema (evaluar_seg.py), métricas, intervalos y las guardas de la prueba
├── estudios/             experimentos que justifican decisiones de diseño
├── caracteristicas/      codificador de Mammo-CLIP
└── descartados/          métodos que se probaron y no se adoptaron (ver su README.md)
configs/experiments/    un YAML por entrenamiento, elegido o no (catálogo en docs/experimentos.md); los 4 detectores finales están en exp042_det_digital/
scripts/
├── sistema/              preparar datos, entrenar, evaluar, la apertura de la prueba y la prueba de un sistema reentrenado
├── linea_base/           entrenar la línea base
├── estudios/             ablaciones.sh, un estudio por palabra
├── documento/            tablas, figuras, auditorías y el verificador de cifras
└── demo/                 demostración del sistema para la defensa
resultados/             resultados por masa, en validación y prueba, que sostienen cada cifra (4,5 MB)
tests/                  pruebas (pytest)
docs/                   métodos, resultados, protocolo de la prueba y guía de reproducción; `historico/` son notas de trabajo
entregables/final/      el documento final (LaTeX y PDF)
entregables/biblioteca/ la tesis en español, formato de la biblioteca de la USFQ (LaTeX; el PDF no va en git)
```

`main` contiene el código que reproduce el documento final y, aparte, en `src/pseudomass/descartados/`, los métodos que se
probaron y no se adoptaron, con lo que probaba cada uno y qué pasó. Nada del documento final depende de esa carpeta. Los
guiones de análisis intermedios y la versión 3 del documento siguen en las etiquetas `v1.0-tesis` (en su sitio original) y
`v2.0-final` (carpeta `archivo/`). Las notas antiguas citan archivos con los nombres de antes de ordenar el código
(`massfeat`, `detmax`); su equivalencia está en [`docs/mapa_nombres.md`](docs/mapa_nombres.md).

## Datos

No se incluye ninguna imagen ni ningún peso entrenado. Cada base se descarga de su origen, con su licencia.

| Base | Uso | Origen |
|---|---|---|
| CBIS-DDSM | entrenamiento, validación y prueba | TCIA (CC BY 3.0) |
| VinDr-Mammo | cajas para los detectores y para las pseudo-máscaras; solo su parte de entrenamiento | PhysioNet, con acuerdo de uso |
| TOMPEI-CMMD | validación y prueba externas | imágenes de CMMD y máscaras de TOMPEI-CMMD, en TCIA |
| CDD-CESM | validación y prueba externas (baja energía) | TCIA |
| INbreast | validación y prueba externas | copia de Kaggle (`ramanathansp20/inbreast-dataset`) |
