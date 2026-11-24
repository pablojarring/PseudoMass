# PseudoMass

Detección y segmentación de masas en mamografía. El segmentador se entrena, además de con las máscaras de
CBIS-DDSM, con **pseudo-máscaras que SAM dibuja a partir de las cajas anotadas de VinDr-Mammo**. VinDr es una
base digital que trae cajas de radiólogos pero ninguna máscara. Así el segmentador aprende de mamografía
digital sin que nadie haya delineado una sola masa digital a mano.

Tesis de pregrado de **Pablo Jarrín**, Ingeniería en Ciencias de la Computación, Universidad San Francisco de
Quito (USFQ), 2026. Tutor: Noel Pérez Pérez. El documento final está en
[`entregables/entregable3/latex/main.pdf`](entregables/entregable3/latex/main.pdf).

## El sistema (E_4 + `c_saml`)

```
mamografía ──► Fase 1: detección ─────────────────► Fase 2: segmentación ──────────► máscara de cada masa
               4 Faster R-CNN (EfficientNet-B5,       4 U-Net (semillas 1-4) entrenados
               pesos Mammo-CLIP) entrenados con        con CBIS-DDSM + pseudo-máscaras
               CBIS-DDSM + cajas de VinDr-Mammo;       de SAM sobre VinDr-Mammo;
               calibración de Platt + WBF;             se promedian sus probabilidades
               umbral de 1 FP/img (CBIS val)
```

## Resultados en prueba

Dice de extremo a extremo por masa, frente al detector campeón entrenado solo con película. Es una única
lectura de la prueba, hecha el 21-22/11/2026, con los resultados esperados registrados antes de abrirla.
Entre corchetes va el IC del 95 % por remuestreo de pacientes.

| Base (masas) | Campeón → PseudoMass | Diferencia | Veredicto |
|---|---|---|---|
| CBIS-DDSM test (378) | 0,693 → 0,684 | −0,009 [−0,027; +0,009] | no concluyente (no inferioridad con δ = 0,02) |
| TOMPEI-CMMD (745) | 0,594 → 0,707 | +0,113 [+0,097; +0,130] | confirmado |
| CDD-CESM (176) | 0,522 → 0,578 | +0,056 [+0,027; +0,086] | confirmado |
| INbreast (83) | 0,805 → 0,861 | +0,056 [+0,035; +0,078] | confirmado |

La procedencia de cada cifra está en [`entregables/entregable3/README.md`](entregables/entregable3/README.md).

## Estructura

```
src/pseudomass/
├── rutas.py            dónde están los datos, los pesos y las salidas (lee configs/paths.yaml)
├── datos/              descarga, curación, particiones por paciente, parches; bases externas (TOMPEI, CDD-CESM, INbreast)
├── deteccion/          Fase 1: Faster R-CNN, búsqueda de hiperparámetros, calibración y WBF (wbf.py)
├── segmentacion/       Fase 2: U-Net, pseudo-máscaras de SAM (pseudo_sam.py), entrenamiento (entrenar_seg.py)
├── evaluacion/         cascada, FROC, Dice, IC por paciente, prueba única y guardas que impiden leer la prueba antes de tiempo
└── caracteristicas/    codificador Mammo-CLIP que usan los detectores
configs/experiments/    un YAML por experimento (los de E_4 están en exp042_det_digital/)
scripts/sistema/        guiones del sistema final (e4_saml_val.sh, prueba_unica.sh, apertura_prueba.sh)
scripts/documento/      figuras, tablas y auditorías del documento
tests/                  pruebas (pytest)
docs/                   métodos, resultados, protocolo de la prueba, receta de reproducción
entregables/            el documento final (LaTeX, PDF, Word)
archivo/                lo que no forma parte del sistema final, sin borrar nada
```

**¿Buscas un archivo que cita el documento?** El documento usa los nombres anteriores a la limpieza
(`massfeat.autonomo...`, `detmax...`). La equivalencia de cada uno está en
[`docs/mapa_nombres.md`](docs/mapa_nombres.md). La versión entregada, con los nombres originales, es la
etiqueta `v1.0-tesis`.

## Instalar

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[deep,seg,dev]"         # SAM, YOLO y RT-DETR: pip install -e ".[sam]" (en el servidor, entorno aparte)
cp configs/paths.example.yaml configs/paths.yaml   # y ajusta las rutas a tu máquina
pseudomass info                                    # comprueba el entorno y las rutas
pytest -q
```

`configs/paths.yaml` (no va en git) indica dónde están:

| Clave | Qué es |
|---|---|
| `data_root` | las bases de datos y sus derivados (`derived/`) y pesos preentrenados (`weights/`) |
| `outputs` | las salidas de los experimentos (`outputs/experiments/expNNN_*`) |
| `campeon` | las salidas del detector campeón, la línea base |
| `estado` | los congelados de la prueba única y el candado `PRUEBA_DESBLOQUEADA` |

Cada clave se puede sustituir por una variable de entorno: `PSEUDOMASS_DATOS`, `PSEUDOMASS_SALIDAS`,
`PSEUDOMASS_CAMPEON` y `PSEUDOMASS_ESTADO`. Los guiones de shell cargan `scripts/entorno.sh`. El Python de
cada máquina va en `configs/entorno.local.sh`, que tampoco va en git.

## Reproducir

La receta completa, con los entornos, la descarga de cada base y el orden de entrenamiento, está en
[`docs/reproducir.md`](docs/reproducir.md). Esa receta usa los nombres viejos: tradúcelos con el mapa. El
sistema final en validación, una vez entrenados los modelos y guardadas sus predicciones, se corre así:

```bash
bash scripts/sistema/e4_saml_val.sh        # escribe outputs/experiments/exp064_e4_saml/val (≈ 45 min en una H200)
```

Para comprobar que los pesos y las predicciones en disco son exactamente los que se congelaron antes de
abrir la prueba:

```bash
source scripts/entorno.sh
$PY -m pseudomass.evaluacion.prueba_unica verificar --out $E/exp064_e4_saml --seg saml --congelado $ESTADO/congelado_e4.json
```

## Datos

No se incluye ninguna imagen ni ningún peso entrenado.

| Base | Uso | Origen |
|---|---|---|
| CBIS-DDSM | entrenamiento, validación y prueba | TCIA (CC BY 3.0) |
| VinDr-Mammo | cajas para el detector (train y val) y para las pseudo-máscaras (`training`); su `test` no se usa | PhysioNet, acceso con credenciales |
| TOMPEI-CMMD | prueba externa digital | imágenes CMMD de TCIA; máscaras TOMPEI-CMMD v01 |
| CDD-CESM | prueba externa (baja energía) | TCIA |
| INbreast | prueba externa digital | copia de Kaggle (`ramanathansp20/inbreast-dataset`) |

La procedencia de cada copia está en [`docs/datasets.md`](docs/datasets.md) y [`docs/r2_procedencia.md`](docs/r2_procedencia.md).
