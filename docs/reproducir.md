# Cómo reproducir el documento final

Hay tres niveles, de menos a más costoso:

| Nivel | Qué se comprueba | Qué hace falta | Tiempo |
|---|---|---|---|
| **A. Las cifras** | Cada tabla y cada frase con números del documento sale de los resultados guardados | Este repositorio | 3 min, sin GPU |
| **B. El sistema** | De las bases públicas al sistema entrenado y evaluado en validación | Las bases (450 GB) y una GPU | unas 8 h de GPU (18 h más con la línea base) |
| **C. Las decisiones de diseño** | Los estudios que justifican cada parte del método | Lo de B | de 0 a 71 h de GPU por estudio |

La **prueba de la tesis** no se repite. Se abrió una sola vez, el 21-22/11/2026, con el sistema ya congelado (sección 7.1). Sus
resultados por masa están en `resultados/`, y con ellos el nivel A recalcula todas las tablas de prueba. Un sistema **reentrenado**
sí se puede evaluar en prueba, una vez y con el mismo protocolo (sección 7.2). Ningún entrenamiento lee una partición de prueba.

## 1. Las cifras (nivel A)

```bash
pip install -e ".[dev]"
python scripts/documento/verificar_documento.py
```

El guion hace tres cosas:

1. Recalcula las tablas de validación y prueba (Dice, reparto por fases, FROC, HD95 y sus intervalos por paciente) desde las series
   por masa de `resultados/`. Son 2.776 cifras.
2. Arma con ellas cada fila de tabla y cada frase con números, y la busca en `main.tex`.
3. Lista las cifras que no puede comprobar: parámetros de entrenamiento, tamaños de imagen y cifras de otros trabajos.

Por defecto lee el documento final, `entregables/final/latex/main.tex` (13/12/2026), donde todas las frases coinciden. Cualquier
diferencia es un error y el guion termina con código 1. La versión 3 (`entregables/entregable3/latex/main.tex`, en la etiqueta `v1.0-tesis`) tenía cinco erratas
que el documento final corrige; el guion aún las reconoce y dice el valor correcto.

## 2. Entorno y datos

Se usó Python 3.12.3, torch 2.6.0 con CUDA 12.4 y GPU NVIDIA H200 de 144 GB. Entrenar un detector ocupa 13 GB de GPU.
Las versiones exactas están en `configs/entornos/`.

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install -r configs/entornos/general.txt
.venv/bin/pip install --no-deps -e .

# SAM, YOLOv11 y RT-DETR van en un segundo entorno, que reutiliza los paquetes del primero
python3 -m venv .venv-yolo
echo "import site; site.addsitedir('$(.venv/bin/python -c "import site;print(site.getsitepackages()[0])")')" \
  > "$(.venv-yolo/bin/python -c "import site;print(site.getsitepackages()[0])")/base_venv.pth"
.venv-yolo/bin/pip install ultralytics==8.4.184

cat > configs/entorno.local.sh <<EOF2
PSEUDOMASS_PY=$PWD/.venv/bin/python
PSEUDOMASS_PY_YOLO=$PWD/.venv-yolo/bin/python
GPUS="0"          # GPU que pueden usar los guiones, separadas por espacios
EOF2
cp configs/paths.example.yaml configs/paths.yaml     # y escribe la carpeta de los datos
.venv/bin/pseudomass info                            # comprueba el entorno y las rutas
.venv/bin/pytest -q
```

Las bases se descargan de su origen, con sus licencias. Cada una va en una carpeta dentro de `data_root`:

| Base | Carpeta | Cómo se consigue | Tamaño |
|---|---|---|---|
| CBIS-DDSM (masas) | `CBIS-DDSM/` | `pseudomass download cbis_ddsm` (TCIA, sin cuenta, unos 20 min) | 77 GB |
| VinDr-Mammo | `physionet.org/files/vindr-mammo/1.0.0/` | PhysioNet, con cuenta y acuerdo de uso | 338 GB |
| CMMD (imágenes) | `CMMD/images/` | `pseudomass download cmmd` (TCIA, sin cuenta) | 22 GB |
| TOMPEI-CMMD (máscaras) | `TOMPEI-CMMD/`, con el ZIP descomprimido en `masks_json/` | TCIA, página *TOMPEI-CMMD*: hoja clínica, digest de NBIA y `TOMPEI-CMMD_v01_20250123.zip` | 35 MB |
| CDD-CESM | `CDD-CESM/`, con las imágenes en `raw/` | TCIA, página *CDD-CESM*: imágenes (Aspera), `Radiology-manual-annotations.xlsx` y `Radiology_hand_drawn_segmentations_v2.csv` | 1,5 GB |
| INbreast | `INbreast_kaggle/INbreast Release 1.0/` | Kaggle, `ramanathansp20/inbreast-dataset` | 8,4 GB |

La procedencia de la copia usada de cada base está en [`datasets.md`](datasets.md) y [`r2_procedencia.md`](r2_procedencia.md).

```bash
scripts/sistema/preparar_datos.sh        # añade `base` para la línea base
```

Descarga los pesos de Mammo-CLIP y SAM, construye los recortes y mamografías reducidas (41 GB) y escribe las particiones por
paciente. Tarda 10 minutos con 24 procesos y no usa GPU. Es determinista. El 12/12/2026 se ejecutó desde cero en otra carpeta y los
18.363 archivos salieron idénticos a los usados en la tesis.

## 3. Entrenar el sistema (nivel B)

Lanza los entrenamientos dentro de `tmux`: si se corta la conexión, siguen. Todos los guiones se saltan lo que ya está hecho.

```bash
GPUS="0 1 2 3" scripts/sistema/entrenar.sh
```

| Paso | Qué entrena | Datos | Tiempo (H200) |
|---|---|---|---|
| `detectores` | Fase 1: 4 Faster R-CNN EfficientNet-B5 con pesos de Mammo-CLIP, a 1.536 px, 24 épocas | CBIS-DDSM + cajas de VinDr-Mammo, en igual proporción | 4 × 67 min |
| `reajuste` | U-Net ConvNeXt-T que reajusta las cajas de la Fase 1 (es la de la línea base) | CBIS-DDSM | 34 min |
| `pseudomascaras` | nada: SAM ViT-L dibuja una máscara dentro de cada caja de VinDr-Mammo y se aceptan 945 de 989 | VinDr-Mammo | 3 min |
| `segmentadores` | Fase 2: 4 U-Net con el codificador del detector `exp042_vd_top3_s4`, 60 épocas | CBIS-DDSM + las 945 pseudo-máscaras | 4 × 26-33 min |

La época se elige con la validación de CBIS-DDSM. Ninguna orden lee una partición de prueba.

## 4. La línea base

```bash
scripts/sistema/preparar_datos.sh base
GPUS="0 1 2 3" scripts/linea_base/entrenar.sh
```

Son 12 detectores (8 Faster R-CNN, 3 YOLOv11 y un RT-DETR), fusionados y reajustados con la misma U-Net ConvNeXt-T, que también
segmenta. Dos de los Faster R-CNN (`exp017_g2_05_5a29ab1d` y `exp022_top3_s2`) entrenaron además con cajas de VinDr-Mammo; los
otros diez detectores y la U-Net, solo con CBIS-DDSM. Son unas 18 horas de GPU.

La evaluación del sistema necesita las salidas de la línea base, porque las dos se miden sobre las mismas masas. Al repetir la
fusión solo con validación, los miembros, los pesos y las 188 predicciones salen idénticos a los congelados en octubre. Esa fusión
no lee la prueba de CBIS-DDSM: la predice `evaluar_prueba.sh prueba` (sección 7.2) con los mismos miembros, y comprueba que la
fusión repetida elige lo mismo y da las mismas predicciones de validación.

## 5. Evaluar en validación

```bash
scripts/sistema/predecir_val.sh          # detectores en las cuatro bases
scripts/sistema/e4_saml_val.sh           # sistema propuesto y línea base; escribe exp064_e4_saml
cat outputs/experiments/exp064_e4_saml/val/tabla.md outputs/experiments/exp064_e4_saml/inbreast/val/tabla.md
```

Al reentrenar con la misma semilla, las 945 pseudo-máscaras de SAM y la U-Net ConvNeXt-T (pesos e historial de entrenamiento)
salen idénticas byte a byte. Los detectores y las U-Net finales no: sus pesos cambian un poco en cada entrenamiento, y con ellos las cifras. El 12/12/2026 se volvió a
entrenar el sistema completo desde cero. Estas son sus cifras en validación:

| Modelo (validación de CBIS-DDSM) | Métrica | Tesis | Reentrenado |
|---|---|---|---|
| `exp042_vd_cut_s11` | sensibilidad media, 0,25-4 FP/img | 0,843 | 0,841 |
| `exp042_vd_cut_s12` | ídem | 0,833 | 0,839 |
| `exp042_vd_cut_s13` | ídem | 0,834 | 0,834 |
| `exp042_vd_top3_s4` | ídem | 0,821 | 0,833 |
| `saml_s1` a `saml_s4` | Dice medio de tres tamaños de ventana | 0,808-0,811 | 0,808-0,815 |
| U-Net ConvNeXt-T | Dice | 0,841 | 0,841 |

| Sistema completo (validación) | Dice, tesis | Dice, reentrenado | Ventaja sobre la línea base, tesis | Ventaja, reentrenado |
|---|---|---|---|---|
| CBIS-DDSM | 0,696 | 0,689 | +0,006 [−0,018; +0,030] | −0,002 [−0,021; +0,018] |
| TOMPEI-CMMD | 0,707 | 0,710 | +0,083 [+0,063; +0,104] | +0,086 [+0,067; +0,107] |
| CDD-CESM | 0,623 | 0,624 | +0,067 [+0,035; +0,106] | +0,068 [+0,036; +0,110] |
| INbreast | 0,839 | 0,844 | +0,034 [+0,008; +0,069] | +0,040 [+0,014; +0,075] |

El Dice es el de la detección con mayor puntuación, con cero en las masas no halladas; el umbral es el de cada base, y el intervalo, del
95 %. La «ventaja» es la fila `registrada` de `tabla.md` (línea base con el umbral de CBIS-DDSM). El documento usa la fila
`igual regla (propio)`, con el umbral de cada base para los dos sistemas: solo cambia en TOMPEI-CMMD (+0,115 en la tesis). Como la
línea base no cambia, la diferencia del reentrenamiento en esa fila es la misma que la del Dice del sistema propuesto. La línea
base no se volvió a entrenar, salvo la U-Net que reajusta sus cajas (que salió idéntica): con los detectores originales, sus cifras
salen idénticas en las cuatro bases.

Las dos tablas de arriba salen de las salidas del reentrenamiento, que se guardan en `resultados/reentrenamiento/` con su
`origen.csv` y la comparación con la tesis (`comparacion_val.md`):

```bash
python -m pseudomass.evaluacion.prueba_reentrenada comparar --rol val --b outputs/experiments/exp064_e4_saml
python scripts/documento/reunir_resultados.py --reentrenamiento outputs/experiments
```

Para obtener las cifras exactas del documento hacen falta los pesos originales, que no están en el repositorio. Su `sha256` está en
`resultados/estado/`.

## 6. Las decisiones de diseño (nivel C)

Cada justificación del documento tiene su estudio, con su palabra en un solo guion:

```bash
GPUS="0 1 2 3" scripts/estudios/ablaciones.sh <estudio>      # sin argumentos, los lista con su costo
```

Antes hacen falta los modelos finales (sección 3) y la línea base (sección 4). Primero va `detectores`, porque los demás usan sus
predicciones; y `diez` va antes de `umbral`, `sin_vindr` y `calibracion`, que parten de sus salidas.

## 7. La prueba

### 7.1 La prueba de la tesis

Se congelaron los pesos, los umbrales y la calibración de cada detector (`resultados/estado/congelado_e4*.json`, con el `sha256` de
cada archivo) y se registraron los resultados esperados ([`protocolo_prueba.md`](protocolo_prueba.md), sección 9). Después,
`scripts/sistema/apertura_prueba.sh` leyó la prueba una vez. El guion está aquí para que se vea qué se hizo, no para repetirlo: exige
un archivo de desbloqueo y se detiene si la prueba ya se ejecutó.

Para comprobar que los pesos en disco son los congelados:

```bash
source scripts/entorno.sh
$PY -m pseudomass.evaluacion.prueba_unica verificar --out $E/exp064_e4_saml --seg saml --congelado $ESTADO/congelado_e4.json
```

### 7.2 Evaluar en prueba un sistema reentrenado

Los modelos aprenden solo de las particiones de entrenamiento; la época, los umbrales y la calibración se eligen en validación. La
prueba entra al final, una vez, con todo congelado. `scripts/sistema/evaluar_prueba.sh` hace con los pesos reentrenados lo mismo
que hizo la tesis con los suyos:

```bash
scripts/sistema/evaluar_prueba.sh congelar   # después de e4_saml_val.sh
scripts/sistema/evaluar_prueba.sh ensayo     # ensayo general en validación (no lee la prueba), unos 55 min
# quien evalúa crea a mano el archivo de desbloqueo, una vez congelado y ensayado:
touch "$(python -c 'from pseudomass import rutas; print(rutas.estado())')/PRUEBA_DESBLOQUEADA"
scripts/sistema/evaluar_prueba.sh prueba     # una sola vez, unas 3 h con una GPU
```

| Paso | Qué hace |
|---|---|
| `congelar` | guarda el `sha256` de los pesos (los 4 detectores de E_4, las 4 U-Net, la U-Net que reajusta las cajas y los 12 miembros de la línea base) y de los JSON de validación con umbrales y Platt, y los parámetros y las predicciones de validación de la fusión de la línea base, en `estado/congelado_reentrenado.json`. No sobrescribe uno que ya exista |
| `ensayo` | repite las cuatro cascadas en validación con `--congelado`: los umbrales y Platt recalculados deben ser los congelados y la tabla debe salir igual (`exp064_e4_saml/ensayo/comparacion_val.md`) |
| `prueba` | sin el archivo de desbloqueo, o si `exp064_e4_saml/test` ya existe, se detiene. Comprueba el congelado; predice la prueba con la línea base (en CBIS-DDSM repite la fusión y vuelve a comprobar que elige lo mismo) y con E_4, en las cuatro bases; evalúa las cuatro cascadas con los umbrales y Platt congelados; separa las fases (`e3_dice_condicionado.py`) y escribe `test/comparacion_documento.md`, la prueba de la tesis al lado de la propia |

El código está en `src/pseudomass/evaluacion/prueba_reentrenada.py`. Como el entrenamiento no es determinista bit a bit, las cifras
de prueba de un sistema reentrenado serán cercanas a las del documento, no idénticas; en validación, el reentrenamiento del
12/12/2026 se quedó a 0,007 o menos en el Dice de cada base (sección 5). Ese reentrenamiento no se evaluó en prueba, para no volver a
abrirla después de la evaluación única de la tesis; con él sí se comprobaron `congelar`, las negativas y el `ensayo` (sección 9).

## 8. De dónde sale cada cifra

Las salidas son carpetas de `outputs/experiments/`. Su copia reducida está en `resultados/experiments/` con el mismo nombre.
La tesis en formato de biblioteca, en español (`entregables/biblioteca/`), numera igual: Tabla 1-9 = Tabla I-IX y Figura 1-7 =
Fig. 1-7. Sus cifras se comparan con las del documento en inglés con `entregables/biblioteca/verificar_cifras.py`.

| En el documento | Guion | Salida |
|---|---|---|
| Tabla I, bases (lado mayor de la imagen) | medido en las cabeceras y archivos locales; no lo comprueba el guion | `EntregableFinal/registro_cambios.md`, punto 3 |
| Tabla II, experimentos de selección | los estudios de abajo y `scripts/sistema/e4_regla.py` (regla de los cuatro detectores) | las salidas de cada estudio |
| Tabla III, calibración | `ablaciones.sh calibracion` (`scripts/estudios/calibracion.py`) | `exp072_calibracion/calibracion.json` |
| Tabla IV, detección en prueba | `scripts/sistema/apertura_prueba.sh` (validación: `e4_saml_val.sh`) | `exp064_e4_saml/{test,inbreast/test}/tabla.json` |
| Tabla V, diez frente a cuatro detectores | `scripts/sistema/{prueba_unica,inbreast_val,apertura_prueba}.sh` | `exp057_prueba_unica_saml`, `exp059_inbreast`, `exp064_e4_saml` |
| Tabla VI, Fase 2 sola (mismas cajas y caja anotada) | `scripts/documento/e3_dice_condicionado.py` | `exp064_e4_saml/dice_condicionado_test.json` |
| Tabla VII, reparto entre fases | `apertura_prueba.sh` | `exp064_e4_saml/{test,inbreast/test}/tabla.json`, `diferencias` |
| Tabla VIII, sistema completo | `apertura_prueba.sh` y `e3_dice_condicionado.py` (HD95) | los mismos archivos |
| Tabla IX, huella computacional | `scripts/documento/e3_huella.py` | `exp064_e4_saml/huella.json` |
| Tiempo del reajuste de caja (texto de la huella) | `scripts/documento/e3_huella_reajuste.py` | `exp067_n4_huella_ev10/huella.json` |
| Fig. 1 y 4-5 (`crossdataset`, `froc`, `baselines`) | `scripts/documento/e3_figuras_test.py` | desde las salidas guardadas |
| Fig. 2 (`overview`) | `scripts/documento/e3_figura_resumen.py` | |
| Fig. 3 y 6 (`workflow`, `differences`) | `scripts/documento/e3_figuras2.py` | |
| Fig. 7 (`qualitative`) | `scripts/documento/e3_figuras.py` | |
| Cajas digitales en el entrenamiento; Mammo-CLIP frente a ImageNet | `ablaciones.sh detectores` | `exp041_factores_digital/tabla.csv` |
| YOLOv11 y RT-DETR | `ablaciones.sh ultralytics` | `exp048_ultra_digital/tabla_ultra.json` |
| Igualar histogramas, FDA y AdaBN | `ablaciones.sh dominio` | `exp043_apuestas_dominio/tabla.json` |
| Cuántos detectores | `ablaciones.sh tamano` | `exp048_ultra_digital/p4_subconjuntos.json` |
| Codificador de la U-Net | `ablaciones.sh codificador` | `exp050_codificador/eval4_ev10/incertidumbre_ev4_in.json` |
| U-Net frente a UNet++ | `ablaciones.sh unetpp` | `exp005_lab_segmentacion/*/summary.json` |
| SAM y MedSAM como segmentadores | `ablaciones.sh sam` | `exp051_sam_control/sam_control.json` |
| Maestros (SAM ViT-L, SAM 2.1, MedSAM) y la elipse | `ablaciones.sh pseudomascaras` | `exp054_pseudo_sam/eval6b_ev10/evaluar_seg.json`, `eval7_ev10/incertidumbre_elipse_ev4.json` |
| Detectores de Ultralytics añadidos a los diez | `ablaciones.sh ultralytics` | `exp048_ultra_digital/conjuntos.json` |
| Tamaño de la ventana | `ablaciones.sh ventana` | `exp054_pseudo_sam/eval4_ev10/evaluar_seg.json` |
| Techo con contornos digitales reales | `ablaciones.sh techo` | `exp052_techo_digital/techo.json` |
| Validación cruzada del umbral | `ablaciones.sh umbral` | `exp068_n5_cv_regla_b/n5.json` |
| Los 74 detectores comparados en validación (Fig. 2 y 5; tesis de biblioteca, apartado de selección) | `ablaciones.sh detectores` (los 66 Faster R-CNN y los 2 entrenados solo con VinDr-Mammo que son punto de partida de 5 recetas) y `ablaciones.sh ultralytics` (los 8 de Ultralytics) | `exp041_factores_digital/tabla.csv`, `exp048_ultra_digital/tabla_ultra.json`; cada receta en [`experimentos.md`](experimentos.md) |
| Cuántos detectores, también en CDD-CESM | `ablaciones.sh tamano` | `exp048_ultra_digital/cesm/p4_subconjuntos.json` |
| Por qué cuatro U-Net: dispersión entre semillas | `e4_saml_val.sh` | `exp064_e4_saml/val/tabla.json`, clave `semillas_sam_propio` |
| Reentrenamiento desde cero (anexo) | `scripts/sistema/entrenar.sh`, `e4_saml_val.sh`, `reunir_resultados.py --reentrenamiento` | `resultados/reentrenamiento/` |
| Prueba de un sistema reentrenado | `scripts/sistema/evaluar_prueba.sh` | `exp064_e4_saml/test/comparacion_documento.md` |
| Comparaciones hechas en validación externa | `scripts/estudios/n3_inventario_comparaciones.py` | `docs/historico/n3_comparaciones_val_ext.csv` |
| Solapes entre particiones y casi duplicados | `scripts/documento/e3_auditoria_{fuga,duplicados_test}.py` | `exp064_e4_saml/auditoria_*.json` |

Las siete figuras se regeneran juntas, y el segundo argumento las compara con las del documento:

```bash
scripts/documento/figuras.sh /tmp/figuras entregables/final/latex/images
```

El PDF se compila con `entregables/final/scripts/compilar_latex_docker.sh` (Docker; el servidor no tiene LaTeX).

## 9. Qué se ha comprobado

Ejecutado el 12/12/2026 con el código de este repositorio, en una carpeta aparte y sin tocar las salidas originales:

| Parte | Resultado |
|---|---|
| Nivel A, desde un clon nuevo y un entorno recién instalado | 2.776 cifras recalculadas, ninguna distinta; 121 de 126 frases coinciden y las otras 5 son las erratas conocidas de la versión 3 |
| Nivel A sobre el documento final (13/12) | 2.776 cifras, ninguna distinta; 156 de 156 frases y filas coinciden |
| Métodos descartados pasados al paquete actual (`src/pseudomass/descartados/`, 13/12) | los 26 módulos importan y cada nombre que importan existe; sus 35 pruebas pasan |
| Tiempo del reajuste de caja, con el guion pasado al paquete actual (`e3_huella_reajuste.py`, 13/12) | corre de principio a fin; con el servidor cargado midió 0,75 s por mamografía, 0,07 s de ellos de red, frente a los 0,98 s y 0,05 s guardados (es una medida de tiempo: depende de la carga) |
| Preparación de datos, desde las bases originales | 18.363 archivos idénticos |
| Las siete figuras del documento | idénticas píxel a píxel |
| Figuras del documento final (13/12) | `workflow`, `overview`, `froc_test` y `crossdataset_test` cambian solo en los rótulos corregidos; `differences` y `baselines_test`, idénticas |
| PDF de la versión 3, compilado desde el clon | 16 páginas, sin errores |
| PDF del documento final | 18 páginas, sin errores ni referencias sin resolver |
| Fusión de la línea base, en validación | 188 predicciones idénticas |
| Estudio `umbral`, completo | archivos idénticos |
| Estudio `codificador`, evaluación con los pesos de la tesis | Dice de cada masa idéntico en las tres bases |
| Estudio `detectores`, sin repetir los entrenamientos | tabla de los 66 detectores idéntica |
| Estudio `diez`, completo | `exp057` y `exp059` en validación: tablas idénticas |
| Estudio `ultralytics`, sin repetir los entrenamientos | `tabla_ultra.json` idéntico |
| Estudio `calibracion`, desde las salidas regeneradas | `calibracion.json` idéntico |
| Los demás estudios (`tamano`, `dominio`, `codificador`, `sam`, `pseudomascaras`, `ventana`, `techo`, `sin_vindr`, `unetpp`), con copias de los pesos (13-14/12) | todos terminan bien. Idénticos: `p4_subconjuntos.json` (CBIS-DDSM, TOMPEI-CMMD y CDD-CESM), `conjuntos.json`, `apuestas_dominio`, `codificador`, `sam_control.json`, `pseudo_sam.json`, la elipse, `techo.json`, `n5.json` y los `summary.json` de `exp005`. En `eval4_ev10` y `eval6b_ev10`, las 315 y 711 cifras de los modelos comunes son idénticas; los archivos difieren en campos nuevos (`detector`, `rol`, `congelado`), en un campo `umbral` antiguo y, en `eval4_ev10`, en 15 modelos de otro experimento que guardaba la copia de la tesis. `n7.json` (sin VinDr-Mammo, no citado en el documento) cambia en la quinta cifra decimal en CDD-CESM. `conjuntos_v10.json` y `exp005/summary.csv` no se regeneran: solo los usa `docs/resultados_tesis.md` |
| Pesos congelados del sistema | los `sha256` coinciden |
| Reentrenar desde cero el sistema: 4 detectores, 945 pseudo-máscaras, 4 U-Net y la U-Net ConvNeXt-T | pseudo-máscaras idénticas; el Dice en validación cambia entre −0,007 y +0,005 (sección 5) |
| Línea base con sus detectores originales, en validación | cifras idénticas en las cuatro bases |
| `evaluar_prueba.sh` sobre el reentrenamiento del 12/12 (14/12, con `estado` vacío) | `congelar`: 33 archivos, todos del reentrenamiento; `verificar` coincide; un segundo `congelar` se niega (código 5) y `prueba` sin desbloqueo también (código 2); `ensayo`: las ocho corridas dicen `ENSAYO congelado COINCIDE` y la tabla sale idéntica a la de validación (`resultados/reentrenamiento/experiments/exp064_e4_saml/ensayo/comparacion_val.md`), 56 min. La orden `prueba` no se ejecutó |
| `ablaciones.sh ultralytics`, con la orden que faltaba para `conjuntos.json` (14/12) | `conjuntos.json` idéntico |

## Más detalle

[`historico/reproducir_noviembre.md`](historico/reproducir_noviembre.md) guarda el registro original, con los nombres de paquete
anteriores, la fecha y la GPU de cada entrenamiento, y los pasos que no quedaron registrados.
