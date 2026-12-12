# Cómo reproducir el sistema candidato y el campeón

Escrito el 16/11/2026 (tarea P8), con el repositorio en `7f3660a` (rama `autonomo`). Cada orden sale de un guion o de un módulo que existe en el
repositorio, de los logs de `outputs/experiments/` o de las notas del diario; lo que no se pudo determinar está en la sección 10 y no se inventa.
Los tiempos llevan su origen; si no hay dato, dice "sin registro".

**Sistemas**
- **Candidato**: detector **E_V10** (10 Faster R-CNN EfficientNet-B5 con codificador Mammo-CLIP, entrenados con CBIS-DDSM, que es película
  digitalizada, más las cajas digitales de VinDr-Mammo; el codificador EfficientNet-B5 viene de Mammo-CLIP, preentrenado con mamografías e informes de UPMC (base interna; modalidad no indicada), así que "película" describe solo los datos de ajuste; fusión con Platt por miembro, WBF y reajuste de la caja con la máscara) más el
  segmentador **`c_saml`** (conjunto de 4 U-Net EfficientNet-B5 entrenadas con las pseudo-máscaras que SAM ViT-L dibuja dentro de las cajas de VinDr).
- **Campeón** (`estado/campeon.json`, 26/10): 12 detectores (8 Faster R-CNN Mammo-CLIP, de ellos `exp017_g2_05` y `exp022_top3_s2` con cajas de VinDr en el entrenamiento y los otros 6 solo con CBIS; 2 YOLOv11-L, YOLOv11-X, RT-DETR-X solo con CBIS), Platt, WBF, caja
  reajustada, y U-Net ConvNeXt-T (`exp005 r1_enc_convnext_t`).

**Regla que condiciona todo el documento.** La prueba oficial de CBIS-DDSM y las pruebas externas (`test`, `test_ext`) están bloqueadas
(`REGLAS.md`, reglas 1 y 2). Ninguna orden de este documento las lee. Hay pasos del campeón y de dos detectores que, ejecutados tal cual, **sí** leen la
prueba de CBIS; están marcados con "LEE LA PRUEBA" y se dice cómo evitarlo o por qué no se repiten.

## 1. Entorno

| Elemento | Valor | Origen |
|---|---|---|
| Servidor | 8 × NVIDIA H200 (143.771 MiB cada una), driver 580.178.04, CUDA del driver 13.0; 224 CPU (Xeon Platinum 8480C), 2 TiB de RAM; **compartido** | `nvidia-smi`, `nproc`, `free -g` del 16/11 |
| Python | 3.12.3 (los dos entornos) | `.venv/bin/python -V` |
| `.venv` (entrenamiento, evaluación, tablas) | `/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/.venv` | |
| `.venv-yolo` (SAM, YOLO, RT-DETR; trae Ultralytics) | `/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/.venv-yolo` | |
| torch / torchvision / CUDA de torch | 2.6.0+cu124 / 0.21.0+cu124 / 12.4 (cuDNN 9.1.0.70 en `.venv`, 90100 según torch) | `pip freeze` de ambos |
| Paquetes clave en `.venv` | numpy 2.5.2, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, scikit-image 0.26.0, segmentation_models_pytorch 0.5.0, timm 1.0.30, albumentations 2.0.8, opencv-python-headless 5.0.0.93, pydicom 3.0.2, pillow 12.3.0, matplotlib 3.11.2, PyYAML 6.0.3, pytest 9.1.1 | `pip freeze` |
| Paquetes clave en `.venv-yolo` | los mismos de torch, numpy, pandas, scipy, smp y timm, más ultralytics 8.4.184 (y ultralytics-thop 2.2.3) | `pip freeze` |

La lista completa de `pip freeze` de ambos entornos está en el apéndice.

**Crear los entornos** (instalado así el 11/10/2026, `docs/historico/entorno.md`; el `.venv-yolo` se creó el 22/10 a las 13:05 con la orden de la última tanda de este bloque,
recuperada de la transcripción de la sesión; el criterio de versiones es el apéndice):

```bash
B=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction
python3 -m venv $B/.venv
$B/.venv/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
$B/.venv/bin/pip install -e "$B[dev,seg]"        # `massfeat` en modo editable; apunta al código de master
$B/.venv/bin/pip install albumentations                   # no está en pyproject.toml. Reconstruida de `.venv/lib/python3.12/site-packages/albumentations-2.0.8.dist-info/REQUESTED` (instalación pedida
                                                          # a mano, 11/10 18:59:30, junto con smp); `huggingface_hub` NO se pidió: llega como dependencia de smp y timm (su dist-info no tiene REQUESTED)

# .venv-yolo (22/10/2026 13:05:50 y 13:07:32; orden literal de la sesión 9b7ab1b4, ver nota). Comparte los paquetes de .venv mediante un .pth y añade Ultralytics
python3 -m venv $B/.venv-yolo
SP=$($B/.venv/bin/python -c "import site;print(site.getsitepackages()[0])")
PTH=$($B/.venv-yolo/bin/python -c "import site;print(site.getsitepackages()[0])")/base_venv.pth
echo "import site; site.addsitedir('$SP')" > $PTH
$B/.venv-yolo/bin/pip install -q ultralytics==8.4.184
```

Nota sobre el `.venv-yolo`: a las 13:05:50 la orden escribió el `.pth` con la ruta pelada del `.venv`; a las 13:07:32 se reescribió con `site.addsitedir(...)`
(es la forma que queda en disco, `base_venv.pth` con marca 13:07:35). Ambas órdenes están en la transcripción `~/.claude/projects/-home-pdjarrin-ProyectoIntegrador/9b7ab1b4-ed2b-4de3-bf31-462d6481ca88.jsonl`.

Para repetir las versiones exactas, instala desde el apéndice (quitando la línea `-e ...` y las dos líneas de torch, que llevan el sufijo `+cu124` y
salen del índice de PyTorch).

**Variables de todas las órdenes siguientes**

```bash
B=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction
REPO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo
E=$B/outputs/experiments
PY=$B/.venv/bin/python
PYY=$B/.venv-yolo/bin/python
export PYTHONPATH=$REPO/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src
cd $REPO
```

`PYTHONPATH` debe ir en este orden: el `massfeat` instalado en modo editable apunta al código de `master` (que **no** tiene
`massfeat.autonomo`). El segundo directorio es el paquete `detmax` del campeón. `scripts/prueba_unica.sh` ya lo exporta.

**Aviso (18/11, `scripts/p9_figuras.py`, commit `4782614`): usa rutas absolutas.** El segundo directorio del `PYTHONPATH` debe ser la ruta
absoluta de `TESIS/DETECTOR/src`; con una ruta relativa falta `detmax` y la importación falla.

**Nota de determinismo (18/11, comprobada con `scripts/p9_figuras.py`, commit `4782614`).** `C.reajustar` (bf16, TTA, lotes de 32) es
determinista **si la composición de los lotes es la misma**. Si el reajuste se hace con otros lotes (por ejemplo, de 16 en CBIS val, o pasando
solo un subconjunto de imágenes), la caja se mueve fracciones de píxel por el redondeo de bf16 y cambian 19 de 436 cajas. Eso mueve 7 de 202
masas, hasta 0,011 de Dice en una de ellas, y la media por masa cambia en −1e-5 (0,68840 → 0,68839). Consecuencia: **para reproducir las cifras
a 4 decimales hay que reajustar la base completa con lote 32**, como hace `evaluar_seg`.

**Rutas de datos y salidas**: `configs/paths.yaml` está en `.gitignore`. En un clon nuevo hay que crearlo:

```bash
cat > $REPO/configs/paths.yaml <<'EOF'
data_root: /home/pdjarrin/Datasets
datasets:
  cbis_ddsm: CBIS-DDSM
  cbis_ddsm_patches: derived/cbis_ddsm_patches_768_c3
  vindr_mammo: physionet.org/files/vindr-mammo/1.0.0
  vindr_detection_1280: derived/vindr_detection_1280
  cbis_detection_1536: derived/cbis_detection_1536
  cbis_detection_2048: derived/cbis_detection_2048
outputs: /home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs
EOF
```

Muchos módulos de `massfeat/autonomo` llevan además rutas absolutas fijas (`/home/pdjarrin/Datasets/...`, `.../estado/...`,
`.../exp054_pseudo_sam`). Este documento es para esta máquina.

**Ruido de ddtrace**: los Python del servidor imprimen en stderr errores de `ddtrace`/`symbol-database` (`PermissionError: /tmp/1-symdb-pids`). No
afectan al resultado. Redirige stderr a un archivo (`2> x.err`) y usa siempre estos `.venv`, no el `python3` del sistema.

**GPU**: se usan solo las GPU 0-3 (`REGLAS.md`, regla 8). Antes: `nvidia-smi --query-gpu=index,memory.free --format=csv`. Todo lo que dure más de 10 minutos
va en tmux (`tmux new-session -d -s <nombre> "<orden>"`), con `orden && echo TERMINADO_OK || echo FALLO` al final del log.

**Pruebas unitarias en limpio** (resultado del 16/11 en la sección 8):

```bash
cd <worktree limpio> && PYTHONPATH=$PWD/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src $PY -m pytest -q tests -p no:cacheprovider
```

## 2. Datos

Todo vive en `/home/pdjarrin/Datasets` (nunca en un repositorio). Las particiones por paciente son deterministas (semillas fijas en el código) y no se
descargan: se recalculan.

| Base | Origen | Ruta | Cómo se construye lo derivado |
|---|---|---|---|
| CBIS-DDSM (masas) | TCIA, API pública NBIA | `CBIS-DDSM/` | `$PY -m massfeat.cli download cbis_ddsm` (77 GB; "unos 20 minutos", `docs/datasets.md`) |
| Índice y parches 768 px de CBIS | derivado | `derived/cbis_ddsm_patches_768_c3/` | `$PY -m massfeat.cli seg-prepare` (índice `index.csv` y parches `_patches.csv`; 1.696 masas) |
| Partición de CBIS (`split.csv`: train / val / test; val = 15 % del entrenamiento oficial agrupado por paciente, semilla 20260922) | derivado | `$E/exp002_segmentacion_roi_cbis/split.csv` | la escribe `massfeat.detection.segmentation.run_experiment` (`seg-train`) **antes** de entrenar; esa orden entrena después 4 U-Net y evalúa `test` (LEE LA PRUEBA). No se vuelve a ejecutar: el archivo ya existe y todos los YAML lo leen con `split_from: exp002_segmentacion_roi_cbis` |
| CBIS completo a 1.536 px para los detectores | derivado | `derived/cbis_detection_1536/` (1.592 imágenes: 1.043 train, 188 val, 361 test; 1.696 masas) | `$PY -m massfeat.cli cascade-prepare configs/experiments/exp009_cascada_cbis.yaml --workers 24` (el caché guarda también las imágenes de `test`; las guardas de rol impiden leerlas, ver `roles.py`) |
| VinDr-Mammo (cajas, digital) | PhysioNet vía copia en AWS S3 (la descarga directa daba 16 KB/s; procedimiento en `avances.md`, 11/10/2026) | `physionet.org/files/vindr-mammo/1.0.0/` | `$PY -m massfeat.cli det-prepare configs/experiments/exp003_detector_vindr.yaml --workers 24` crea `derived/vindr_detection_1280/` (6.394 imágenes, 1.113 con masa). Solo entran `train` y `val` en E_V10; `test` de VinDr está reservado (regla 1b) |
| TOMPEI-CMMD (máscaras de CMMD, solo MLO) | imágenes CMMD de TCIA (`Datasets/CMMD/_tools/download_cmmd.sh`, API NBIA); máscaras: TOMPEI-CMMD v01 (`TOMPEI-CMMD_v01_20250123.zip` descomprimido en `TOMPEI-CMMD/masks_json/`) | `CMMD/`, `TOMPEI-CMMD/` | `$PY -m massfeat.autonomo.externas.tompei_cmmd --workers 24` crea `derived/tompei_cmmd_1536/` (caché a 1.536 px, `index.csv`, partición 30 % `val_ext` / 70 % `test_ext` por paciente, semilla 20261111) |
| CDD-CESM (baja energía) | TCIA por Aspera (`Datasets/CDD-CESM/raw/`, 2.006 JPG; sumas `CDD-CESM.sums` sin comprobar, diario 13/11) y CSV/XLSX de anotaciones | `CDD-CESM/` | `$PY -m massfeat.autonomo.externas.cdd_cesm preparar` crea `derived/cdd_cesm_1536/` (129 imágenes de masa y 323 normales; partición por paciente 30/70, semilla 20261113; 121 imágenes y 42 masas en `val_ext`) |
| Parches HD de CBIS (1.536 px, 4,5× la máscara) para el segmentador | derivado | `derived/cbis_ddsm_patches_1536_c45/` (1.318 parches, solo train y val) | `$PY -m massfeat.autonomo.entrenar_seg --preparar-hd` (solo lee las filas `train` y `val` de la partición) |
| Parches de VinDr (989 cajas de masa de `training`, ventana 1.536 px con 4,5× el lado de la caja) | derivado | `derived/vindr_parches_1536_c45/parches.npz` | `$PY -m massfeat.autonomo.entrenar_caja preparar --maestro $E/exp034_seg_escala_hd/eschd_s1/best.pt --gpu 0` (crea `parches.npz`; `pseudo.npz` de esa orden no lo usa A16) |
| Pesos de Mammo-CLIP | `shawn24/Mammo-CLIP` en Hugging Face (CC BY-NC-SA 4.0, solo investigación) | `weights/mammo_clip/b5-model-best-epoch-7_image_encoder.pt` (variable `MAMMO_CLIP_DIR` para cambiar la carpeta) | descarga y extracción del codificador: bloque de órdenes bajo esta tabla (20/10 22:49-22:51, 35 s de descarga); el código solo lee ese archivo |
| Pesos de SAM ViT-L | Ultralytics (`sam_l.pt`, Kirillov et al., ICCV 2023) | `weights/sam/sam_l.pt` | `curl` de la versión 8.3.0 de `ultralytics/assets` (bloque bajo esta tabla; 14/11 08:10:45-08:11:33); ruta fija en `sam_control.MODELOS` |

Para el campeón además: `Datasets/derived/cbis_yolo_1536/` (`detmax.data`, ver sección 7).

**Órdenes de los pesos** (literales de las transcripciones de las sesiones, no de un guion: Mammo-CLIP en `~/.claude/projects/-home-pdjarrin-ProyectoIntegrador/af7a6f3b-3191-4020-b029-8e1faca8ba04.jsonl`,
20/10 22:49:50 y 22:50:55; `sam_l.pt` en `~/.claude/projects/-home-pdjarrin-ProyectoIntegrador-TESIS-AUTONOMO-repo/576ffa2b-e9a9-4878-9f61-f1b2ea34589e.jsonl`, 14/11 08:10:45). 

```bash
W=/home/pdjarrin/Datasets/weights
# Mammo-CLIP (Hugging Face, CC BY-NC-SA 4.0): descarga de los dos checkpoints preentrenados (B5 y B2) y extracción de su codificador de imagen
mkdir -p $W/mammo_clip && cd $W/mammo_clip && $B/.venv/bin/python -c "
from huggingface_hub import hf_hub_download
for f in ['LICENSE.txt','README.md','config.json','Pre-trained-checkpoints/b5-model-best-epoch-7.tar','Pre-trained-checkpoints/b2-model-best-epoch-10.tar']:
    print(hf_hub_download('shawn24/Mammo-CLIP', f, local_dir='.'))
"
cd $B && .venv/bin/pip install -q omegaconf; .venv/bin/python - <<'EOF'      # el pickle solo referencia clases de torch y omegaconf; se carga con weights_only
import torch, typing, collections
from omegaconf.listconfig import ListConfig
from omegaconf.dictconfig import DictConfig
from omegaconf.nodes import AnyNode
from omegaconf.base import ContainerMetadata, Metadata
torch.serialization.add_safe_globals([ListConfig, DictConfig, AnyNode, ContainerMetadata, Metadata, typing.Any, collections.defaultdict, dict, list, int])
for name in ("b5-model-best-epoch-7","b2-model-best-epoch-10"):
    ck=torch.load(f'/home/pdjarrin/Datasets/weights/mammo_clip/Pre-trained-checkpoints/{name}.tar',map_location='cpu',weights_only=True)
    sd=ck['model']
    enc={k[len('image_encoder.'):]:v for k,v in sd.items() if k.startswith('image_encoder.')}
    torch.save({"state_dict": enc, "source": f"shawn24/Mammo-CLIP {name}", "license": "CC BY-NC-SA 4.0"}, f'/home/pdjarrin/Datasets/weights/mammo_clip/{name}_image_encoder.pt')
EOF
# SAM ViT-L y SAM 2.1-L de Ultralytics (en paralelo)
cd $W/sam && (curl -sL -o sam2.1_l.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_l.pt & curl -sL -o sam_l.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/sam_l.pt & wait)
```

(El script de extracción de la sesión también imprimía las claves del checkpoint y la configuración; aquí se omitió esa parte. El `.pt` resultante lo lee `massfeat` con `weights_only`.)

## 3. Los 10 detectores de E_V10

Los 10 son `fasterrcnn_efficientnet_b5` con `weights: mammo_clip_b5`, entrada de 1.536 px, 24 épocas, lote 2 con acumulación 2, EMA 0,998, 200 pasos de
calentamiento. Difieren en la receta de la búsqueda genética (exp017), la semilla y la mezcla de VinDr (`extra_train: vindr_detection_1280`, roles
`train` y `val`, `transform: none`). Todos los pesos y YAML están congelados con su `sha256` en `estado/congelado.json`.

| Detector | YAML | Semilla | lr | ratio VinDr | Cutout | Min. de entrenamiento | GPU | Época (s) |
|---|---|---|---|---|---|---|---|---|
| `exp017_g2_05_5a29ab1d` | `$B/configs/experiments/exp017_busqueda/` | 20260922 | 0,005 | 1,0 | 0 | 103,7 | 1 | media 258 (162-341) |
| `exp017_g3_07_db1f1c00` | `$B/configs/experiments/exp017_busqueda/` | 20260922 | 0,01 | 2,0 | 0 | 207,9 | 3 | media 519 (246-1.877) |
| `exp022_top3_s2` | `$B/configs/experiments/exp022_final/` | 2 | 0,005 | 1,0 | 0 | 134,9 | 3 | media 336 |
| `exp022_top3_s3` | `$B/configs/experiments/exp022_final/` | 3 | 0,005 | 1,0 | 0 | 134,4 | 3 | media 335 |
| `exp042_vd_cut_s11` | `$REPO/configs/experiments/exp042_det_digital/` | 11 | 0,01 | 1,0 | 0,1 | 66,7 | 0 | media 166 |
| `exp042_vd_cut_s12` | ídem | 12 | 0,01 | 1,0 | 0,1 | 66,0 | 1 | media 164 |
| `exp042_vd_cut_s13` | ídem | 13 | 0,01 | 1,0 | 0,1 | 66,2 | 3 | media 164 |
| `exp042_vd_top3_s4` | ídem | 4 | 0,005 | 1,0 | 0 | 67,5 | 0 | media 168 |
| `exp042_vd_top3_s5` | ídem | 5 | 0,005 | 1,0 | 0 | 67,1 | 1 | media 167 |
| `exp042_vd_top3_s6` | ídem | 6 | 0,005 | 1,0 | 0 | 67,3 | 3 | media 167 |

Origen de los tiempos y la GPU: `train_minutes` y `peak_gpu_mib` de `$E/<nombre>/faster_rcnn_r50_fpn/summary.json`, `epoch_seconds` de `history.csv` (24 filas
por detector), y la GPU de `exp017_busqueda_driver.log` (exp017), `exp022_final_driver.log` (exp022) y del diario del 13/11 (exp042: sesiones tmux
`exp042_0/1/2` en las GPU 0, 1 y 3, cada una con un `cut` y luego un `top3`). El pico de memoria fue de 12.861 MiB como máximo en los 10. Las épocas
de exp017 y exp022 duran más que las de exp042 (165 s) porque compartían GPU con otras corridas; `exp017_g3_07` llegó a 1.877 s por época. Los 165 s
de exp042 son lo representativo de una GPU con un solo trabajo suyo.

El nombre del YAML (`name:`) decide la carpeta de salida (`$E/<name>/faster_rcnn_r50_fpn/`). **Para no sobrescribir los pesos congelados, reentrena con otro
`name`**:

```bash
mkdir -p $E/repro_cfg
for n in exp017_g2_05_5a29ab1d exp017_g3_07_db1f1c00; do
  sed -e "s/^name: .*/name: ${n}_repro/" $B/configs/experiments/exp017_busqueda/$n.yaml > $E/repro_cfg/${n}_repro.yaml
done
for n in exp022_top3_s2 exp022_top3_s3; do   # skip_test: false en el original: LEE LA PRUEBA de CBIS al final; aquí se apaga
  sed -e "s/^name: .*/name: ${n}_repro/" -e "s/skip_test: false/skip_test: true/" $B/configs/experiments/exp022_final/$n.yaml > $E/repro_cfg/${n}_repro.yaml
done
for n in exp042_vd_cut_s11 exp042_vd_cut_s12 exp042_vd_cut_s13 exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6; do
  sed -e "s/^name: .*/name: ${n}_repro/" $REPO/configs/experiments/exp042_det_digital/$n.yaml > $E/repro_cfg/${n}_repro.yaml
done

# un detector (G = GPU libre entre 0 y 3); la orden es la que usa massfeat.detection.search.Runner
tmux new-session -d -s det_exp042_vd_top3_s4 "cd $REPO && CUDA_VISIBLE_DEVICES=G PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 \
  $PY -m massfeat.cli det-train $E/repro_cfg/exp042_vd_top3_s4_repro.yaml --label exp042_vd_top3_s4_repro \
  > $E/exp042_vd_top3_s4_repro_train.log 2>&1 && echo TERMINADO_OK >> $E/exp042_vd_top3_s4_repro_train.log || echo FALLO >> $E/exp042_vd_top3_s4_repro_train.log"
```

`det-train` reanuda desde `last.pt` si se interrumpe (comentario de `search.py`); con `skip_test: true` termina sin tocar la prueba (`detector.py`, línea 686). Salida:
`best.pt` (mejor época por sensibilidad en CBIS val), `last.pt`, `history.csv`, `summary.json`.

**Avisos honestos**
- Los pesos congelados salieron de las corridas originales. No hay registro de haber reentrenado un detector y comparado con su `best.pt`; no se afirma que
  un reentrenamiento dé pesos idénticos bit a bit (GPU no determinista), solo que receta, semilla y datos son los mismos. Para el sistema
  congelado, verifica los `sha256`, no los reentrenes.
- El YAML original de `exp022_top3_s2` y `exp022_top3_s3` tiene `skip_test: false`: al terminar su entrenamiento (octubre, antes del bloqueo) midieron CBIS `test`
  y quedó escrito en su `summary.json` (sensibilidad por centro 0,7894 y 0,7905). No consta que se usaran para elegir nada (la elección de E_V10 se documenta sobre CBIS val y TOMPEI val_ext),
  pero es un hecho que conviene declarar. La receta de arriba lo apaga.
- La orden de lanzamiento de exp042 no se guardó como script, pero **sí quedó el literal** en la transcripción de la sesión que lo lanzó
  (`~/.claude/projects/-home-pdjarrin-ProyectoIntegrador-TESIS-AUTONOMO-repo/a1805352-ea55-489a-aa0e-4846fb78da37.jsonl`, 13/11 08:39:58). Era un bucle de tres sesiones tmux, cada una con un `cut` y luego un `top3` en la misma GPU,
  sin `PYTORCH_CUDA_ALLOC_CONF`, `OMP_NUM_THREADS` ni `--label` (la orden de arriba, la de `search.Runner`, que lanzó exp017 y exp022, los añade; son opciones de memoria y de hilos, no de la receta). La sesión de la GPU 3 esperaba a que terminara la sesión tmux `exp041_conj`:

```bash
E=$B/outputs/experiments
i=0; for g in 0 1 3; do a=$((11+i)); b=$((4+i)); pre=""; [ $g -eq 3 ] && pre="while tmux has-session -t exp041_conj 2>/dev/null; do sleep 30; done; "
  tmux new-session -d -s exp042_$i "${pre}export PYTHONPATH=$PWD/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src; export CUDA_VISIBLE_DEVICES=$g; cd $PWD; \
    for n in exp042_vd_cut_s$a exp042_vd_top3_s$b; do /home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/.venv/bin/python -m massfeat.cli det-train \
      configs/experiments/exp042_det_digital/\$n.yaml > $E/\${n}_train.log 2>&1; done"
  i=$((i+1)); done
```
  (se ejecutaba desde `$REPO`; los `.yaml` de exp042 los escribió un guion de Python en esa misma orden, a partir del YAML de `exp022_top3_s2`, con `skip_test: true`, y quedaron versionados en
  `configs/experiments/exp042_det_digital/`, commit `f492400`.)

## 4. Pseudo-máscaras de SAM ViT-L y segmentador `c_saml`

Receta A16 (diario del 14/11, `lanzar5.sh` en `$E/exp054_pseudo_sam/`): la caja anotada de cada masa de VinDr es la indicación para SAM ViT-L; la máscara
se recorta a la caja, se queda la componente mayor y se rellenan huecos; se descartan las que llenan menos del 35 % de la caja (945 de 989 aceptadas). Con esos
parches digitales y las máscaras de CBIS se entrenan 4 U-Net EfficientNet-B5.

```bash
X=$E/exp054_pseudo_sam                      # NO escribir aquí al reproducir: usa otra carpeta, p. ej. X=$E/exp0NN_repro_saml
mkdir -p $X

# 4.1 pseudo-máscaras (entorno .venv-yolo: Ultralytics trae SAM). Escribe $X/saml/{extra_sam.npz, extra_elipse.npz, pseudo_sam.json, ejemplos.png}
$PYY -m massfeat.autonomo.pseudo_sam --out $X/saml --modelo sam_l --gpu G 2> $X/saml_pseudo.err

# 4.2 segmentadores, 4 semillas (la receta de lanzar5.sh; --epochs 60). Escribe $X/saml_s{1..4}/{best.pt, history.csv, summary.json}
for s in 1 2 3 4; do
  $PY -m massfeat.autonomo.entrenar_seg --nombre saml_s$s --aug escala --semilla $s --gpu G --epochs 60 \
    --fuente hd --encoder efficientnet-b5 \
    --pesos detector:$E/exp042_vd_top3_s4/faster_rcnn_r50_fpn/best.pt --congelar 4 \
    --extra $X/saml/extra_sam.npz --out $X 2>> $X/saml_s$s.err
done
```

Qué hace cada opción: `--fuente hd` usa los parches de 1.536 px; `--aug escala` recorta `512·k` px con `k` log-uniforme en [0,72; 1,39] y reescala; `--pesos detector:...` inicializa el
codificador con el de un Faster R-CNN de E_V10 (`exp042_vd_top3_s4`, A13); `--congelar 4` congela las 4 primeras etapas del codificador; `--extra` añade los
parches digitales con pseudo-máscara. La época se elige con el Dice de validación de CBIS a `k` = 0,8 / 1 / 1,25; el entrenamiento **no lee** la prueba
(`entrenar_seg` descarta las filas `test` antes de leer parches; `summary.json` dice `"prueba": "no leida"`).

El conjunto `c_saml` es el promedio de probabilidades de `saml_s1..s4` (lo arma `evaluar_seg --conjuntos c_saml=saml_s1,...` dentro de `prueba_unica.sh`).
Ablación con SAM 2.1: igual, con `--modelo sam21_l` (el nombre de las corridas es `sam_s1..s4`; `sam21_l` es la clave de `sam_control.MODELOS`).

| Paso | Tiempo | GPU | Origen |
|---|---|---|---|
| 4.1 generar pseudo-máscaras de SAM ViT-L (989 cajas) | ≤ 10 min (cota: `eval5.log` terminó a las 22:30:31 del 14/11, `extra_sam.npz` a las 22:37:49 y `pseudo_sam.json` a las 22:40:17); tiempo exacto: sin registro | 1 (sesión tmux `exp054_r`, diario 14/11) | marcas de tiempo de los archivos |
| 4.2 `saml_s1` / `s2` / `s3` / `s4` | 26,2 / 26,0 / 28,8 / 32,8 min (60 épocas, 2.061 parches de entrenamiento y 202 de validación; mejor época 30 / 15 / 24 / 13) | GPU 1, 3 y 0 con tres trabajos a la vez (diario 14/11) | `summary.json` → `minutos` de cada `saml_s*` |
| (una vez) maestro de los parches de VinDr, `eschd_s1` | 13,4 min (15:02 → `summary.json` 15:17:33 del 12/11) | GPU 1 (tmux `exp034b`, `--gpu 1`) | `$E/exp034_seg_escala_hd/eschd_s1/summary.json`; orden en la transcripción `548fea94` (ver abajo) |

La orden de `eschd_s1` (maestro de `entrenar_caja preparar`) y de `entrenar_seg --preparar-hd` **sí quedó** en la transcripción de la sesión del 12/11
(`~/.claude/projects/-home-pdjarrin-ProyectoIntegrador-TESIS-AUTONOMO-repo/548fea94-adaf-4958-9850-8c48ba40cc52.jsonl`); se lanzaron desde `$REPO` con `PYTHONPATH=$REPO/src:.../TESIS/DETECTOR/src`:

```bash
# 12/11 15:00:52, tmux `prephd`: parches HD de CBIS (35 s)
$PY -m massfeat.autonomo.entrenar_seg --preparar-hd 2>&1 | grep -v Warning | tee $E/exp033_seg_escala/preparar_hd.log
# 12/11 15:02, tmux `exp034b` (GPU 1): maestro eschd_s1 (y eschd_s2 después); X=$E/exp034_seg_escala_hd; 13,4 min cada uno
for s in 1 2; do $PY -m massfeat.autonomo.entrenar_seg --nombre eschd_s$s --aug escala --fuente hd --semilla $s --gpu 1 --out $X 2>&1 | grep -v Warning | tee -a $X/eschd.log; done
# 12/11 15:03:14 (maestro esc_s1, GPU 2; parches.npz e index.csv a los 30 s, termina a los 96 s, log 15:04:50) y 15:19:41 (eschd_s1, GPU 2; reescribe pseudo.npz y preparar.json, 63 s)
$PY -m massfeat.autonomo.entrenar_caja preparar --maestro $E/exp034_seg_escala_hd/eschd_s1/best.pt --gpu 2 2>&1 | grep -v Warning | tee $E/exp036_caja_digital/preparar.log
```

`--epochs` no se pasó: el valor por defecto de `entrenar_seg` son 60 épocas (lo confirma el `summary.json` de `eschd_s1`). Por las marcas de tiempo, el `parches.npz` actual lo escribió la primera de las dos
corridas de `entrenar_caja preparar` (15:03:44, con el maestro `esc_s1` de exp033); la segunda solo reescribió `pseudo.npz` y `preparar.json` (15:20:44). A16 usa los parches, no `pseudo.npz`.

## 5. Predicciones de validación

`scripts/prueba_unica.sh val` **no predice**: lee predicciones que ya están en disco, en rutas fijas del guion. Para tenerlas desde cero:

```bash
DET=$E/exp048_ultra_digital      # DET, CESM y X están fijos en prueba_unica.sh
CESM=$E/exp047_cdd_cesm
MIEMBROS="exp017_g2_05_5a29ab1d exp017_g3_07_db1f1c00 exp022_top3_s2 exp022_top3_s3 exp042_vd_cut_s11 exp042_vd_cut_s12 exp042_vd_cut_s13 exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6"

# E_V10 en CBIS val y TOMPEI val_ext (original + espejo). Escribe $DET/pred/<miembro>.npz
$PY -m massfeat.autonomo.factores_digital predecir --rol val --out $DET --gpu G --miembros $MIEMBROS 2> $DET/predecir.err
# E_V10 en CDD-CESM val_ext. Escribe $DET/cesm/pred/<miembro>.npz (usa los `val` de $E/exp041_factores_digital/pred para el Platt)
$PY -m massfeat.autonomo.externas.cdd_cesm predecir --rol val --out $DET/cesm --gpu G --detectores $MIEMBROS 2> $DET/cesm/predecir.err
# campeón en TOMPEI val_ext (escribe $E/exp028_tompei_campeon/pred_val_ext.npz) y en CDD-CESM val_ext ($CESM/pred_val_ext.npz)
$PY -m massfeat.autonomo.externas.evaluar_campeon --gpu G 2> $E/exp028_tompei_campeon/evaluar.err
$PY -m massfeat.autonomo.externas.cdd_cesm predecir --out $CESM --gpu G 2> $CESM/predecir.err
```

En el disco actual todo esto existe: las predicciones de los 10 detectores en `$E/exp041_factores_digital/pred/` (66 detectores en total). Los archivos de E_V10 en `$DET/pred/` tienen marcas de tiempo idénticas (13/11 20:09:43), es decir, son copias de esos. Con `--rol val` las guardas rechazan cualquier fila
`test` o `test_ext`. Cada orden crea la carpeta `pred` y se salta los `.npz` que ya existen; para recalcular, usa un `--out` nuevo (y ajusta `DET` en una copia del guion).

| Paso | Tiempo | Origen |
|---|---|---|
| E_V10, CBIS val + TOMPEI val_ext (2 vistas), por detector | 31 a 47 s (`exp017_g2_05` 41, `exp017_g3_07` 33, `exp022_top3_s2` 31, `exp022_top3_s3` 31, los seis `exp042` 41-47) | `$E/exp041_factores_digital/predecir_*.log` |
| campeón en CDD-CESM val_ext | ≈ 2,3 min (de `pred` a las 15:27:45 a `pred_val_ext.npz` a las 15:30:03 del 13/11) | marcas de tiempo de `$E/exp047_cdd_cesm/` |
| E_V10 en CDD-CESM val_ext, 10 detectores | ≈ 1,8 min en total (≈ 7 s por detector): los 10 `.npz` se escribieron entre las 15:26:06 y las 15:27:45 del 13/11 (99 s entre el primero y el último, más ≈ 7 s del primero; el arranque de la orden no queda en las marcas) | marcas de `$E/exp047_cdd_cesm/pred/*.npz` (los de `exp048_ultra_digital/cesm/pred/` son enlaces a esos) |
| campeón en TOMPEI val_ext | 160 s (la segunda corrida; la primera falló con un `KeyError` y no cuenta) | línea `TERMINADO en 160 s` de `$E/exp028_tompei_campeon/evaluacion.log`; diario 12/11 (lanzada a las 08:10, terminada 08:20) |

## 6. Evaluación en validación: `scripts/prueba_unica.sh val`

Es el ensayo general de `docs/protocolo_prueba.md`, sección 8. Interfaz **tal como está en `7f3660a`** (otro agente puede cambiarla; el archivo manda,
las primeras 12 líneas de `scripts/prueba_unica.sh` son su documentación):

```bash
cd $REPO
tmux new-session -d -s prueba_val "bash scripts/prueba_unica.sh val > /tmp/prueba_val.out 2>&1"
```

- **`SEGP`** = prefijo del segmentador del candidato. Por defecto **`saml`** (SAM ViT-L, oficial: `saml_s1..s4`, conjunto `c_saml`). `SEGP=sam` ejecuta la ablación con SAM 2.1
  (`sam_s1..s4`, conjunto `c_sam`), que congela en otra carpeta.
- **`OUT`** = carpeta de salida. Por defecto `$E/exp057_prueba_unica_$SEGP`. **No uses una carpeta existente**: el guion se niega a continuar si
  `$OUT/val/tabla.json` ya existe (código 5), pero el resto de archivos se sobrescribe. Ejemplo: `OUT=$E/exp0NN_repro SEGP=saml bash scripts/prueba_unica.sh val`.
- **El paso final `congelar` reescribe `estado/congelado.json` cuando `SEGP=saml`** (sin guarda de sobrescritura en `prueba_unica.congelar`). Antes de un ensayo de reproducción:
  `cp estado/congelado.json estado/congelado.antes_de_<fecha>.json`, y después `python -m massfeat.autonomo.prueba_unica verificar --out $OUT`.
  Esto importa porque `prueba_unica.sh test` compara con ese archivo.
- Lo que hace, en orden: dos cadenas en paralelo (`campeon` y `ev10`), cada una con dos reglas de umbral (`cbis`: el de 1 FP/img de CBIS val trasladado; `propio`: el de 1 FP/img en la
  validación de cada base), con `python -m massfeat.autonomo.evaluar_seg --rol val --regla <regla> --borde --exp $X --modelos saml_s1..s4 --conjuntos c_saml=... --grupos saml=... --cesm $CESM --gpu <libre> --out $OUT/val/<sistema>_<regla>`
  (E_V10 añade `--detecciones $DET --miembros $MIEMBROS`), y el guion comprueba que salen las tres bases (CBIS val, TOMPEI val_ext, CDD-CESM val_ext);
  luego `prueba_unica tabla` (escribe `$OUT/val/tabla.{json,md}`) y `prueba_unica congelar`. Termina con la línea `TERMINADO_OK val <fecha>` en `$OUT/val/tabla.log`.
- Fija `X=$E/exp054_pseudo_sam`, `DET`, `CESM` y los 10 miembros dentro del guion. Para evaluar segmentadores reentrenados en otra carpeta (sección 4), copia el guion y cambia `X`.
- Métricas que entrega (D2, 16/11): sensibilidad a 0,25 / 0,5 / 0,75 / 1 / 2 / 4 FP/img con acierto por centro, IoU ≥ 0,1 e IoU ≥ 0,5; AUC de la FROC en [0, 1]; Dice de la cascada con la detección
  de mayor puntuación (masa no hallada = 0) y de las halladas; HD95 e IoU de las masas halladas; F1 de borde; IC 95 % por bootstrap de pacientes.
- `scripts/prueba_unica.sh test` **no se ejecuta** aquí: exige `estado/PRUEBA_DESBLOQUEADA` (lo crea Pablo) y se corre una sola vez.

Verificación del congelado (no lee la prueba):

```bash
$PY -m massfeat.autonomo.prueba_unica verificar --out $E/exp057_prueba_unica_saml   # sale con error si algún sha256 cambió
git diff f59fa753 HEAD -- src                                                       # el congelado vigente (c_saml, 16/11) se hizo en f59fa753 (estado/congelado.json, git_head); a014ee24 es el del 15/11 con c_sam (estado/congelado_c_sam_exp055.json): debe salir vacío o solo documentación
```

| Paso | Tiempo | GPU | Origen |
|---|---|---|---|
| `prueba_unica.sh val` entero (`SEGP=saml`, ensayo exp055) | ≈ 22 min: lanzado a las 08:35 (diario 15/11) y `TERMINADO_OK val` a las 08:57:39 del 15/11 | las 2 GPU más libres entre 0-3, una cadena por GPU | `exp055_prueba_unica_saml/val/tabla.log` |
| cada corrida `evaluar_seg` | `campeon_cbis` 08:35 → 08:40:57; `campeon_propio` → 08:46:18; `ev10_cbis` → 08:47:00 y `ev10_propio` → 08:57:31 (la segunda cadena arranca 45 s después); en exp057 `campeon_cbis` fue 08:06:00 → 08:11:59 (≈ 6 min) | ídem | marcas de `log.txt` y `err.txt` en esas carpetas |
| `prueba_unica tabla` + `congelar` | exp055: `tabla` ≈ 1 s y `congelar` ≈ 4,4 s (08:57:33,7 → 08:57:34,5 → 08:57:38,9). exp057 (su tabla calcula además las semillas sueltas de `saml`, según `tabla.log`): `tabla` ≈ 4,0 min (08:28:24 → 08:32:23) y `congelar` ≈ 5 s (→ 08:32:28); el guion entero tardó ≈ 26,5 min (08:06:00 → 08:32:28 del 16/11) | ninguna | marcas de `errores.log` (se crea al empezar `tabla`), `tabla.json`, `congelado.json` y `tabla.log`/`ensayo.log` en `$E/exp055_prueba_unica_saml/val/` y `$E/exp057_prueba_unica_saml/val/` |

## 7. Tablas de la tesis

```bash
cd $REPO
$PY scripts/tablas_tesis.py [--figuras /home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/diario/<fecha>] 2> /tmp/tablas.err
```

Sin GPU; solo validación. Lee los `evaluar_seg.json` y `dice_por_masa_*.npz` de `$E/exp054_pseudo_sam/eval*_ev10/`, `exp050_codificador/eval4_ev10/` y `exp055_prueba_unica/val/tabla.json`,
y escribe `docs/resultados_tesis.md` (sistema completo en las tres bases, descomposición detector / segmentador con las dos reglas, contrastes del segmentador con IC que incluyen las
semillas, H4 con 60 detectores, tabla de negativos y Dice por tercil de tamaño de masa, cada cifra con su archivo de origen). Este guion lo está editando otro agente: la lista de entradas la fija el propio
archivo (`CONTRASTES`, `SERIES` al inicio). Tiempo: ≈ 10-11 s (corridas del 16/11 con `--figuras`: 11 s con `time`, y 10 s, medidos entre la orden y su resultado en las transcripciones de las sesiones; la de 19 s incluye `pytest`).

## 8. Comprobación en limpio de `pytest -q tests` (16/11/2026)

Se creó un `git worktree` temporal desde `7f3660a` (HEAD de `autonomo`), sin `configs/paths.yaml` ni ningún archivo sin versionar, y se corrió con el `PYTHONPATH` apuntando
a **ese** `src`:

```bash
git worktree add --detach <scratchpad>/wt_pytest HEAD
cd <scratchpad>/wt_pytest
PYTHONPATH=$PWD/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src $PY -m pytest -q tests -p no:cacheprovider
git worktree remove <scratchpad>/wt_pytest
```

Resultado: **197 pasadas, 0 fallidas, 2 avisos, 5,98 s** (exit 0). Los avisos son de `ddtrace` (`PytestAssertRewriteWarning: Module already imported ... ddtrace` y un `DeprecationWarning` de
`subprocess` en el parche de ddtrace); ninguno es del código del proyecto. Las pruebas no leen datos ni usan GPU, y las de `roles`/`prueba_unica` cubren el camino `--rol test` con archivos
simulados (no se ejecutó nada contra la prueba real). El worktree temporal se eliminó.

## 9. El campeón

Congelado en `estado/congelado.json` (claves `campeon/...`: `segmentador/best.pt`, `summary.json`, `final_predictions.npz`, 8 Faster R-CNN y 4 miembros Ultralytics, con su `sha256`).
Reproducirlo entero **no es posible sin leer la prueba de CBIS**, porque dos pasos la leen. Lo que sí se puede es verificar los archivos y reevaluarlo en validación.

**Reevaluar en validación** (lo hace `prueba_unica.sh val` con la cadena `campeon`, sección 6): no reentrena, usa `final_predictions.npz` (claves `val_*` solamente, para CBIS) y las predicciones de TOMPEI y
CDD-CESM de la sección 5.

**Reentrenar los miembros** (`TESIS/DETECTOR/README.md`, sección "Reproducir"; ejecutar desde `$B`):

```bash
cd $B
# Faster R-CNN (8): exp017_g2_05_5a29ab1d, exp017_g2_07_281b934c, exp017_g3_03_5d0fe7e5, exp022_top1_s2/s3, exp022_top2_s2/s3, exp022_top3_s2
#   YAML en $B/configs/experiments/exp017_busqueda/ y exp022_final/; misma orden `det-train` de la sección 3 (con `name:` nuevo y `skip_test: true`)
# YOLO y RT-DETR (4), entorno .venv-yolo
$PYY -m detmax.data /home/pdjarrin/Datasets/derived/cbis_yolo_1536     # exporta la caché a PNG + etiquetas YOLO
sh /home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/scripts/lanzar_miembros.sh   # tmux `detector`: yolo11x GPU0, rtdetr_x GPU1, yolo11l GPU2, yolo11l (semilla 1) GPU3
$PYY -m detmax.predict_ultra yolo11l_s0 --device 0                     # y los demás miembros: LEE LA PRUEBA (predice val y test)
```

**Pasos que leen la prueba de CBIS y no se repiten** (LEE LA PRUEBA): `detmax.predict_ultra` (predice `val` y `test`), `python -c "from detmax import fuse; fuse.run('conjunto_heterogeneo')"` (fusiona
`val` y `test`), `detmax.cascade`, `detmax.variants`, y el entrenamiento del segmentador `exp005 r1_enc_convnext_t` con `massfeat lab-run configs/experiments/exp005_lab_segmentacion.yaml --only r1_enc_convnext_t`
(`seg_lab.run` evalúa `test` al terminar y guarda `test_dice` en su `summary.json`; por eso `entrenar_seg.py` existe como alternativa sin prueba). El campeón se verifica con sus `sha256`.

| Miembro | Minutos | GPU | Origen |
|---|---|---|---|
| `exp017_g2_07_281b934c` / `exp017_g3_03_5d0fe7e5` | 64,2 / 140,6 | GPU 2 / GPU 3 | `summary.json` → `train_minutes`; GPU y horas de `exp017_busqueda_driver.log` (22/10: `g2_07` 16:32:50 → 17:37:38, `g3_03` 18:17:19 → 20:38:26) |
| `exp022_top1_s2` / `top1_s3` / `top2_s2` / `top2_s3` | 98,1 / 112,8 / 98,1 / 112,8 (los pares top1 y top2 coinciden hasta el decimal en los `summary.json`; se copia tal cual) | s2 en GPU 3; s3 en GPU 0 (`exp022_final_driver.log`) | `summary.json` |
| `exp017_g2_05_5a29ab1d` y `exp022_top3_s2` | 103,7 y 134,9 | ver sección 3 | |
| `yolo11l_s0` / `yolo11l_s1` / `yolo11x_s0` / `rtdetr_x_s0` | 24,8 (89 épocas) / 30,6 (111) / 45,1 (105) / 66,1 (77) | GPU 2 / 3 / 0 / 1 (`lanzar_miembros.sh`) | columna `time` (segundos acumulados) de la última fila de `TESIS/DETECTOR/outputs/members/<run>/results.csv`; paran antes de las 150 / 100 épocas previstas |
| segmentador `r1_enc_convnext_t` (U-Net ConvNeXt-T, 60 épocas, parches 768) | 31,7 de entrenamiento y 34,0 totales (`status.json` del laboratorio registra 36,7) | GPU 1 | `$E/exp005_lab_segmentacion/r1_enc_convnext_t/summary.json`; GPU y 36,7 min (20/10 22:47:53 → 23:24:33) de `$E/exp005_lab_segmentacion/status.json` |
| Predicciones del conjunto, 0,47 s por mamografía en una H200 | | | `TESIS/DETECTOR/README.md` |

## 10. Pasos que no tenían tiempo u orden registrados (revisado el 17/11/2026)

Se buscó cada punto en los logs de `outputs/experiments/`, las marcas de tiempo de los archivos, `Datasets/*/download*.log`, `estado/`, el diario, `git log` y las
transcripciones de las sesiones (`~/.claude/projects/*/*.jsonl`; son las que guardan las órdenes literales de tmux y de las descargas, y la hora de cada una a UTC, es decir, hora local + 5 h).
Los tiempos "por marcas" son la diferencia entre la hora de lanzamiento (cuando se conoce) y la del último archivo que escribe el paso; excluyen el arranque de Python.
Estado: **R** = rellenado con su fuente, **Rec** = reconstruido, **NR** = no recuperable.

**Tiempos**

| Paso | Tiempo / dato | Fuente | Estado |
|---|---|---|---|
| `seg-prepare` (CBIS 768 px) | ≥ 19 s: los 1.698 archivos se escribieron entre las 19:14:34 y las 19:14:53 del 11/10. La hora de lanzamiento y la orden literal no figuran en ninguna transcripción ni log | marcas de `derived/cbis_ddsm_patches_768_c3/` | NR (solo cota inferior) |
| `cascade-prepare` (CBIS 1.536 px, `--workers 24`) | 60 s (lanzado a las 00:25:19 del 21/10, `index.csv` a las 00:26:19); el log solo dice `indice: 1592 imagenes ...` | transcripción `af7a6f3b` (`nohup .venv/bin/massfeat cascade-prepare configs/experiments/exp009_cascada_cbis.yaml --workers 24 > outputs/experiments/exp009_prepare.log 2>&1 &`) y marcas de `derived/cbis_detection_1536/` | R |
| `det-prepare` de VinDr | ≈ 173 s (primer `.npy` 12:56:29, `index.csv` 12:59:22 del 19/10; el log da 164 s a las 6.000 de 6.394 imágenes) | marcas de `derived/vindr_detection_1280/` y `_queue/exp003_prepare.log` | R |
| Caché de TOMPEI-CMMD (`--workers 24`) | 52 s (lanzada a las 08:03:17 del 12/11, `index.csv` a las 08:04:09) | `estado/logs_t2/cache_tompei.log` y transcripción de la sesión T2 | R |
| Caché de CDD-CESM | ≈ 8 s (orden a las 15:25:18 del 13/11, `preparar.json` a las 15:25:26); el "≈ 1 min" del diario era una estimación | marcas de `derived/cdd_cesm_1536/`; transcripción `79a3aeaa` | R |
| `entrenar_seg --preparar-hd` | 35 s (15:00:52 → `preparar.json` 15:01:27 del 12/11) | transcripción `548fea94`; marcas de `derived/cbis_ddsm_patches_1536_c45/` | R |
| `entrenar_caja preparar` | 96 s con el maestro `esc_s1` (15:03:14 → 15:04:50; `parches.npz` ya a los 30 s) y 63 s con `eschd_s1` (15:19:41 → 15:20:44; el que A16 cita) | transcripción `548fea94`; `exp034_seg_escala_hd/preparar_vindr_prueba.log` y `exp036_caja_digital/preparar.log` | R |
| Descarga de CBIS-DDSM | ≈ 19,2 min (19,1 min con 3.350 de 3.391 series, 0 fallos) | `Datasets/cbis_download.log` | R |
| Descarga de CMMD | 47,7 min (08:02:35 → `TERMINADO series=1775 fallos=0` 08:50:18 del 11/11) | `Datasets/CMMD/download.log` | R |
| Descarga de CDD-CESM (Aspera) | 425 s de transferencia (7,1 min, 1,5 GB, 2.008 archivos; 15:15:23 → 15:22:32 del 13/11); el primer intento con otra clave falló a los 2 s | `Datasets/CDD-CESM/download2.log` | R |
| E_V10 en CDD-CESM val_ext | ≈ 1,8 min (sección 5) | marcas de `exp047_cdd_cesm/pred/` | R |
| Campeón en TOMPEI val_ext | 160 s (sección 5) | `exp028_tompei_campeon/evaluacion.log` | R |
| `prueba_unica tabla` + `congelar` | exp055: ≈ 1 s y ≈ 4,4 s; exp057: ≈ 4,0 min y ≈ 5 s (sección 6) | marcas de `exp055_...` y `exp057_prueba_unica_saml/val/` | R |
| `scripts/tablas_tesis.py` | ≈ 10-11 s (sección 7) | transcripciones de las sesiones del 16/11 | R |
| GPU de `exp017_g2_07` | GPU 2 (64,8 min en el driver: 16:32:50 → 17:37:38 del 22/10) | `exp017_busqueda_driver.log` | R |
| GPU de `exp017_g3_03` | GPU 3 (141,1 min: 18:17:19 → 20:38:26 del 22/10) | `exp017_busqueda_driver.log` | R |
| GPU de `r1_enc_convnext_t` | GPU 1 (20/10 22:47:53 → 23:24:33, 36,7 min) | `exp005_lab_segmentacion/status.json` | R |

**Órdenes**

| Orden | Resultado | Fuente | Estado |
|---|---|---|---|
| Lanzamiento de exp042 (tmux `exp042_0/1/2`) | literal recuperado (sección 3): bucle `cut` → `top3` por sesión, GPU 0, 1 y 3, sin `--label` ni variables de memoria; la GPU 3 esperaba a `exp041_conj` | `~/.claude/projects/-home-pdjarrin-ProyectoIntegrador-TESIS-AUTONOMO-repo/a1805352-ea55-489a-aa0e-4846fb78da37.jsonl` (13/11 08:39:58) | R |
| Creación del `.venv-yolo` | literal recuperado (sección 1): `python3 -m venv`, `.pth` hacia `.venv/.../site-packages` (reescrito 13:07:32) y `pip install -q ultralytics==8.4.184` | `~/.claude/projects/-home-pdjarrin-ProyectoIntegrador/9b7ab1b4-ed2b-4de3-bf31-462d6481ca88.jsonl` (22/10 13:05:50) | R |
| `pip install albumentations huggingface_hub` | **la orden de la sección 1 era incorrecta**. `albumentations` se pidió a mano (su `dist-info` tiene `REQUESTED`, instalado el 11/10 a las 18:59:30 con smp); `huggingface_hub` entró como dependencia de smp y timm (`Required-by`, sin `REQUESTED`). Orden reconstruida: `pip install albumentations` | reconstruida de `$B/.venv/lib/python3.12/site-packages/{albumentations-2.0.8,huggingface_hub-2.2.0}.dist-info/` y `pip show`; no hay transcripción de esa instalación | Rec |
| Descarga de los pesos de Mammo-CLIP | literal recuperado (sección 2): `hf_hub_download` de `shawn24/Mammo-CLIP` y extracción del codificador | transcripción `af7a6f3b` (21/10 03:49:50Z y 03:50:55Z; marcas de `Datasets/weights/mammo_clip/`) | R |
| Descarga de `sam_l.pt` | literal recuperado (sección 2): `curl` de `ultralytics/assets` v8.3.0 | transcripción `576ffa2b` (14/11 13:10:45Z) | R |
| Entrenamiento de `eschd_s1` | literal recuperado (sección 4): `entrenar_seg --nombre eschd_s$s --aug escala --fuente hd --semilla $s --gpu 1 --out $X` (60 épocas por defecto) | transcripción `548fea94` (12/11 20:02:19Z) | R |

**Lo que sigue sin poder hacerse o compararse** (no es falta de registro, sino una condición del estudio)
- No reproducible sin leer la prueba de CBIS: reentrenar el segmentador del campeón con el laboratorio de exp005, regenerar `split.csv` con `seg-train`, y `fuse.run`/`predict_ultra` del campeón (sección 9). Los dos
  detectores `exp022_top3_s*` originales ya midieron CBIS `test` al terminar (sección 3).
- Sin comparación entre pesos reentrenados y congelados (sección 3).

**Resumen de la revisión**: de 23 puntos (17 de tiempo u origen y 6 de órdenes), 21 quedaron rellenados con fuente, 1 reconstruido (`pip install albumentations`) y 1 no recuperable (`seg-prepare`: solo cota inferior del tiempo).
`seg-prepare` es además el único paso de preparación del que no consta ni la hora ni el literal de lanzamiento; su orden de la sección 2 es la que define la CLI.

**Tiempo de GPU para reproducir E_V10 + `c_saml`** (suma de minutos de GPU registrados; no incluye las preparaciones de CPU ni las descargas)

| Parte | Minutos | Origen |
|---|---|---|
| 10 detectores (sección 3) | 981,7 (16,4 h); los cuatro de exp017 y exp022 se midieron compartiendo GPU: en una GPU libre un detector dura ≈ 66 min (165 s por época), pero para esos cuatro no hay medida sin compartir | suma de `train_minutes` de los 10 `summary.json` |
| maestro `eschd_s1` | 13,4 | `summary.json` |
| pseudo-máscaras de SAM ViT-L | ≤ 10 | sección 4 |
| 4 segmentadores `saml_s1..s4` | 113,8 | suma de `minutos` de los 4 `summary.json` |
| predicción de E_V10 en CBIS val y TOMPEI val_ext | 6,6 (394 s) | `exp041_factores_digital/predecir_*.log` |
| predicción de E_V10 en CDD-CESM val_ext | 1,8 | sección 5 |
| evaluación de la cadena `ev10` de `prueba_unica.sh val` (dos reglas) | ≈ 22 (la cadena arrancó 45 s después de la del campeón, lanzada hacia las 08:35 según el diario; terminó a las 08:57:31 del 15/11) | `exp055_prueba_unica_saml/val/ev10_*` |
| **Total** | **≈ 1.150 min ≈ 19,2 h de GPU** | |

El tiempo de reloj no está medido: depende de cuántas de las 4 GPU se usen a la vez (los 10 detectores caben en 3 tandas de 4 GPU; los segmentadores van en paralelo, 26-33 min cada uno con 3 a la vez).

## Apéndice: `pip freeze` (16/11/2026)

### `.venv`

```text
albucore==0.0.24
albumentations==2.0.8
annotated-types==0.8.0
anyio==4.15.1
asttokens==3.0.2
attrs==26.1.0
beautifulsoup4==4.15.0
bleach==6.4.0
certifi==2026.7.22
charset-normalizer==3.5.2
click==8.5.0
cloudpickle==3.1.2
comm==0.2.3
contourpy==1.4.0
cycler==0.12.1
debugpy==1.8.22
defusedxml==0.7.1
et_xmlfile==2.0.0
executing==2.3.0
fastjsonschema==2.22.2
filelock==3.32.3
fonttools==4.66.1
fsspec==2026.7.0
h11==0.16.0
hf-xet==1.7.0
httpcore2==2.13.1
httpx2==2.13.1
huggingface_hub==2.2.0
idna==3.20
ImageIO==2.38.1
iniconfig==2.3.1
ipykernel==7.4.0
ipython==9.17.1
ipython_pygments_lexers==1.1.1
jedi==0.20.1
Jinja2==3.1.6
joblib==1.6.0
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
jupyter_client==8.10.0
jupyter_core==5.9.1
jupyterlab_pygments==0.3.0
kiwisolver==1.5.1
lazy-loader==0.6
MarkupSafe==3.0.3
# Editable Git install with no remote (massfeat==0.1.0)
-e /home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction
matplotlib==3.11.2
matplotlib-inline==0.2.2
mistune==3.4.0
mpmath==1.3.0
narwhals==2.27.1
nbclient==0.11.0
nbconvert==7.17.2
nbformat==5.11.1
nest-asyncio2==1.7.4
networkx==3.6.1
numpy==2.5.2
nvidia-cublas-cu12==12.4.5.8
nvidia-cuda-cupti-cu12==12.4.127
nvidia-cuda-nvrtc-cu12==12.4.127
nvidia-cuda-runtime-cu12==12.4.127
nvidia-cudnn-cu12==9.1.0.70
nvidia-cufft-cu12==11.2.1.3
nvidia-curand-cu12==10.3.5.147
nvidia-cusolver-cu12==11.6.1.9
nvidia-cusparse-cu12==12.3.1.170
nvidia-cusparselt-cu12==0.6.2
nvidia-nccl-cu12==2.21.5
nvidia-nvjitlink-cu12==12.4.127
nvidia-nvtx-cu12==12.4.127
omegaconf==2.4.0
opencv-python-headless==5.0.0.93
openpyxl==3.1.5
packaging==26.3
pandas==3.0.6
pandocfilters==1.5.1
parso==0.8.7
pexpect==4.9.0
pillow==12.3.0
platformdirs==4.13.5
pluggy==1.6.0
prompt_toolkit==3.0.53
psutil==7.2.2
ptyprocess==0.7.0
pure_eval==0.2.4
pydantic==2.14.1
pydantic_core==2.50.1
pydicom==3.0.2
Pygments==2.21.0
pyparsing==3.3.3
pytest==9.1.1
python-dateutil==2.9.0.post0
PyYAML==6.0.3
pyzmq==27.2.0
referencing==0.37.0
requests==2.34.2
rpds-py==2026.9.1
ruff==0.17.0
safetensors==0.8.0
scikit-image==0.26.0
scikit-learn==1.9.1
scipy==1.18.1
segmentation_models_pytorch==0.5.0
setuptools==78.1.0
simsimd==6.5.16
six==1.17.0
soupsieve==3.0.4
stack-data==0.6.3
stringzilla==5.2.0
sympy==1.13.1
threadpoolctl==3.7.0
tifffile==2026.9.20
timm==1.0.30
tinycss2==1.5.1
torch==2.6.0+cu124
torchvision==0.21.0+cu124
tornado==6.6
tqdm==4.70.1
traitlets==5.16.1
triton==3.2.0
truststore==0.10.4
typing-inspection==0.4.4
typing_extensions==4.16.0
urllib3==2.8.0
wcwidth==0.9.3
webencodings==0.6.1
```

### `.venv-yolo`

```text
albucore==0.0.24
albumentations==2.0.8
annotated-types==0.8.0
anyio==4.15.1
asttokens==3.0.2
attrs==26.1.0
beautifulsoup4==4.15.0
bleach==6.4.0
certifi==2026.7.22
charset-normalizer==3.5.2
click==8.5.0
cloudpickle==3.1.2
comm==0.2.3
contourpy==1.4.0
cycler==0.12.1
debugpy==1.8.22
defusedxml==0.7.1
et_xmlfile==2.0.0
executing==2.3.0
fastjsonschema==2.22.2
filelock==3.32.3
fonttools==4.66.1
fsspec==2026.7.0
h11==0.16.0
hf-xet==1.7.0
httpcore==1.0.9
httpcore2==2.13.1
httpx==0.28.1
httpx2==2.13.1
huggingface_hub==2.2.0
idna==3.20
ImageIO==2.38.1
iniconfig==2.3.1
ipykernel==7.4.0
ipython==9.17.1
ipython_pygments_lexers==1.1.1
jedi==0.20.1
Jinja2==3.1.6
joblib==1.6.0
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
jupyter_client==8.10.0
jupyter_core==5.9.1
jupyterlab_pygments==0.3.0
kiwisolver==1.5.1
lazy-loader==0.6
MarkupSafe==3.0.3
# Editable Git install with no remote (massfeat==0.1.0)
-e /home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction
matplotlib==3.11.2
matplotlib-inline==0.2.2
mistune==3.4.0
mpmath==1.3.0
narwhals==2.27.1
nbclient==0.11.0
nbconvert==7.17.2
nbformat==5.11.1
nest-asyncio2==1.7.4
networkx==3.6.1
numpy==2.5.2
nvidia-cublas-cu12==12.4.5.8
nvidia-cuda-cupti-cu12==12.4.127
nvidia-cuda-nvrtc-cu12==12.4.127
nvidia-cuda-runtime-cu12==12.4.127
nvidia-cudnn-cu12==9.1.0.70
nvidia-cufft-cu12==11.2.1.3
nvidia-curand-cu12==10.3.5.147
nvidia-cusolver-cu12==11.6.1.9
nvidia-cusparse-cu12==12.3.1.170
nvidia-cusparselt-cu12==0.6.2
nvidia-ml-py==13.615.71
nvidia-nccl-cu12==2.21.5
nvidia-nvjitlink-cu12==12.4.127
nvidia-nvtx-cu12==12.4.127
omegaconf==2.4.0
opencv-python==5.0.0.93
opencv-python-headless==5.0.0.93
openpyxl==3.1.5
packaging==26.3
pandas==3.0.6
pandocfilters==1.5.1
parso==0.8.7
pexpect==4.9.0
pillow==12.3.0
platformdirs==4.13.5
pluggy==1.6.0
polars==2.0.0
polars-runtime-32==2.0.0
prompt_toolkit==3.0.53
psutil==7.2.2
ptyprocess==0.7.0
pure_eval==0.2.4
pydantic==2.14.1
pydantic_core==2.50.1
pydicom==3.0.2
Pygments==2.21.0
pyparsing==3.3.3
pytest==9.1.1
python-dateutil==2.9.0.post0
PyYAML==6.0.3
pyzmq==27.2.0
referencing==0.37.0
requests==2.34.2
rpds-py==2026.9.1
ruff==0.17.0
safetensors==0.8.0
scikit-image==0.26.0
scikit-learn==1.9.1
scipy==1.18.1
segmentation_models_pytorch==0.5.0
setuptools==78.1.0
simsimd==6.5.16
six==1.17.0
soupsieve==3.0.4
stack-data==0.6.3
stringzilla==5.2.0
sympy==1.13.1
threadpoolctl==3.7.0
tifffile==2026.9.20
timm==1.0.30
tinycss2==1.5.1
torch==2.6.0+cu124
torchvision==0.21.0+cu124
tornado==6.6
tqdm==4.70.1
traitlets==5.16.1
triton==3.2.0
truststore==0.10.4
typing-inspection==0.4.4
typing_extensions==4.16.0
ultralytics==8.4.184
ultralytics-platform==0.1.90
ultralytics-thop==2.2.3
urllib3==2.8.0
wcwidth==0.9.3
webencodings==0.6.1
```
