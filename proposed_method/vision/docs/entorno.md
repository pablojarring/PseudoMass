# Entorno de trabajo

## Instalación

```bash
python -m pip install -e ".[dev]"
massfeat info          # comprueba que todo está en su sitio
```

## Rutas de datos

Los datos **no van dentro del repositorio** ni dentro de una carpeta
sincronizada con la nube: una mamografía de campo completo ronda los 30 MP y las
colecciones llegan a cientos de gigabytes.

```bash
cp configs/paths.example.yaml configs/paths.yaml   # y ajusta las rutas
```

`configs/paths.yaml` está en `.gitignore` a propósito, porque cada máquina
guarda los datos en un sitio distinto. Como alternativa existe la variable de
entorno `MASSFEAT_DATA_ROOT`.

## Familias profundas: torch y torchvision

En la máquina local, que no tiene CUDA:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
```

En el servidor con GPU, la build de CUDA que corresponda. Para extraer
características de unos pocos miles de recortes con una red congelada, la CPU
basta; la GPU hace falta cuando se entrene el detector.

## Servidor de la universidad

El entorno del servidor vive en `.venv/` dentro del repositorio, que está en
`.gitignore`:

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install -e ".[dev,seg]"
```

Instalado el 11/10/2026: Python 3.12, torch 2.6.0 con CUDA 12.4 y
segmentation-models-pytorch 0.5.0. Los datos están en `/home/pdjarrin/Datasets`.

**El servidor es compartido.** Tiene ocho GPU H200 y la mayoría suele estar
ocupada. Antes de lanzar nada, `nvidia-smi`, y fijar una GPU libre con
`CUDA_VISIBLE_DEVICES`. Lanzar varios entrenamientos a la vez sobre la misma
GPU no acelera: se reparten el tiempo de cómputo.

## PyRadiomics necesita un entorno aparte

PyRadiomics 3.1.0 solo publica ruedas para CPython 3.7 a 3.9, así que **no
instala en Python 3.12 o superior**. Hay dos salidas:

1. Un entorno separado con Python 3.11 solo para extraer descriptores IBSI, que
   se vuelcan a disco y se leen desde el entorno principal.
2. Quedarse con el extractor `shape_texture` de este repositorio, que corre
   nativo pero **no es IBSI**, así que sus descriptores no son directamente
   comparables con los de la literatura radiómica.

La opción 1 es la que hay que tomar si la comparación con radiómica publicada
importa para la discusión de resultados.

## Cómputo

| Dónde | Para qué |
|---|---|
| Portátil, RTX 4060 de 8 GB | Prototipar sobre recortes, extraer características, iterar |
| Servidor H200 de la universidad | Entrenar detectores a resolución nativa |

## Reproducibilidad

La semilla por defecto es `20260922` y está en `massfeat.data.splits.DEFAULT_SEED`.
Cambiarla cambia las particiones, así que no se toca sin dejarlo escrito en el
manifiesto del experimento.
