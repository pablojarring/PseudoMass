# proposed_method/vision/ — Pablo

Código del método propuesto en la tesis (Entregable 3, versión 3, 22/11/2026):
detección y segmentación de masas en mamografía. El sistema final es
**E_4 + `c_saml`**, evaluado en `exp064_e4_saml`. El documento está en
[`entregables/entregable3/`](../../entregables/entregable3/).

## Qué hay aquí

| Ruta | Qué es |
|---|---|
| `src/massfeat/` | Paquete principal: datos y particiones, detectores, segmentación, evaluación y estadística |
| `src/massfeat/autonomo/` | Etapa final de la tesis: segmentador con pseudo-máscaras de SAM (`pseudo_sam.py`), cascada detección → segmentación (`cascada_val.py`, `evaluar_seg.py`), prueba única (`prueba_unica.py`) y auditorías |
| `src/detmax/` | Conjunto de detectores: WBF (`fuse.py`), reajuste de la caja con la máscara (`refine.py`), métricas COCO/FROC (`metrics.py`) y entrenamiento YOLO/RT-DETR. Ver su README |
| `configs/experiments/` | Una configuración YAML por experimento |
| `scripts/` | Guiones de cada experimento. Los del Entregable 3: `e4_saml_val.sh` (sistema final en validación), `apertura_prueba.sh` (prueba única), `e3_*.py` (figuras y auditorías) |
| `scripts/detmax/` | Guiones del conjunto de detectores |
| `tests/` | Pruebas unitarias (`pytest`) |
| `docs/` | Capítulos de métodos y resultados, protocolo de la prueba, procedencia de los datos |
| `notebooks/demo_cascada.ipynb` | Demostración de la cascada con imágenes de CBIS-DDSM |
| `README_massfeat.md` | README original del paquete (incluye la etapa anterior de extracción de características) |

## Instalar y probar

```bash
cd proposed_method/vision
python -m pip install -e ".[deep,seg,dev]"   # instala massfeat y detmax
python -m pytest
```

## Qué no está en el repositorio

- **Las mamografías** (CBIS-DDSM, VinDr-Mammo, TOMPEI-CMMD, CDD-CESM e INbreast) y sus derivados, por tamaño y licencia. La ruta de cada base va en `configs/paths.yaml`, que se crea a partir de `configs/paths.example.yaml`.
- **Los pesos entrenados** y las salidas de los experimentos (`outputs/`).
- Algunos guiones tienen fijas las rutas absolutas del servidor donde se corrió (`/home/pdjarrin/...`). Para reproducirlos en otra máquina hay que cambiar esas rutas.
- El código de `exp056` se corrió fuera de git y no está aquí (ver `docs/capitulo_resultados.md`).
