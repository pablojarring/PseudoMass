# archivo/

Lo que **no** forma parte del sistema final, guardado tal como estaba para no perder información.
Nada de esta carpeta se ejecuta desde el código actual: los archivos conservan los nombres de
paquete viejos (`massfeat`, `detmax`).

Para correr cualquiera de estos archivos, usa la versión entregada, donde todo está en su sitio original:

```bash
git checkout v1.0-tesis
```

## Contenido

| Carpeta | Qué hay |
|---|---|
| `src/massfeat/`, `src/detmax/` | Módulos de experimentos descartados o de etapas anteriores: motor genético de la cascada, umbrales por imagen, fusión de máscaras, techo digital, detectores YOLO y RT-DETR del campeón, reproducción de MassSeg, etc. |
| `scripts/` | Guiones de los análisis intermedios (`n1`–`n8`, `r1`, `r2`, `p4`, `p9`, auditorías de exp022, figuras del 20/11, etc.) |
| `tests/` | Pruebas de esos módulos y guiones (en `v1.0-tesis` pasan todas) |
| `notebooks/demo_cascada.ipynb` | Cuaderno de demostración de la cascada (versión del 10/11, imágenes de CBIS-DDSM) |
| `estructura_vlm/` | Esqueleto del proyecto VLM compartido (visión → lenguaje). No tenía código; se archivó al acotar la tesis a detección y segmentación |
| `README_massfeat.md`, `README_vision_entregable3.md` | README anteriores del paquete |
| `movimientos.json` | Lista de cada archivo movido en la limpieza: ruta vieja → ruta nueva |

El mapa completo de nombres está en [`docs/mapa_nombres.md`](../docs/mapa_nombres.md).
