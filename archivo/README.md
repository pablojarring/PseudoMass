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
| `src/massfeat/`, `src/detmax/` | Módulos de experimentos descartados o de etapas anteriores: motor genético de la cascada, umbrales por imagen, fusión de máscaras, reproducción de MassSeg, etc. |
| `scripts/` | Guiones de los análisis intermedios (`n1`, `n2`, `n4`, `n6`, `n8`, `r1`, `r2`, auditorías de exp022, figuras del 20/11, etc.). Los que sostienen cifras del documento están en `scripts/estudios/` y `scripts/documento/` |
| `tests/` | Pruebas de esos módulos y guiones (en `v1.0-tesis` pasan todas) |
| `notebooks/demo_cascada.ipynb` | Cuaderno de demostración de la cascada (versión del 10/11, imágenes de CBIS-DDSM) |
| `README_massfeat.md`, `README_vision_entregable3.md` | README anteriores del paquete |
| `movimientos.json` | Lista de cada archivo movido en la limpieza: ruta vieja → ruta nueva |

El mapa completo de nombres está en [`docs/mapa_nombres.md`](../docs/mapa_nombres.md).
