# Tesis en formato de la biblioteca de la USFQ (español)

Fuentes LaTeX de la versión de la tesis que se entrega a la biblioteca: el mismo trabajo que `entregables/final/` (en inglés),
traducido y ampliado, con citas APA. Las tablas y figuras van en el mismo orden: Tabla 1-9 = Tabla I-IX y Figura 1-7 = Fig. 1-7.

| Archivo | Qué es |
|---|---|
| `latex/main.tex`, `latex/capitulos/` | texto (resumen, abstract, cinco capítulos y anexo) |
| `latex/datos.tex` | portada y hojas legales; el código de estudiante y la cédula no se publican y salen como marcadores en rojo |
| `latex/biblio_apa.bib` | referencias (biblatex-apa) |
| `latex/images/` | las siete figuras, con los textos en español |
| `figuras_es/` | regenera esas figuras con los guiones de `scripts/documento/` y los mismos datos; solo traduce el texto dibujado |
| `verificar_cifras.py` | compara, sección por sección, cada cifra del texto en español con la del documento en inglés |
| `compilar.sh`, `tex_extra/` | compila con Docker (biblatex-apa 9.21 y csquotes 5.2 de CTAN, en `tex_extra/`) |

```bash
python3 entregables/biblioteca/verificar_cifras.py      # sin diferencias -> código 0
sh entregables/biblioteca/compilar.sh                   # PDF fuera de git
```

Las cifras del documento en inglés las comprueba `scripts/documento/verificar_documento.py` contra `resultados/`; las del
español se comprueban contra el inglés con `verificar_cifras.py`. Las que solo están en el español (por ejemplo, los 74
detectores, el estudio de subconjuntos, el reentrenamiento del anexo) llevan su origen en la lista `AGREGADAS` de ese guion.
