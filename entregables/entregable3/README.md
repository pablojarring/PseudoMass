> **Esta es la `version 2`, la vigente** (21/11/2026). Se armó copiando `version 1` y aplicando lo que pidió Noel en persona
> (formato de figura de referencia; detección y segmentación evaluadas como entes separados) y lo que pidió Pablo.

# Entregable 3 — Proyecto Integrador (version 2)

**Autor:** Pablo Jarrín · **Tutor:** Noel Pérez Pérez · **USFQ, 2026**

## Qué hay aquí

| Archivo | Qué es |
|---|---|
| `latex/main.tex`, `latex/biblio.bib`, `latex/main.pdf` | **Documento 2**: artículo IEEE, 15 páginas, 7 figuras, 5 tablas y 77 referencias |
| `Entregable3_Resumen_Actividades_Pablo_Jarrin.docx` | **Documento 1**, listo para la firma de Noel (sin firmar), fecha 21/11/2026 |
| `fuentes.md` | **Todas las fuentes**: las 77 citadas, con DOI, editorial y si están fuera de la lista; las documentadas que no se citan, con el motivo |
| `scripts/build_entregable_docx.py` | Genera el Word desde `plantilla_entregables.docx` (necesita `python-docx`) |
| `scripts/compilar_latex_docker.sh` | Compila el LaTeX en Docker: `sh "Entregable3/version 2/scripts/compilar_latex_docker.sh"` |
| `latex/images/` | `crossdataset.png` (Fig. 1), `overview.png` (Fig. 2, formato de Noel), `workflow.png` (Fig. 3), `froc.png` (Fig. 4), `baselines.png` (Fig. 5), `differences.png` (Fig. 6), `qualitative.png` (Fig. 7) |

En Overleaf hay que subir `main.tex`, `biblio.bib`, `IEEEtran.cls` e `images/`.

## Cambios frente a la version 1

1. **Fig. 2 nueva con el formato de referencia de Noel** (foto de un artículo de mariquitas que nos dejó usar como modelo).
   Tiene una cabecera ① Input, ② Proposed method y ③ Output, y dos filas:
   - **Desarrollo**: 2.1 Detection, con la evaluación de detectores (74 → conjunto de 10 → 4), y 2.2 Segmentation, con la segmentación condicionada a la detección.
   - **Validación cruzada entre bases**: el modelo congelado aplicado a las tres bases externas.

   Script: `TESIS/AUTONOMO/repo/scripts/e3_figura_resumen.py`.
2. **Detección y segmentación evaluadas como entes separados** (lo que pidió Noel). La Fase 2 se mide dando a los dos
   segmentadores las **mismas cajas**, de dos formas (Tabla III y Fig. 5c-d):
   - con las cajas de la Fase 1 propuesta, en las masas que halla (Dice condicionado a la detección);
   - con la caja anotada.
   - **Corrección importante:** la comparación de la versión 1 ("masas halladas por ambos sistemas") ponía a cada sistema con su propio detector. Mezclaba la calidad de la caja con la del segmentador: los −24,9 px de HD95 eran sobre todo mejores cajas. Ahora:
     - con las mismas cajas, el segmentador propuesto gana +0,030 / +0,036 / +0,024 de Dice en TOMPEI / CDD-CESM / INbreast y queda igual en CBIS (+0,001);
     - con la caja anotada gana en TOMPEI (+0,030), empata en INbreast y CDD-CESM y **pierde en película (−0,021)**.

     El texto lo explica: las máscaras de CBIS las generó un algoritmo, los contornos de CDD-CESM son óvalos a mano, y el entrenamiento hace al segmentador tolerante a cajas imprecisas.
3. **10 frente a 4 detectores** (Tabla II): misma precisión (diferencias pequeñas en los dos sentidos), con 0,46 s frente a 0,19 s de detección y 448 M frente a 179 M de parámetros. Además, los 4 nunca vieron la prueba (3 de los 10 sí).
4. **Design rationale** (sección III-D): por qué cada pieza, con la intuición y la prueba empírica (todo en validación).
   Por pieza:
   - **Cajas digitales:** +0,191 frente a +0,071 si se pasan a estilo película; histograma y FDA empeoran.
   - **Faster R-CNN y Mammo-CLIP:** Mammo-CLIP ayuda en película (0,842 frente a 0,807) pero no resuelve digital sin cajas (< 0,72).
   - **Conjunto:** un solo detector pierde 0,015.
   - **SAM como maestro y no en la cascada:** con la caja exacta, 0,837 frente a 0,780; con la caja detectada, pierde 0,04-0,07.
   - **Elipse:** −0,034.
   - **Contornos digitales reales (A15):** +0,041.
   - **Codificador del detector:** +0,013.
   - **Ventana:** cambia ±0,003.
   - **Semillas:** de 0,702 a 0,711.
5. **Integridad de los datos** (auditoría de fuga): `scripts/e3_auditoria_fuga.py` → `exp064_e4_saml/auditoria_fuga.json`, todo OK.
   - Pacientes disjuntos en todas las bases.
   - VinDr solo de su `training` oficial.
   - Los 4 detectores sin prueba (`skip_test: true`; "no medida").
   - Los 4 U-Net con "prueba no leída", 1.116 + 945 parches.
   - Sin casi-duplicados entre bases: correlación del detalle fino de miniaturas de 64 × 64, máximo 0,76 en TOMPEI, 0,64 en CDD-CESM, 0,82 en INbreast y 0,94 en CBIS. El de CBIS se revisó a ojo: son mamas distintas, `auditoria_par_cbis.png`.
6. **Corrección de honestidad**: la versión 1 decía que las bases externas no intervinieron en ninguna decisión salvo el umbral.
   **Es falso**: TOMPEI val_ext (168 comparaciones) y CDD-CESM val_ext (63) guiaron decisiones de diseño (inventario N3,
   `docs/capitulo_resultados.md` §6). INbreast solo se evaluó con el sistema congelado. Se declara en *Data integrity* y *Limitations*.
7. **Limitations** (sección IV-I): lo que preguntaría un revisor.
   - Solo validación.
   - TOMPEI guió el diseño.
   - El umbral usa las etiquetas de cada base; la validación cruzada anidada da ≤ 0,002 y el umbral trasladado da lo mismo.
   - Bases pequeñas.
   - TOMPEI comparte fabricante con VinDr.
   - Estilos de anotación distintos.
   - Pseudo-máscaras no revisadas una a una.
   - IoU ≥ 0,1 laxo.
   - Por qué no contornos digitales reales: son las bases de validación. Habría que dejar una base fuera cada vez.
8. **Título** aclarado: "…Using Digital Bounding Boxes and SAM Pseudo-Masks". El detector se entrena con cajas de película y digitales, y el segmentador con contornos de película y pseudo-máscaras digitales.
9. **Tabla I** con sensibilidad a IoU ≥ 0,5: TOMPEI 0,547 → 0,744. En INbreast baja de 0,969 a 0,906, son dos masas, y se dice.
10. **Fuentes revalidadas el 21/11** (primera pasada, sobre 21 fuentes): los 21 trabajos citados resuelven en Crossref o DataCite con su título y año. ACR y OMS no tienen DOI y son las mismas del E1 firmado.
11. **Más fuentes (21/11, a pedido de Pablo)**: de 21 a **77 referencias citadas**. Todas salen de la documentación de la tesis (`novedad.md`, `comparacion_literatura.md`, `estado_del_arte_experimentos.md`) y se revalidaron en Crossref, DataCite o PMLR.
    - Trabajos relacionados queda en cuatro párrafos: detección y conjuntos; generalización entre bases; cascadas y segmentación; supervisión con cajas y SAM.
    - Se citan donde corresponde EfficientNet, FPN, RoI Align, Platt, YOLO, RT-DETR, ResNet, EMA, búsqueda genética, AdaBN, MedSAM, nnU-Net, UNet++, FROC, COCO, Dice, Hausdorff, bootstrap por paciente y las normas ISO.
    - 12 son de editoriales fuera de la lista y llevan la marca para Noel.
    - El detalle está en `fuentes.md`.

## Procedencia de las cifras

| Dónde | Fuente |
|---|---|
| Tablas I y IV, texto de detección y del sistema | `BreastMassFeatureExtraction/outputs/experiments/exp064_e4_saml/val/tabla.md` e `inbreast/val/tabla.md` (regla `propio`) |
| Tabla III, Fig. 5c-d, texto de la Fase 2 | `exp064_e4_saml/dice_condicionado.json` (`TESIS/AUTONOMO/repo/scripts/e3_dice_condicionado.py`; bloques `fase2_mismas_cajas`, `caja_anotada`, `sistema_*`) |
| Tabla II (10 detectores) | `exp057_prueba_unica_saml/val/tabla.md` y `exp059_inbreast/val/tabla.md`; tiempos y parámetros de `exp064_e4_saml/huella.json` |
| Tabla V (huella) | `exp064_e4_saml/huella.json` (`scripts/e3_huella.py`); GFLOPs = 2 × MAC (`torch.utils.flop_counter`); entrenamiento de `docs/reproducir.md` |
| Design rationale | `docs/resultados_tesis.md` §3a (cajas digitales, estilo película), §3c (tamaño del conjunto), §4 (elipse, codificador), §5 (A6 histograma, A7 FDA, H-3 ventana); `PLAN.md` A14 (SAM con caja exacta 0,837 / 0,780; con caja detectada −0,04 a −0,07) y A15 (+0,041); `exp041_factores_digital/tabla.csv` (Mammo-CLIP 0,842 / ImageNet 0,807 en CBIS; 0,688 / 0,719 en TOMPEI) |
| Data integrity | `exp064_e4_saml/auditoria_fuga.json` (`scripts/e3_auditoria_fuga.py`); inventario N3 y validación cruzada anidada del umbral en `docs/capitulo_resultados.md` §6 |
| Comparación con YOLO | `exp048_ultra_digital/tabla_ultra.json`, `exp041_factores_digital/tabla.csv`; H14 en `resultados_tesis.md` §5 |
| Literatura | `docs/comparacion_literatura.md` (todo leído y con DOI comprobado); MassSeg: PDF en `Investigacionpreliminar/papers/` |

## Pendiente

- **Push a GitHub**: el servidor no tiene credenciales. Los commits están en la rama local `entregable3` de `MammographyVLM`. Desde la laptop: `git push origin entregable3`.
- **Firma de Noel** en el Word.
- **INbreast**: confirmar el permiso; hasta entonces sus cifras llevan la marca en el `.tex`.
- **Antes de abrir la prueba**: recongelar el candidato con los 4 detectores (`estado/congelado.json` sigue con los 10).
