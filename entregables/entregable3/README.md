> **Esta es la `version 1`, la vigente** (18/11/2026).

# Entregable 3 — Proyecto Integrador (version 1)

**Autor:** Pablo Jarrín · **Tutor:** Noel Pérez Pérez · **USFQ, 2026**

Paper IEEE de 10 páginas (`latex/main.pdf`), con la misma plantilla y las mismas reglas de Noel que el Entregable 2 v5.
Esta vez la plantilla va completa: abstract, todas las secciones y conclusiones.

## Qué cambia frente al Entregable 2

- **Alcance:** solo detección y segmentación de masas (decisiones del 08/11 y del 15/11). Fuera la descripción BI-RADS y el LLM.
- **Sistema:** cascada adaptada a mamografía digital. 4 Faster R-CNN EfficientNet-B5 (Mammo-CLIP) entrenados con CBIS-DDSM + cajas
  de VinDr-Mammo, y una U-Net EfficientNet-B5 entrenada con contornos de CBIS-DDSM + pseudo-máscaras de SAM ViT-L sobre las cajas de VinDr.
- **4 detectores** (decisión de Pablo del 18/11): `exp042_vd_cut_s11`, `cut_s13`, `cut_s12`, `top3_s4`. Son los 4 mejores, por la
  sensibilidad media de la FROC en CBIS val, de los 6 detectores con VinDr que **nunca** midieron la prueba de CBIS. Así se evita el problema D5,
  porque 3 de los 10 de E_V10 sí la midieron en octubre. La regla se fijó antes de medir la cascada.
- **Bases:** CBIS-DDSM, VinDr-Mammo (solo entrenamiento), TOMPEI-CMMD, CDD-CESM e INbreast (las tres últimas solo como validación externa).

## Todas las cifras son de validación

La prueba única sigue cerrada y el candidato congelado (`estado/congelado.json`, E_V10 + `c_saml`) no se tocó. **Si la tesis pasa a 4 detectores,
hay que recongelar con E_4 antes de abrir la prueba.**

Cifras de INbreast: **[INbreast: permiso en trámite]**, marcado en un comentario del `.tex`.

## Procedencia

| Dónde | Fuente |
|---|---|
| Tabla I, Tabla II, texto de resultados, abstract | `BreastMassFeatureExtraction/outputs/experiments/exp064_e4_saml/val/tabla.md` (CBIS, TOMPEI, CDD-CESM) e `inbreast/val/tabla.md`, regla `propio` (umbral de 1 FP/img en la validación de cada base) |
| "10 detectores: 0,688 / 0,713 / 0,615 / 0,840" | `exp057_prueba_unica_saml/val/tabla.md` y `exp059_inbreast/val/tabla.md` |
| "Subconjuntos: 4 a ≤ 0,003 de 10; 1 pierde 0,015" | `TESIS/AUTONOMO/repo/docs/resultados_tesis.md` §3c (P4, segmentador del campeón) |
| "Con semillas el segmentador es menos seguro" | `resultados_tesis.md` §4 y `capitulo_resultados.md` §1 (+0,009 [−0,001; +0,019] con 6 semillas, E_V10) |
| Bases: recuentos | `docs/capitulo_resultados.md` §2.1, `docs/r2_procedencia.md`; INbreast `avances.md` 16/11 |
| 945 de 989 pseudo-máscaras; recetas; tiempos | `docs/reproducir.md` §3-4 |
| Garrucho 0,765, MassSeg 0,721, Nguyen 0,439, Manolakis | `docs/comparacion_literatura.md` (todas leídas y con DOI comprobado) |
| Figuras | `TESIS/AUTONOMO/repo/scripts/e3_figuras.py` (workflow, FROC, cualitativa; solo validación). Regla de selección de la Fig. 4: la de `p9_figuras.elegir` |
| Evaluación | `TESIS/AUTONOMO/repo/scripts/e4_saml_val.sh` (tmux `e4`, 18/11, 43 min en la GPU 1) |

Referencias nuevas en `biblio.bib`: Kirillov 2023 (SAM), Khaled 2022 (CDD-CESM), Cai 2023 (CMMD; **el primer autor es Cai, no Cui** como
dicen algunos documentos del repo), Kashiwada 2025 (TOMPEI-CMMD, TCIA), Moreira 2012 (INbreast), Maier-Hein 2024, Manolakis 2025 y Nguyen 2026.
BibTeX tomado de doi.org.

## Compilar

`sh "Entregable3/version 1/scripts/compilar_latex_docker.sh"` (Docker, imagen `texlive-ieee:local`). En Overleaf hay que subir `main.tex`, `biblio.bib`,
`IEEEtran.cls` e `images/`.

## Pendiente

- El Word de resumen de actividades para la firma de Noel no se hizo (el script de la v5 es `build_entregable_docx.py`).
- Push a GitHub: el servidor no tiene credenciales. Los commits están en la rama local `entregable3` de `MammographyVLM`.

## Cambios del 18/11 (tarde)

- Redacción con la gramática de MassSeg-Framework (Zambrano et al. 2026): "the proposed framework", "as shown in Fig.", "A detailed description... is provided below",
  "It should be noted that...", párrafo de organización del paper y conclusiones al estilo del artículo.
- Nueva subsección **Comparison with one-stage detectors**: YOLO11-L/X y RT-DETR-X entrenados con los mismos datos. Fuentes: `exp048_ultra_digital/tabla_ultra.json`
  y `exp041_factores_digital/tabla.csv` (sensibilidad a 1 FP/img, acierto por centro); el conjunto mixto H14 sale de `resultados_tesis.md` §3b. No se usan
  las cifras de la reimplementación de MassSeg (exp018) porque se midieron en la prueba de CBIS (octubre).
- **Validación cruzada entre bases** declarada como protocolo: contribución 2, *Training and test sets*, resultados y conclusiones.
- **HD95** explicado en métricas (percentil 95, por qué no el máximo, unidades: 171 px ≈ un lado de la caja; predicción vacía = 724 px) y discutido con IC
  (`exp064_e4_saml/val/tabla.md`). No es comparable con el HD95 de MassSeg (marco de 640 × 640).

## Cambios del 18/11 (noche): por fases, figuras de casos base y huella computacional

- **Método dividido en fases**: Fase 1 detección (EfficientNet-B5 con pesos de Mammo-CLIP, FPN, RPN, cabeza RoI; Platt; WBF; umbral a 1 FP/img,
  con la regla, el porqué y los umbrales de cada base) y Fase 2 segmentación (2a pseudo-etiquetado con SAM ViT-L, paso a paso; 2b U-Net).
- **Dice condicionado a la detección** (Tabla III): Dice sobre las masas halladas por cada sistema, más la diferencia pareada en las masas que hallan
  los dos. Se usa la detección de mayor puntuación que acierta, la misma del Dice de extremo a extremo. Fuente: `exp064_e4_saml/dice_condicionado.json`
  (`scripts/e3_dice_condicionado.py`). **Ojo:** la fila "Dice, masses found" de la versión anterior (0,758 → 0,812 en TOMPEI) usaba la mejor detección
  (cota optimista que mira la anotación). Ya no se usa; la cifra correcta es 0,721 → 0,791.
- **Figuras nuevas** (`scripts/e3_figuras2.py`): `crossdataset.png` (protocolo y Dice por base), `workflow.png` (flujo por fases), `baselines.png`
  (los 74 detectores y la comparación pareada de la segmentación), `differences.png` (casos donde difieren, con regla fija).
- **Corrección en las figuras cualitativas**: el guion P9 dibujaba la línea base con el umbral de CBIS trasladado (regla a). Ahora usa la regla b,
  igual que las tablas (`regla_propia` en `scripts/e3_figuras.py`).
- **Huella computacional** (Tabla V): `exp064_e4_saml/huella.json` (`scripts/e3_huella.py`; 30 imágenes de TOMPEI val_ext, H200 en bf16, CPU con 8 hilos).
  GFLOPs = 2 × MAC (`torch.utils.flop_counter`). MassSeg: su Tabla 3 (2,624 M parámetros; 3,307 GFLOPs).
