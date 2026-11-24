# Diseño H4: qué hace robusto en digital a un detector entrenado en película (13/11/2026)

## Origen
El 13/11 se midió (exp040) que en la fusión del campeón **todas** las masas de validación tienen un candidato, y que a
1 FP/img se pierde el 13 % (CBIS val) y el 18 % (TOMPEI val_ext) solo por el orden de las puntuaciones. Al separar por
miembro en TOMPEI val_ext (sensibilidad a 1 FP/img, vistas fundidas; `exp040`, guion de la bitácora del diario):

| Miembros | CBIS val | TOMPEI val_ext |
|---|---|---|
| Conjunto de 12 (campeón, sin reajuste con máscara) | 0,871 | 0,831 |
| 8 Faster R-CNN | 0,871 | 0,856 |
| 4 Ultralytics (YOLOv11, RT-DETR) | 0,807 | 0,553 |
| Faster R-CNN **con** cajas de VinDr en el entrenamiento (`exp017_g2_05`, `exp022_top3_s2`) | 0,856 / 0,861 | **0,916 / 0,878** |
| Faster R-CNN sin VinDr (6 miembros) | 0,851-0,886 | 0,653-0,847 |

Los dos miembros robustos son exactamente los dos entrenados con `extra_train: vindr_detection_1280`. La validación
de CBIS no distingue entre miembros (0,85-0,89) y por eso el conjunto se eligió sin ver esta diferencia.

## Hipótesis
**H4.** Añadir cajas de masa de mamografía digital (VinDr-Mammo, solo cajas) al entrenamiento del detector en película
(CBIS-DDSM) aumenta la sensibilidad a FP/img fijos en una base digital externa no vista (TOMPEI-CMMD: otra base digital,
con otro procesado) sin coste en CBIS; y un conjunto formado solo por esos detectores mejora el Dice de la cascada en
digital. Sobre el fabricante (corrección del 18/11, `docs/r1_equipo_densidad.md`): CMMD y TOMPEI-CMMD usan GE y Siemens
(Cui 2023), y VinDr es 75 % Siemens, así que no se afirma "otro fabricante" para ellas; CDD-CESM sí lo es respecto a VinDr,
solo a nivel de base (GE y Hologic, Khaled 2022). Ninguna base trae el fabricante por imagen.

Fundamento: Garrucho et al., Artif. Intell. Med. 132, 2022 (DOI 10.1016/j.artmed.2022.102386, verificado en Crossref
el 13/11/2026) muestran que los detectores de masas entrenados en un solo dominio pierden rendimiento en dominios no
vistos y que la diversidad de dominios en el entrenamiento es el factor que más protege. Lo que aquí se mide y no está
en esa referencia: el efecto sobre el **Dice de la cascada** en una base digital externa con máscaras expertas, con el
segmentador entrenado solo en película (tema (a) de `novedad.md`, abierto).

## Confusores conocidos (antes de mirar más datos)
- Los dos miembros con VinDr usan tasa 0,005; los seis sin VinDr del campeón usan 0,01. Control limpio en disco:
  `exp017_g3_04` (EfficientNet-B5 Mammo-CLIP, 0,005, EMA, **sin** VinDr) y `exp017_g0_06` (igual sin EMA).
- Solo 2 modelos: puede ser azar de semilla. En disco hay 2 más de la misma familia nunca evaluados en TOMPEI:
  `exp022_top3_s3` (misma configuración, semilla 3) y `exp017_g3_07` (ratio 2,0, tasa 0,01).
- Se descubrió mirando TOMPEI val_ext. La regla de formación del conjunto se fija por **diseño de entrenamiento**
  (no por rendimiento en TOMPEI) y la confirmación final es `test_ext` (bloqueada; decisión de Pablo).

## Protocolo (exp041, sin entrenar)
Los 60 Faster R-CNN con pesos en disco (exp013, exp017, exp021, exp022: 18 con VinDr, 42 sin; arquitecturas ResNet-50,
EfficientNet-B5 ImageNet y EfficientNet-B5 Mammo-CLIP) se pasan por CBIS val y TOMPEI val_ext con espejo
(`massfeat.autonomo.factores_digital predecir`), y se tabula la sensibilidad a 0,25-2 FP/img (`tabla`).

### Predicciones registradas el 13/11 a las 08:18, antes de tener la tabla
- **P1.** En EfficientNet-B5 Mammo-CLIP, media de TOMPEI sens@1FP con VinDr − sin VinDr > 0,05. Los dos no vistos
  (`exp022_top3_s3`, `exp017_g3_07`) darán cada uno ≥ 0,85.
- **P2.** El signo se repite en ResNet-50 (11 con VinDr frente a 25 sin) y en EfficientNet-B5 ImageNet (2 frente a 4).
- **P3.** Sin coste en CBIS: |diferencia de medias de sens@1FP| < 0,02.
- **P4.** El conjunto E_V = los EfficientNet-B5 Mammo-CLIP con VinDr sin transformación (regla de diseño; pesos
  uniformes, Platt por miembro en CBIS val, WBF con IoU 0,55 y reajuste con máscara como el campeón) mejora el Dice de
  cascada del campeón en TOMPEI val_ext con IC 95 % por paciente que no cruza 0 (umbral trasladado de CBIS val a
  1 FP/img), y en CBIS val no baja más de 0,01.
- **Fracaso.** H4 se rechaza si el control `exp017_g3_04` queda a menos de 0,02 de la media con VinDr, o si los dos no
  vistos quedan por debajo de 0,85. P4 fracasa si el IC cruza 0 en TOMPEI o CBIS baja más de 0,01.

## Si se confirma (siguiente experimento, con entrenamiento)
Entrenar más semillas de la configuración `top3` (y variantes de dosis de VinDr) para un conjunto de 6-8 detectores
película + digital; cada uno ~2,2 h en una GPU (24 épocas, 13 GB). Configuraciones en `configs/experiments/exp042_*`
de este worktree con `skip_test: true`.

## Resultados
**exp041 (13/11, `outputs/experiments/exp041_factores_digital/tabla.csv`, 60 detectores, solo inferencia).**
Sensibilidad a 1 FP/img, CBIS val / TOMPEI val_ext: Mammo-CLIP sin VinDr (13) 0,841 / 0,722, con VinDr (4) 0,851 / 0,887;
EfficientNet ImageNet sin (4) 0,807 / 0,688, con (2) 0,829 / 0,875; ResNet-50 sin (25) 0,809 / 0,662, con (12) 0,827 / 0,840.
Modelo lineal (IC por remuestreo de detectores): VinDr digital +0,202 [+0,182; +0,224] en TOMPEI, +0,017 [+0,005; +0,028]
en CBIS; VinDr con estilo película +0,088 [+0,000; +0,109]. Pares emparejados (5): +0,196 / +0,012.
P1, P2 cumplidas; P3 cumplida salvo ImageNet (+0,022, a favor). P4: ver diario del 13/11.

Límites: los 60 detectores comparten datos y muchos la semilla; el IC refleja variación entre detectores, no entre
pacientes; TOMPEI val_ext (614 imágenes, 320 masas) es una sola base digital y se usó para descubrir el efecto.
