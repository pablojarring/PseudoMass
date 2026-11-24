# Prototipo para presentar a Noel (borrador del 16/11/2026)

**Estado de las cifras: todas son de validación.** La prueba oficial sigue cerrada y se abrirá una sola vez.
Sirven como prueba de concepto, no como resultado final.

## 1. La idea en cuatro frases

1. Las bases públicas con contorno de la masa (CBIS-DDSM) son de película escaneada; los hospitales usan mamografía digital.
2. Un sistema entrenado solo con película pierde calidad en digital, y medimos dónde: casi toda la pérdida está en el detector.
3. Las bases digitales públicas grandes (VinDr-Mammo) traen cajas pero no contornos. Proponemos usarlas así: las cajas
   entrenan al detector directamente, y para el segmentador un modelo fundacional (SAM ViT-L) convierte cada caja en un
   contorno aproximado.
4. Resultado: en dos bases digitales que el sistema nunca vio al entrenar, mejora la detección y la segmentación, sin
   perder en película.

## 2. El sistema (etapas numeradas, como pide el formato de la figura de flujo)

1. **Entrada**: mamografía completa, reescalada a 1.536 px de lado largo.
2. **Detección**
   - 2.1 Diez detectores Faster R-CNN entrenados con CBIS-DDSM (película) más las cajas de masa de VinDr-Mammo (digital).
   - 2.2 Fusión de las cajas de los diez (WBF) y umbral fijado para 1 falso positivo por imagen.
3. **Segmentación**
   - 3.1 Recorte de una ventana de 3 veces el lado de la caja detectada, a 512 × 512 px.
   - 3.2 U-Net entrenada con los contornos de CBIS-DDSM más los contornos aproximados que SAM ViT-L genera en las cajas
     de VinDr-Mammo (conjunto de 4 semillas).
4. **Salida**: caja, puntuación y contorno de cada masa.

Línea base de comparación: el mismo esquema entrenado solo con película (12 detectores + U-Net).

## 3. Por qué cada pieza (cada decisión tiene su comparación controlada)

| Pregunta | Comparación | Resultado en digital (TOMPEI-CMMD, validación) |
|---|---|---|
| ¿Dónde se pierde al pasar a digital? | Cambiar solo el detector, luego solo el segmentador | Detector +0,091 [+0,066; +0,116] de Dice; segmentador +0,029 [+0,022; +0,037] |
| ¿Sirven las cajas digitales? | 15 detectores con VinDr frente a 42 sin VinDr | Sensibilidad a 1 FP/img: 0,874 frente a 0,683 (+0,191 [+0,171; +0,211]) |
| ¿Es por ser digitales o por ser más datos? | Las mismas cajas convertidas a aspecto de película (3 detectores) | El efecto baja a +0,071 [+0,043; +0,101] |
| ¿Hacen falta diez detectores? | Subconjuntos de 1, 2, 4, 6 y 10 | Con 4 se queda a 0,003 o menos de los 10; uno solo pierde unas 0,015 |
| ¿Aporta SAM o basta cualquier contorno? | Contorno de SAM frente a una elipse dentro de la caja | SAM +0,045 [+0,031; +0,060] sobre la elipse |

Límite a declarar: el aporte del segmentador con SAM ViT-L es pequeño y, con 4 semillas, su intervalo toca el cero en el
sistema completo (+0,011 [−0,001; +0,022]). El aporte firme es el del detector.

## 4. Métricas (y por qué estas)

- **Detección: curva FROC.** Sensibilidad (porcentaje de masas halladas) cuando se permite un número fijo de falsas alarmas
  por imagen. Es la métrica habitual en detección de lesiones en mamografía; seguimos la convención de Garrucho et al. 2022
  (10.1016/j.artmed.2022.102386): sensibilidad a 0,75 FP/imagen, acierto si la caja solapa con IoU ≥ 0,1, y área bajo la FROC
  entre 0 y 1 FP/imagen.
- **Sistema completo: Dice de extremo a extremo.** Solape entre el contorno predicho y el anotado, contando como 0 las masas
  que el detector no halló. Es la versión estricta: la mayoría de trabajos reporta el Dice solo de masas ya recortadas.
- **Complementarias**: Dice de las masas halladas (lo comparable con la literatura de segmentación), distancia de Hausdorff
  al 95 % (error del borde), mAP50 y mAP50-95 (comparables con trabajos de detección de objetos).
- Todas con intervalo de confianza al 95 % remuestreando pacientes. Elegir overlap + borde sigue la recomendación de
  Maier-Hein et al., *Nature Methods* 2024 (10.1038/s41592-023-02151-z).
- **No se usa AUC-ROC**: mide clasificación (benigno/maligno, o cáncer sí/no por imagen), y este trabajo no clasifica.

## 5. Resultados de validación (línea base → propuesto)

| Métrica | CBIS-DDSM val (película, 202 masas) | TOMPEI-CMMD (digital, 320 masas) | CDD-CESM (digital, 42 masas) |
|---|---|---|---|
| Sensibilidad a 0,75 FP/img (IoU ≥ 0,1) | 0,851 → 0,847 | 0,741 → **0,859** | 0,810 → 0,857 |
| Sensibilidad a 1 FP/img (IoU ≥ 0,1) | 0,871 → 0,871 | 0,794 → **0,903** | 0,833 → 0,881 |
| Área bajo la FROC, 0 a 1 FP/img | 0,763 → 0,763 | 0,610 → **0,772** | 0,680 → 0,751 |
| mAP50 | 0,651 → 0,651 | 0,358 → **0,541** | 0,281 → 0,375 |
| mAP50-95 | 0,265 → 0,257 | 0,143 → **0,243** | 0,125 → 0,180 |
| Dice de extremo a extremo (no hallada = 0) | 0,690 → 0,688 | 0,593 → **0,713** | 0,556 → 0,615 |
| Dice de las masas halladas | 0,807 → 0,805 | 0,758 → **0,814** | 0,707 → 0,747 |
| HD95 de las halladas (px de la ventana de 512) | 55,5 → 56,3 | 95,5 → **69,7** | 117,2 → 99,4 |

Diferencia de Dice de extremo a extremo, con IC 95 % por paciente: CBIS −0,002 [−0,020; +0,016]; TOMPEI +0,120
[+0,094; +0,147]; CDD-CESM +0,059 [+0,029; +0,095]. En negrita, diferencias cuyo intervalo no incluye el cero.
Origen de cada cifra: `docs/resultados_tesis.md` §2b, §2c y §3.

### 5b. INbreast (digital, validación: 32 masas de 15 pacientes) [INbreast: permiso en trámite]

Los mismos sistemas, ya fijados, sin entrenar ni ajustar nada con INbreast. Origen: `exp059_inbreast/val/tabla.md`.

| Métrica | Línea base → propuesto |
|---|---|
| Sensibilidad a 0,75 y a 1 FP/img (IoU ≥ 0,1) | 0,969 → 0,969 |
| Área bajo la FROC, 0 a 1 FP/img | 0,905 → 0,957 |
| mAP50 / mAP50-95 | 0,843 → 0,839 / 0,426 → 0,495 |
| Dice de extremo a extremo | 0,805 → **0,840** (+0,035 [+0,009; +0,070]) |
| Dice de las masas halladas | 0,840 → 0,876 |
| HD95 de las halladas (px) | 43,8 → 31,9 |

Es una base fácil para la detección (casi todas las masas se hallan con los dos sistemas); la mejora viene sobre todo del
contorno. Con el criterio estricto de caja (IoU ≥ 0,5) el propuesto halla 0,906 frente a 0,969: son dos masas de diferencia
y los intervalos se solapan. Con 32 masas, todo esto es indicativo.

## 6. Frente a la literatura (qué se puede decir y qué no)

- Garrucho et al. 2022 (generalización entre fabricantes, solo detección, datos de acceso restringido): 0,765 de
  sensibilidad a 0,75 FP/img en su base externa difícil (BCDR). Nosotros, en la misma convención, 0,859 y 0,857 en dos
  bases digitales externas. **No es la misma base**: es referencia de orden de magnitud, no una victoria.
- MassSeg (Zambrano et al. 2026): Dice 0,700 en CBIS y 0,721 en INbreast, entrenando y evaluando dentro de cada base, con
  partición no publicada. En nuestra validación de INbreast, sin haber entrenado con ella, el Dice de extremo a extremo es
  0,840; no son las mismas imágenes, así que la comparación en regla espera a la prueba (83 masas de INbreast y CBIS test).
- No se afirma "supera el estado del arte" hasta abrir la prueba.

## 7. Qué falta

1. Abrir la prueba única (CBIS test, TOMPEI y CDD-CESM 70 %) y reportar lo que salga.
2. INbreast como cuarta base de la prueba (83 masas reservadas) y confirmar el permiso de uso.
3. Tabla de lo que se probó y no funcionó (21 filas, ya escrita en `docs/resultados_tesis.md` §5): va en la tesis.
