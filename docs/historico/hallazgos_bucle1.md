# Hallazgos y aprendizajes del bucle 1 (20-21/10/2026)

Bucle de optimización de la segmentación de masas y del embedding para el VLM:
exp005 a exp010, más la evaluación de exp001, exp003 y exp004. Cerrado por el
criterio fijado de antemano: dos rondas seguidas sin mejora en validación.

Informe visual: `informe-experimentos-21-10.html` (raíz del proyecto).
Bitácora: `avances.md`, entradas del 20/10 y el 21/10.

---

## 1. Resumen en cinco líneas

1. **Segmentador ganador: U-Net / ConvNeXt-T.** La mejora sobre la base es real
   pero pequeña (+0,005 de Dice desplazado y +0,014 de F1 de borde, 3 semillas).
   Ganar más ahí ya no cambia nada.
2. **En el escenario realista el cuello de botella es la detección.** La cascada
   detector → segmentador da un Dice de 0,640, frente a 0,838 con la caja
   anotada; el 21 % de masas que el detector no encuentra explica casi toda la
   diferencia.
3. **El detector no falla por tamaño sino por sutileza:** encuentra el 92 % de
   las masas obvias y el 21 % de las más sutiles.
4. **El mejor embedding para el LLM es DINOv2 con promedio dentro de la máscara,
   más cabezas de forma y margen calibradas** (forma 0,465, margen 0,506 en la
   prueba). El techo sigue siendo bajo.
5. **Seg-Grad-CAM no es una explicación fiel**, salvo en los modelos con
   preentrenamiento en mamografía (Mammo-CLIP). La oclusión sí lo es.

---

## 2. Qué se hizo

| Experimento | Pregunta | Escala |
|---|---|---|
| exp005 | ¿Qué segmentador delinea mejor, y en qué se apoya? | 3 rondas, 29 modelos, 3 semillas por candidato |
| exp006 | ¿Qué familia de embedding conserva más forma y margen? | 9 representaciones, validación cruzada 5×5 |
| exp007 | ¿Cómo agrupar el embedding (máscara, contorno, sectores, capas)? | 9 variantes sobre DINOv2 |
| exp008 | ¿Entrenar la representación sube el techo? | 6 variantes, 3 semillas en las mejores |
| exp009 | ¿Cuánto Dice queda sin regalar la ubicación de la masa? | Cascada completa en CBIS-DDSM |
| exp010 | ¿Se puede mejorar el detector de la cascada? | 4 variantes |

**Protocolo común a todo el bucle**

- Partición de exp002: la prueba oficial de CBIS-DDSM y la validación agrupada
  por paciente.
- **Las decisiones se toman en validación; la prueba solo se informa.**
- Época elegida por el **Dice con la ventana desplazada al azar**, no el centrado.
- Cada segmentador sale con Dice, contorno (HD95, F1 de borde a 3 px),
  explicabilidad con fidelidad y sonda del embedding.
- Un candidato no se declara mejor hasta superar la variación entre 3 semillas.

---

## 3. Hallazgos

Cada hallazgo indica su evidencia, cuánta confianza merece y qué implica.

### H1 · El Dice habitual a nivel de ROI casi no distingue modelos

- **Evidencia.** Un círculo de tamaño fijo que no mira la imagen saca 0,811 de
  Dice con la ventana centrada (exp002). Al desplazar la ventana, el círculo cae
  a 0,477 y los modelos se mantienen en 0,82-0,84.
- **Confianza:** alta.
- **Implicación.** Todo Dice a nivel de ROI se informa junto al Dice desplazado
  o al control del círculo. La selección de modelos usa el desplazado.

### H2 · La arquitectura del segmentador importa poco; ConvNeXt-T es la mejor opción

| Familia (3 semillas) | Dice desplazado (val.) | F1 de borde (val.) | Dice desplazado (prueba) | F1 de borde (prueba) |
|---|---|---|---|---|
| ResNet-34 (base) | 0,836 ± 0,002 | 0,276 ± 0,013 | 0,818 ± 0,005 | 0,261 ± 0,016 |
| EfficientNet-B5 ImageNet | 0,842 ± 0,002 | 0,251 ± 0,018 | 0,825 ± 0,002 | 0,242 ± 0,008 |
| EfficientNet-B2 Mammo-CLIP | 0,843 ± 0,003 | 0,262 ± 0,018 | 0,822 ± 0,006 | 0,253 ± 0,017 |
| **ConvNeXt-T** | 0,841 ± 0,001 | **0,290 ± 0,010** | **0,832 ± 0,002** | **0,284 ± 0,013** |
| ConvNeXt-S | 0,842 ± 0,002 | 0,286 ± 0,003 | 0,834 ± 0,005 | 0,281 ± 0,004 |
| ConvNeXt-T + pérdida de borde | 0,843 ± 0,001 | 0,287 ± 0,007 | 0,830 ± 0,003 | 0,278 ± 0,005 |

- **Confianza:** media-alta. Las diferencias superan la variación entre
  semillas, pero son de milésimas.
- **Implicación.** ConvNeXt-T es el segmentador de referencia. Lo que más mejora
  es el contorno, que es lo que importa para forma y margen.

### H3 · La mayoría de los "trucos" de entrenamiento no ayudan

Ronda 1, una semilla; base 0,834 de Dice desplazado en validación:

| Variante | Dice desplazado | Lectura |
|---|---|---|
| Focal-Tversky | 0,834 | Igual; empeora la sonda de margen (0,352) |
| Pérdida de borde (Kervadec) | 0,836 | Igual |
| Aumentación fuerte | 0,836 | Igual |
| TTA (volteos en inferencia) | 0,841 | +0,007 gratis, sin reentrenar |
| Multitarea (forma y margen) | 0,817-0,826 | Peor en Dice, mejor en embedding |

- **Confianza:** media. Son de una semilla, pero ninguna se acerca a una mejora
  que justifique repetirla.
- **Implicación.** Usar TTA en inferencia; descartar el resto.

### H4 · En el escenario realista, el cuello de botella es la detección

Cascada en la prueba de CBIS-DDSM: 361 mamografías y 378 masas, umbral fijado en
validación.

| Cifra | ConvNeXt-T | ResNet-34 |
|---|---|---|
| Dice con la caja anotada (oráculo) | 0,838 | 0,831 |
| Dice oráculo, solo masas detectadas | 0,862 | 0,854 |
| Dice de cascada, solo detectadas | 0,814 | 0,809 |
| **Dice de cascada, todas las masas** | **0,640** | 0,636 |

| Punto de operación | FP/imagen en prueba | Sensibilidad | Dice de cascada |
|---|---|---|---|
| ≤ 1 FP/imagen | 1,12 | 0,786 | 0,640 |
| ≤ 2 FP/imagen | 2,25 | 0,847 | 0,679 |
| ≤ 4 FP/imagen | 4,39 | 0,881 | 0,702 |

- **Lectura.** Delinear desde una caja predicha cuesta 0,05 de Dice; las masas
  no detectadas cuestan 0,17-0,22. El mejor segmentador mueve la cascada solo
  +0,004.
- **Confianza:** alta en la conclusión cualitativa. Las cifras son de un solo
  detector.
- **Implicación.** El esfuerzo se mueve al detector.

### H5 · El detector pierde masas sutiles, no pequeñas

Sensibilidad a ≤1 FP/imagen sobre las 378 masas de prueba:

| Factor | Valores |
|---|---|
| Sutileza 1 → 5 | 0,214 (14) · 0,659 (41) · 0,673 (101) · 0,846 (78) · 0,924 (144) |
| Patología | benignas 0,745 · malignas 0,850 |
| Densidad 1 → 4 | 0,940 · 0,779 · 0,714 · 0,818 |
| Tamaño (cuartiles, de menor a mayor) | 0,833 · 0,742 · 0,811 · 0,755 |
| Vista | CC 0,819 · MLO 0,756 |

- **Confianza:** media. Los subgrupos son pequeños (sutileza 1: 14 masas).
- **Implicación.** Subir la resolución no es la solución, y exp010 lo confirma.
  Hacen falta más ejemplos de masas sutiles, o información que use el
  radiólogo: comparar con la otra mama y con la otra vista.

### H6 · Ninguna variante del detector mejoró, y todas sobreajustan pronto

| Detector (CBIS) | Mejor sensibilidad media (val.) | Época elegida | Sensibilidad a 1 FP (prueba) |
|---|---|---|---|
| Faster R-CNN, 1.536 px (base) | **0,797** | 7 de 24 | 0,773 |
| Faster R-CNN v2 | 0,795 | 4 | 0,778 |
| Variación de escala | 0,796 | 5 | 0,780 |
| 2.048 px | 0,762 | 2 | 0,746 |
| v2 + escala + 2.048 | 0,752 | 16 | 0,722 |

- **Confianza:** media (una semilla por variante).
- **Implicación.** Con 1.043 mamografías de entrenamiento, el límite **parece**
  ser la cantidad de datos. Es una hipótesis: se pone a prueba con las curvas de
  aprendizaje del bucle 2.

### H7 · DINOv2 es el mejor embedding congelado; Mammo-CLIP no gana

exp006, validación cruzada 5×5 agrupada por paciente, máscara anotada:

| Representación | Forma (0,25) | Margen (0,20) | Malignidad (0,50) |
|---|---|---|---|
| **DINOv2, promedio en máscara** | **0,436** | **0,467** | **0,766** |
| DINOv2, token CLS | 0,395 | 0,439 | 0,741 |
| Mammo-CLIP B5, máscara | 0,378 | 0,394 | 0,699 |
| ResNet-50 ImageNet | 0,330 | 0,316 | 0,632 |
| Descriptores explícitos | 0,322 | 0,331 | 0,631 |

- **Confianza:** alta en el orden (los intervalos de la diferencia excluyen el
  cero).
- **Implicación.** DINOv2 con promedio en máscara es la representación de
  partida. Que Mammo-CLIP no gane tiene una hipótesis sin comprobar: se
  preentrenó con mamografías completas, no con recortes de una masa.

### H8 · Agrupar por contorno o por sectores no ayuda (resultado negativo)

- **Evidencia (exp007).** Ninguna de 9 variantes supera el promedio en máscara.
  Los 8 sectores incluso bajan el margen (−0,030). Las 4 capas dan +0,027 en
  margen, sin significación. Tamaño (S, B, L) y resolución no importan.
- **Confianza:** media. Vale para una sonda lineal; un proyector no lineal del
  VLM podría aprovechar los sectores.
- **Implicación.** Se descarta la hipótesis inicial de `embedding_vlm.md` en este
  régimen.

### H9 · Entrenar cabezas sobre DINOv2 congelado sube +0,03; ajustar el ViT no aporta más

exp008, prueba con la máscara **predicha** por el segmentador:

| Variante | Forma | Margen | Malignidad | ECE calibrado |
|---|---|---|---|---|
| Congelado + sonda lineal | 0,433 | 0,472 | 0,743 | — |
| **Congelado + cabezas (3 semillas)** | **0,465 ± 0,004** | **0,506 ± 0,011** | 0,769 | 0,068 |
| Ajuste completo (3 semillas) | 0,470 ± 0,012 | 0,499 ± 0,022 | 0,755 | 0,060 |

- **Confianza:** media-alta en el +0,03. El intervalo de la propia prueba
  (±0,05) sigue siendo ancho.
- **Implicación.** Recomendación para los hallazgos estructurados: DINOv2
  congelado + cabezas calibradas por temperatura. Es barato (4 min) y estable.
  Usar la máscara predicha en lugar de la anotada no cuesta nada.

### H10 · Seg-Grad-CAM no es fiel, salvo con preentrenamiento en mamografía

Fidelidad por borrado, media de 3 semillas: positivo significa que el mapa
señala lo que sostiene la predicción.

| Familia | Oclusión | Seg-Grad-CAM (decodificador) |
|---|---|---|
| ResNet-34 | +0,041 | −0,024 |
| ConvNeXt-T | +0,003 | −0,020 |
| EfficientNet-B5 ImageNet | +0,015 | −0,039 |
| **EfficientNet-B2 Mammo-CLIP** | **+0,118** | **+0,077** |

- **Confianza:** media-alta. Es estable en 3 semillas, pero es un solo
  codificador de Mammo-CLIP.
- **Implicación para la tesis.** Un mapa de Grad-CAM que "cae sobre la masa" no
  demuestra que el modelo dependa de ella. El preentrenamiento de dominio no
  mejora el Dice, pero sí hace la decisión más verificable. En exp008, la
  cabeza de margen mira la masa, no específicamente su contorno.

### Relación con el estado del arte

Detalle y referencias verificadas en `docs/estado_del_arte_experimentos.md`.

- **H2 y el preentrenamiento:** coherentes con Raghu et al. (NeurIPS 2019), que
  hallaron poco beneficio de la transferencia desde ImageNet en imagen médica.
- **H10:** extiende a segmentación de mamografía las advertencias de Adebayo et
  al. (NeurIPS 2018) y Hooker et al. (NeurIPS 2019) sobre mapas de saliencia que
  no superan al azar. La fidelidad por borrado sigue a Petsiuk et al. (BMVC 2018).
- **H7:** DINOv2 (Oquab et al., TMLR 2024) supera a Mammo-CLIP (Ghosh et al.,
  MICCAI 2024) en forma y margen. Ningún trabajo revisado medía esa pregunta.
- **H4-H6:** la cascada sigue la línea de los pipelines de detección +
  segmentación de Dhungel et al. (MedIA 2017) y MassSeg-Framework (grupo, 2026).
  Con MassSeg no se comparan cifras: protocolos distintos.

---

## 4. Aprendizajes de método

1. **Medir el ruido antes de declarar ganadores.** En la ronda 1, con una
   semilla, la sonda del embedding variaba ±0,05 entre modelos casi idénticos.
   Desde la ronda 2, los candidatos se repiten con 3 semillas.
2. **Decidir en validación, informar la prueba.** La validación (202 masas)
   sobrestimó la prueba en 0,05-0,10 cuando se ajustaba el ViT.
3. **Las métricas se verifican antes de creerlas.** En el bucle aparecieron
   tres errores míos, los tres detectados porque una cifra no cuadraba:
   - **FROC.** Una sensibilidad de 1,0 venía de masas sin detección que
     contaban como halladas. Está corregido y cubierto por una prueba.
   - **Fidelidad.** Comparar contra un borrado de píxeles sueltos al azar
     hundía cualquier predicción. La referencia ahora es un mapa aleatorio
     suavizado.
   - **Resúmenes de la cascada.** Se sobrescribían entre puntos de operación.
     Ahora el nombre del fichero lleva el punto de operación.
4. **Los resultados negativos se registran igual que los positivos:** exp007
   (agrupamiento), exp010 (detector) y la multitarea.
5. **Servidor compartido.** El despachador espera memoria libre y reparte las
   corridas; ningún trabajo falló por memoria en el bucle.
6. **Seguridad de pesos descargados.** El pickle de Mammo-CLIP se revisó antes
   de cargarlo y se cargó con `weights_only`.

---

## 5. Limitaciones

- **Sin negativas en CBIS-DDSM.** El subconjunto de masas no trae mamografías
  sin lesión: los FP por imagen de la cascada solo se miden en imágenes con masa.
- **Techo de las etiquetas.** El techo de forma y margen mezcla la capacidad de
  la representación con la variabilidad entre lectores de CBIS-DDSM, que no se
  ha medido.
- **Diferencias pequeñas.** Las de segmentación son de milésimas: con otra
  partición podrían cambiar de orden.
- **Un solo detector.** Todas las cifras de la cascada salen de un detector y
  una semilla.
- **Licencia de Mammo-CLIP** (CC BY-NC-SA 4.0), sin confirmar con Noel.
- **Literatura.** No se compara con cifras publicadas sin verificar antes su
  protocolo.

---

## 6. Decisiones que quedan fijadas

| Pieza | Decisión |
|---|---|
| Segmentador | U-Net / ConvNeXt-T (`exp005/r1_enc_convnext_t`), con TTA |
| Selección de modelos | Dice con ventana desplazada en validación; 3 semillas para declarar ganador |
| Embedding | DINOv2 ViT-B/14 congelado, promedio de tokens en la máscara predicha |
| Hallazgos estructurados | Cabezas lineales de forma, margen y malignidad, calibradas por temperatura |
| Explicabilidad | Oclusión con fidelidad por borrado; Grad-CAM solo acompañado de su fidelidad |
| Métrica realista | Dice de la cascada contando 0 las masas no detectadas |

---

## 7. Qué queda abierto → bucle 2

1. **¿Más muestras ayudan?** Curvas de aprendizaje del detector y del
   segmentador (25-100 % del entrenamiento). Si la curva sigue subiendo,
   entrenar con VinDr-Mammo + CBIS-DDSM juntos.
2. **Filtro de falsos positivos.** Operar el detector a 4 FP/imagen (88 % de
   masas halladas) y filtrar las candidatas con DINOv2 + clasificador.
3. **Backbone preentrenado en mamografía para el detector** (Mammo-CLIP).
4. Más adelante: contexto bilateral y entre vistas, y la evaluación OE4 slot a
   slot con el LLM.
