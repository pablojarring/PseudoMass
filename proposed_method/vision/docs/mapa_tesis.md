# Mapa de la tesis (estado al 12/11/2026, ronda de las 14:45)

Solo validación (CBIS `val`, TOMPEI-CMMD `val_ext`). Ninguna cifra de prueba. IC 95 % por pacientes.

## 1. Afirmación que hoy se puede sostener

> Una cascada detector (conjunto de 12, WBF; 2 de los 12 con cajas de VinDr en el entrenamiento, el resto **solo con película
> digitalizada**, CBIS-DDSM) + segmentador (U-Net ConvNeXt-T) conserva la sensibilidad en mamografía **digital** externa sin reentrenar (87,5 % frente
> a 87,1 %, con 1,38 en vez de 1,0 FP/img) y pierde 0,03 de Dice de cascada (0,670 frente a 0,703). La pérdida está
> localizada: no es estilo de anotación ni registro ni tamaño de caja, sino masas de bajo contraste.

Es una afirmación de **caracterización y diagnóstico**, no todavía de método que supere al estado del arte.

**Nota de lectura (16/11): qué es cada cifra del campeón en TOMPEI val_ext.** Hay una sola cascada (campeón: 12 detectores + U-Net ConvNeXt-T,
320 masas) y tres cifras de Dice de cascada según la métrica y la regla de umbral. Regla (a): umbral de 1 FP/img de CBIS val trasladado a la
base (da 1,38 FP/img en TOMPEI); regla (b): umbral de 1 FP/img calculado en la validación de cada base. En CBIS val las dos reglas coinciden.
- **0,670** = *mejor detección* de cada masa (mira la anotación para elegir la caja; es una cota, no desplegable), regla (a). Es la cifra de la §1.
- **0,624** = *mayor puntuación* (emparejada por centro con la anotación; no es el Dice de un sistema desplegado: ver nota al final de esta lista), regla (a). Es el "campeón" de las comparaciones de las §6-§8 y de la comparación registrada.
- **0,593** = *mayor puntuación*, regla (b). Es el campeón del cuadro del capítulo (misma regla que el candidato). El *mejor detección* con la
  regla (b) es 0,623 (el "0,623" de la §1b y §1c).
- **Qué es "mayor puntuación" y qué no** (redacción de `docs/capitulo_metodos.md` §4.2): el emparejamiento es por centro con la anotación, como en toda
  evaluación por lesión; dentro de las detecciones por encima del umbral se toma la de mayor puntuación, sin elegir por Dice; las falsas alarmas no bajan el
  Dice y se miden con FP/img. No es el Dice de un sistema desplegado que segmenta lo que detecta sin conocer la anotación.
Origen: `exp055_prueba_unica/val/tabla.json` (copiado en `docs/resultados_tesis.md` §1, filas campeón (a) y (b); `[mayor puntuación, mejor detección]`
= 0,624 / 0,670 y 0,593 / 0,623). Dos cifras solo se pueden restar si tienen la misma métrica y la misma regla.

## 1b. Afirmación candidata desde el 13/11/2026 (pendiente de confirmación fuera de TOMPEI val_ext)
**Añadir cajas de masa de mamografía digital (VinDr-Mammo, sin máscaras) al entrenamiento en película del detector es lo que hace que la
cascada se sostenga en una base digital externa no vista.** Evidencia (validación; `docs/diseno_detector_digital.md`, exp041):
- 60 Faster R-CNN, tres arquitecturas (cifras recalculadas el 16/11 desde `exp041_factores_digital/tabla.csv`, `docs/resultados_tesis.md` §3a; sensibilidad
  a 1 FP/img, IC por bootstrap sobre detectores): con VinDr y aspecto digital (15 frente a 42 sin VinDr) **+0,191 [+0,171; +0,211]** en TOMPEI val_ext sin ajustar,
  **+0,192 [+0,172; +0,212]** ajustado por arquitectura; contando las 18 configuraciones con VinDr (incluye 3 en estilo película) +0,171 [+0,141; +0,199].
  En CBIS val +0,017 [+0,006; +0,027] (aspecto digital) y +0,014 [+0,003; +0,024] (las 18). Con VinDr en estilo película, +0,071 sin ajustar y +0,088
  ajustado: importa el aspecto digital. (La ronda del 13/11 publicó **+0,202 [+0,182; +0,224]**, y +0,017 en CBIS, con un modelo lineal con más
  factores —Cutout, tasa de aprendizaje, EMA— que **no está guardado en ningún archivo**; no se cita. Con el mismo contraste y las mismas filas, lo
  que sale de un archivo es 0,01 a 0,03 menos.)
- Conjunto de 4 detectores con VinDr frente al campeón de 12: Dice de cascada en TOMPEI val_ext 0,741 frente a 0,670 (+0,071 [+0,052; +0,092]);
  a 1 FP/img en ambas, 0,711 frente a 0,623 (+0,088 [+0,064; +0,114]); CBIS val −0,010 [−0,033; +0,012] (`conjuntos_p4.json`).
- La validación en película no predice la robustez digital (correlación 0,50 entre detectores): el campeón se eligió a ciegas de esto.

Falta: (1) confirmación en `test_ext` de TOMPEI (una sola vez) y en una segunda base digital (CDD-CESM); (2) conjunto de 10 (exp042);
(3) el segmentador sigue siendo de película (Dice de las halladas 0,78 en TOMPEI). Riesgos ante un tribunal: el efecto se descubrió en
TOMPEI val_ext (mitigado con predicciones registradas y detectores no vistos); el beneficio del entrenamiento multidominio ya está
descrito para detección (Garrucho et al., 2022, DOI 10.1016/j.artmed.2022.102386): lo propio es medirlo en Dice de cascada con máscaras
expertas en digital externo y el control de estilo; el umbral no se traslada entre dominios (1,94 frente a 1,38 FP/img).

### 1c. Actualización 13/11/2026, ronda de las 14:30 (réplica y segunda base digital)
- **Réplica con detectores nuevos** (exp042, entrenados después de registrar la predicción): los 6 dan sens. a 1 FP/img de 0,875-0,897 en
  TOMPEI val_ext; su conjunto solo (E_V6n) da +0,084 [+0,061; +0,109] de Dice de cascada frente al campeón. El conjunto de 10 (E_V10):
  TOMPEI **0,709 frente a 0,623 (+0,086 [+0,063; +0,111])**, CBIS val **0,705 frente a 0,703 (+0,002 [−0,017; +0,021])**
  (`exp041_factores_digital/conjuntos_v10.json`). Ya no hay coste en película. E_V10 no supera a E_V en digital (0,709 frente a 0,711).
- **Segunda base digital, CDD-CESM val_ext** (exp047; baja energía, 121 imágenes, 42 masas, otra población y otro formato): E_V10 − campeón
  **+0,034 [+0,019; +0,050]** (0,657 frente a 0,623). La sensibilidad a 1 FP/img es idéntica (0,881): aquí la ganancia es de Dice de las
  masas halladas (0,707 → 0,745), no de masas recuperadas. El efecto se confirma en dirección, es menor y el mecanismo difiere.
- **Mecanismo** (exp043, sin entrenar): re-estimar BatchNorm en digital (AdaBN) da +0,088 [+0,049; +0,130] a detectores de solo película y
  +0,006 a los entrenados con VinDr; una curva tonal en S da +0,053 [+0,015; +0,093] y 0. Parte de la brecha es de estadísticas de activación y
  de curva tonal, y las cajas digitales la absorben. FDA empeora (−0,09 a −0,26).
- **Riesgos nuevos**: (a) en CDD-CESM solo se usan imágenes con hallazgo inequívoco de masa (129 de 310 con masa): selección documentada pero
  discutible; (b) val_ext de CDD-CESM es pequeña; `test_ext` (176 masas) y la de TOMPEI siguen sin tocar; (c) el segmentador sigue siendo el
  límite en digital (Dice de halladas 0,78 en TOMPEI, 0,745 en CDD-CESM).

## 2. Evidencia (cifra → origen)

| Cifra | Valor | Origen |
|---|---|---|
| Dice cascada CBIS val, todas / halladas | 0,703 [0,660; 0,741] / 0,807 | `estado/campeon.json`, exp030 |
| Ídem con la detección de mayor puntuación (emparejada por centro con la anotación) | 0,690 | exp030 |
| Dice cascada TOMPEI val_ext (umbral de CBIS) | 0,670 [0,636; 0,704]; mayor puntuación 0,624 | exp028, exp030 |
| Caja anotada (solo segmentador del campeón; ventana 3×) | CBIS 0,841; TOMPEI 0,780. **Con `c_saml` (candidato oficial) 0,821 (CBIS) y 0,811 (TOMPEI)**: mismas condiciones (ventana de 3 veces el lado de la caja anotada, `oraculo_3`, mismas 202 y 320 masas), otro segmentador; en el mismo archivo el campeón da 0,841 / 0,780, de modo que `c_saml` − campeón es −0,021 [−0,033; −0,009] en CBIS y +0,030 [+0,022; +0,040] en TOMPEI. No es contradicción: con caja exacta `c_saml` pierde algo en película y gana en digital, y la cascada con caja detectada en CBIS no se mueve (−0,002) | exp031 (0,841; 0,780); `exp055_prueba_unica_saml/val/ev10_propio/evaluar_seg.json` (los cuatro) |
| Optimismo por ajustar Platt + umbral en validación | −0,001 (ninguno) | exp030 anidada |
| Fugas por paciente | 0 | `docs/auditoria.md` |
| Estilo de anotación (dilatar/erosionar, CV) | +0,003 en TOMPEI | exp035 |
| Dice por cuartil de contraste (caja anotada) | TOMPEI 0,715 → 0,830; CBIS 0,822 → 0,842 | exp031 |

## 3. Lo que se probó y no funcionó (se reporta igual)

| Idea | Resultado en cascada | Exp. |
|---|---|---|
| Motor evolutivo de la cascada sin entrenar (T1) | CBIS val, frente al campeón: `motor_exp026` −0,006 [−0,021; +0,009]; `motor_exp025` −0,011 [−0,036; +0,013]. (El +0,003 [−0,001; +0,007] que se citaba aquí no es del motor: es el barrido de segmentación de exp027, +0,0028 [−0,0014; +0,0070]) | exp025-026 (motor); exp027 (barrido) |
| Normalizar intensidad en inferencia (gamma, igualar, desenfoque) | ≤ 0 | exp031 |
| Re-ventaneo con la máscara (campeón y modelo robusto) | −0,005 a −0,007 | exp032, exp037 |
| Fluctuación de escala (H1, 2 semillas), frente al control (mismo segmentador sin fluctuación) | **Mayor puntuación (la de las demás filas; emparejada por centro con la anotación):** CBIS +0,003 [−0,002; +0,007]; **TOMPEI +0,007 [+0,002; +0,012]**. Con *mejor detección* (la de las versiones anteriores de esta fila): CBIS −0,001 [−0,007; +0,004]; TOMPEI +0,001 [−0,004; +0,006]. Frente al campeón, mayor puntuación, TOMPEI +0,005 [+0,000; +0,010]. Más robusto a la ventana (caja anotada 3,6×: +0,057 [+0,049; +0,066] en TOMPEI), sin mejorar la ventana operativa; con 2 semillas no se afirma | `exp034_seg_escala_hd/eval_2semillas.log` |
| Promedio de 5 segmentadores | +0,003 CBIS; +0,002 TOMPEI | exp034 |
| Cajas de VinDr como supervisión de proyección (PS) o como máscara (S) (H2, 2 semillas) | **Mayor puntuación:** TOMPEI PS − control −0,009 [−0,014; −0,003]; PS − campeón −0,004 [−0,011; +0,004]; S − campeón −0,011 [−0,019; −0,003]; CBIS PS − campeón +0,001 [−0,005; +0,007]. Con *mejor detección* (cifras anteriores, PS − control): CBIS −0,003 [−0,007; +0,001]; TOMPEI −0,007 [−0,012; −0,001]. Una caja no enseña el contorno | `exp036_caja_digital/eval.log` |
| Fusión de máscaras duplicadas | +0,000 CBIS; +0,002 TOMPEI | exp039 |
| Trasplante de masas de película a tejido digital (A10, 4 semillas) | TOMPEI caja anotada −0,004 [−0,014; +0,005]; CDD-CESM cascada +0,011 [+0,003; +0,019] | exp046 |
| Negativos digitales de VinDr con objetivo vacío (A10b, 4 semillas) | Misma serie, dos métricas (base = mismo segmentador sin negativos; media de 4 semillas): *mejor detección* 0,663 → 0,129 (−0,533 [−0,565; −0,501]); **mayor puntuación (la de la tesis) 0,618 → 0,117 (−0,500 [−0,531; −0,469])**. Atajo "digital = sin masa". Con trasplante: mayor puntuación −0,017 [−0,031; −0,004], caja anotada −0,086 [−0,110; −0,062] | `exp046_trasplante/eval_negativos.log` |
| Recorte de la máscara a la caja detectada (A11), margen 0,3 elegido en CBIS val, mayor puntuación, **frente al flujo actual** (reajuste de la caja con la máscara, sin recorte) | CBIS +0,002 [0,000; +0,003]; TOMPEI −0,000 [−0,007; +0,006]; CDD-CESM +0,004 [+0,000; +0,008] (con la métrica *mejor detección*: +0,001 / +0,006 [+0,003; +0,010] / +0,002; con caja **anotada**: +0,026 / +0,031 / +0,029, cota superior). *Aclaración 16/11:* las cifras anteriores de esta fila (CBIS −0,001; TOMPEI +0,001 [0,000; +0,003]; CDD-CESM −0,005 a −0,001) eran otra referencia: **frente a "sin recorte"** (el mismo flujo sin reajustar la caja), mayor puntuación, y a través de los márgenes 0,0-0,3 (con el margen 0,3: +0,000 / +0,000 [0,000; +0,001] / −0,001 [−0,002; 0,000]). Las dos son correctas; miden contra referencias distintas. Para la tesis vale la primera (el flujo que de verdad corre). Conclusión igual: nada que ganar | `exp049_recorte_caja/cascada.log` |

Lectura: el segmentador dentro de la caja ya está cerca de su techo con estos datos; todo lo anterior mueve la
cascada menos de 0,01. Dice de cascada ≈ sensibilidad × Dice de halladas (0,871 × 0,807).

~~Única señal positiva~~ **Atenuación del contraste de la masa (H3, exp038): no se sostiene con 4 semillas** (`exp038_contraste/eval_4semillas.log`, mayor puntuación,
IC por paciente): TOMPEI frente al campeón −0,002 [−0,006; +0,002] (`con` − control +0,005 [+0,001; +0,008]); CBIS `con` − control −0,005 [−0,008; −0,003].
Con 2 semillas parecía +0,009 [+0,004; +0,013] frente al control (cifra antigua de esta nota, que además no es contra el campeón): era ruido de semillas y cuesta en película.

## 4. Qué falta para un aporte de método

1. **Masas no halladas** (13 % a 1 FP/img, ≈ 0,10 de Dice): es la mayor reserva. Apuesta A3 (reordenar candidatos)
   y detección entrenada con datos digitales (A2).
2. **Masas de bajo contraste en digital**: H3 (atenuación de contraste, exp038) no se sostuvo con 4 semillas (§3); A2 (trasplante) tampoco (§3).
3. **Duplicados**: 0,046 de Dice en TOMPEI entre "mejor detección" y "mayor puntuación". Fusionar o elegir sin anotación
   no lo recupera (exp039); haría falta un detector que dé cajas del tamaño correcto en digital.
4. Confirmación en `test_ext` y en la prueba de CBIS (bloqueadas; las abre Pablo) de lo que se elija en validación.

## 5. Riesgos ante un tribunal

- **Métrica**: "mejor detección por masa" es un oráculo parcial y "centro dentro" es laxo (con IoU ≥ 0,5 la
  sensibilidad es 78,7 % en CBIS y 67,8 % en TOMPEI). Reportar siempre la variante de mayor puntuación y el FROC con IoU.
- **Comparación con la literatura**: el Dice de cascada por masa no es comparable con Dice por imagen ni con Dice a
  nivel de ROI (0,841 aquí). Decir qué se compara con qué (`docs/novedad.md`).
- **Punto de operación en digital**: el umbral de CBIS da 1,38 FP/img en TOMPEI; a 1 FP/img real la sensibilidad es 82,2 %.
- **TOMPEI solo tiene MLO** y sus cajas de detector son pequeñas (cociente de áreas 0,68): una sola base digital.
- **Validación reutilizada**: muchas decisiones sobre las mismas 188 imágenes; la CV anidada cubre Platt y umbral,
  no la selección de miembros.

## 6. Actualización 13/11/2026, ronda de las 20:00
- **A5-A10 terminadas** y A11 (idea propia) cerrada: ninguna mejora a E_V10. El aporte defendible sigue siendo H4 (detector de película + cajas
  digitales de VinDr), confirmado en dos bases digitales y con réplica independiente (sección 1c).
- **Mecanismo para la discusión de la tesis**: (a) el detector de película falla en digital por estadísticas de activación y curva tonal (A5, A6) y las
  cajas digitales lo corrigen; (b) el segmentador separa los dominios sin esfuerzo: cualquier señal ligada al dominio se vuelve atajo (A10 parte 2);
  (c) la extensión exacta de la masa vale ~0,03 de Dice en cualquier dominio, pero solo con la caja exacta (A11).
- **Antecedentes de H4** en `docs/novedad.md` (búsqueda del 13/11): Kallenberg y Karssemeijer 2008 (película → digital con conversión tonal, CAD clásico),
  Agarwal 2019/2020 (ajuste fino en la base de destino), Hwang 2023 (mezclar película y digital daña en clasificación). Redacción prudente: "supervisión
  mixta (máscaras de película, cajas digitales) para una cascada evaluada en digital externo sin ajuste fino".
- **En curso**: H-7 (YOLOv11/RT-DETR con VinDr, exp048) para un conjunto heterogéneo H14 que pueda superar al campeón también en CBIS val.
- **Falta**: abrir una sola vez `test_ext` (TOMPEI, CDD-CESM) y la prueba de CBIS con el conjunto ya fijado (decisión de Pablo).

## 7. Actualización 14/11/2026, ronda de las 08:00

- **H4 se replica en otras dos familias de detectores** (exp048): con cajas de VinDr, YOLOv11-L/X y RT-DETR-X suben +0,15 a +0,33 de
  sensibilidad a 1 FP/img en TOMPEI val_ext; el conjunto de 4 Ultralytics con VinDr frente al de solo película: +0,22 de Dice de cascada en
  TOMPEI y +0,17 en CDD-CESM. Con esto son tres réplicas (60 Faster R-CNN, 6 detectores nuevos, 4 Ultralytics). El conjunto heterogéneo
  (E_V10 + 4 Ultralytics con VinDr) **no** mejora a E_V10 ni al campeón en CBIS val (−0,010 [−0,023; +0,001]).
- **No queda una corrección barata por encima de E_V10** (exp053): el reordenado por tamaño de caja, que al campeón le daba +0,032 en
  TOMPEI, sobre E_V10 da 0,000 / −0,006 / 0,000 de sensibilidad (CBIS / TOMPEI / CDD-CESM). Era un síntoma del detector del campeón (10 de 12 miembros solo con película).
- **Respuesta a "¿por qué no SAM/MedSAM?"** (exp051): con la caja detectada de E_V10 como indicación, SAM ViT-L, SAM 2.1-L y MedSAM pierden
  0,04-0,07 de Dice de cascada en CBIS val y no ganan de forma fiable en digital (TOMPEI +0,007 [−0,003; +0,017]; CDD-CESM −0,02).
  Con la caja **anotada**, SAM 2.1-L llega a 0,852 en TOMPEI (segmentador 0,780; recortado a la caja 0,811) y solo a 0,776 en CBIS (0,841).
- **Aviso metodológico para comparar con la literatura** (exp051): la elipse inscrita en la caja anotada da Dice 0,858 en CBIS val, 0,775 en
  TOMPEI y 0,818 en CDD-CESM, sin mirar la imagen. Toda cifra obtenida con la región de interés anotada lleva esa ayuda; la comparación
  justa de un sistema automático es el Dice de cascada (todas las masas, caja detectada).
- **El segmentador sigue siendo el eslabón que menos se deja mover** (exp050): ni el codificador preentrenado con mamografía digital
  (Mammo-CLIP) ni el del detector película + VinDr (congelado, medio congelado o sin congelar) mejoran el Dice con caja anotada en digital.
  Con las detecciones del campeón, un U-Net EfficientNet-B5 entrenado con parches hd y fluctuación de escala parecía ganar +0,02 a +0,05 en
  la cascada digital; con las detecciones de E_V10 queda en +0,013 [+0,005; +0,020] (TOMPEI) y +0,030 [+0,010; +0,052] (CDD-CESM) con la
  detección de mayor puntuación, sin pérdida en CBIS con esa métrica (réplica con 2 semillas más en curso). La ganancia aparente era, sobre
  todo, robustez a las cajas malas del detector del campeón (10 de 12 miembros solo con película).
- **Riesgo nuevo ante el tribunal**: hay dos métricas de cascada (mejor detección de cada masa, que mira la anotación para elegir, y
  detección de mayor puntuación entre las que aciertan por centro, que condiciona al acierto). Conviene reportar la segunda como principal en la tesis (H-2).

## 8. Actualización 14/11/2026, ronda de las 14:00

- **Sistema candidato completo (E_V10 + segmentador `ev4`)** frente al campeón, métrica de mayor puntuación (emparejada por centro con la anotación), bootstrap pareado por paciente
  (origen: `exp050_codificador/eval2` y `eval4_ev10`, tabla del diario 14/11 14:25): CBIS val 0,686 frente a 0,690 (−0,004 [−0,022; +0,013]);
  TOMPEI val_ext 0,700 frente a 0,624 (**+0,076 [+0,053; +0,099]**); CDD-CESM val_ext 0,620 frente a 0,556 (**+0,064 [+0,038; +0,093]**).
  Descomposición en TOMPEI: +0,059 del detector (cajas digitales de VinDr, H4) y +0,016 del segmentador. **Aviso (16/11): esos +0,059 mezclan reglas de
  umbral** (intermedio con la regla (b) frente a campeón con la regla (a): contraste "registrada" de `exp055_prueba_unica/val/tabla.json`). A igualdad
  de regla el efecto del detector es **+0,085 [+0,063; +0,108] con (a)** y **+0,091 [+0,066; +0,116] con (b)** (origen: la misma tabla; `docs/resultados_tesis.md` §2).
- **A13 cerrada (exp050, 4 semillas + control)**: inicializar el codificador del segmentador con el del detector película + VinDr y congelar sus 4 primeras
  etapas (`ev4`) da en TOMPEI +0,013 [+0,008; +0,019] sobre el mismo U-Net con ImageNet y +0,016 [+0,010; +0,023] sobre el segmentador del campeón (mismas
  cajas de E_V10); el control con el detector gemelo de solo película (`pe4`) no se mueve (−0,003 [−0,007; +0,002] frente a ImageNet). En CDD-CESM la ganancia
  (+0,03) es de la receta (B5, parches hd), no del codificador. Es la segunda vía, tras H4, por la que **las cajas digitales sin máscaras** mejoran la cascada
  en digital; efecto pequeño, replicado con semillas nuevas. Riesgo: `ev4` se eligió entre 5 brazos (la réplica con semillas 3-4 lo confirma: +0,020).
- **A15 (diagnóstico, exp052)**: unas 256 máscaras digitales de TOMPEI (validación cruzada dentro de val_ext) suben el Dice con caja anotada de 0,779 a 0,820
  (+0,041 [+0,033; +0,049]) sin coste en CBIS. La brecha del segmentador en digital **es cambio de dominio y se cierra con supervisión digital**; no es un
  límite de las masas. Sirve en la tesis para acotar lo que queda (≈ +0,05 de cascada si hubiera máscaras digitales) y como trabajo futuro con fundamento.
  No es un método: usa máscaras de val_ext.
- **A16 (exp054; positiva y replicada)**: SAM 2.1 convierte las 989 cajas anotadas de VinDr en pseudo-máscaras (956 aceptadas con SAM 2.1; con SAM ViT-L, el maestro de `c_saml`, 945: `exp054_pseudo_sam/pseudo_sam.json` y `saml/pseudo_sam.json`, clave `aceptadas`) y el segmentador se entrena con
  CBIS + esas máscaras. Frente a la misma receta sin ellas, 6 semillas pareadas, cajas de E_V10 (origen: `exp054_pseudo_sam/eval.log`, `eval2.log`): TOMPEI val_ext
  caja anotada **+0,024 [+0,017; +0,032]**, cascada (mayor puntuación) **+0,013 [+0,007; +0,018]**; CBIS val −0,003 [−0,005; 0,000]; CDD-CESM +0,001 [−0,014; +0,016].
  Solo semillas nuevas (5-6): TOMPEI +0,016 [+0,010; +0,023]. Control con la elipse inscrita como máscara: −0,035 en TOMPEI (lo que enseña es el contorno, no ver
  tejido digital). Con ImageNet sin congelar el efecto es el mismo (+0,015): no depende de A13 ni se suma con ella. La ganancia mayor está en el cuartil de masas de
  menor contraste (+0,033 con caja anotada). Es el único de siete intentos que mejora el segmentador en digital sin máscaras digitales; recupera algo más de la mitad
  del techo de A15. Técnica conocida (Zhao 2024, Gaillochet 2026; `docs/novedad.md`) aplicada al hueco película → digital: se redacta como evidencia, no como método nuevo.
- **Sistema candidato actual: E_V10 + `c_sam`** (conjunto de 4 semillas) frente al campeón, mayor puntuación, bootstrap por paciente: CBIS val 0,685 frente a 0,690
  (−0,005 [−0,022; +0,013]); TOMPEI val_ext **0,716 frente a 0,624 (+0,092 [+0,069; +0,115])**; CDD-CESM val_ext **0,625 frente a 0,556 (+0,069 [+0,036; +0,106])**.
  De los +0,092 de TOMPEI, ~+0,059 son del detector y ~+0,033 del segmentador **(comparación "registrada", que mezcla reglas: candidato con (b), campeón
  con (a))**. A igualdad de regla (origen: `exp055_prueba_unica/val/tabla.json`; con `c_sam`, mayor puntuación): (a) +0,120 [+0,096; +0,144] = +0,085 detector
  + +0,034 segmentador; (b) +0,123 [+0,097; +0,149] = +0,091 + +0,033. Con el candidato oficial `c_saml`, regla (b): +0,120 [+0,094; +0,147] = +0,091 [+0,066;
  +0,116] + +0,029 [+0,022; +0,037] (`exp055_prueba_unica_saml/val/tabla.json`). Protocolo para la prueba única: `docs/protocolo_prueba.md`.
- **Riesgos nuevos ante un tribunal**: (i) el Dice de CDD-CESM premia máscaras redondeadas (la elipse gana a SAM): usar esa base para el detector, no para contornos;
  (ii) VinDr aporta ahora cajas al detector y al segmentador: todo el beneficio en digital depende de una sola base digital anotada con cajas;
  (iii) en CBIS val el candidato no pierde de forma demostrable, pero tampoco gana: el aporte es de generalización a digital, no de mejora en película.
- **Frase de aporte que hoy se sostiene** (validación): "Añadir cajas digitales sin máscaras (VinDr) al entrenamiento del detector, y reutilizar el codificador
  de ese detector en el segmentador, lleva una cascada entrenada con máscaras solo de película de 0,62 a 0,70 de Dice en una base digital externa y de 0,56 a
  0,62 en otra, sin perder en película; el efecto del detector se replica en 3 familias de detectores y 2 bases". Falta: `test_ext` (decisión de Pablo).

## 9. Actualización 14/11/2026, ronda de las 20:00 (ablaciones de A16; todo en validación)

Origen: `exp054_pseudo_sam/eval3.log`, `eval3_cnx.log`, `eval4.log` (por masa en `eval3_ev10/`, `eval4_ev10/`); tablas en el diario del 14/11 (20:07 y 21:30).

- **Dosis (cuántas cajas digitales hacen falta)**: ganancia en TOMPEI val_ext (cascada, mayor puntuación) sobre la misma receta sin pseudo-máscaras:
  con 4 semillas por punto (`eval5.log`): 120 cajas +0,007 [+0,002; +0,013]; 239 +0,008 [+0,003; +0,013]; 478 +0,016 [+0,011; +0,021] y +0,006
  [+0,001; +0,012] (dos mitades disjuntas); 956 +0,011 [+0,006; +0,017]. **La ganancia aparece ya con ~120 cajas y no crece de forma distinguible
  con más**; las diferencias entre puntos son del tamaño del ruido entre semillas y submuestras (no hay curva de dosis limpia; la lectura "satura
  entre 240 y 480" hecha con 2 semillas se retiró). Para la tesis: el costo de anotación es de pocos cientos de cajas, no de máscaras. Coste en
  película: −0,001 a −0,006 en CBIS val (los 5 brazos negativos).
- **Maestro**: con MedSAM en lugar de SAM 2.1 la ganancia con caja anotada baja de +0,034 a +0,022 y en la cascada desaparece (−0,001 [−0,010; +0,008]).
  El resultado depende de la calidad de la pseudo-máscara; no es "cualquier modelo fundacional sirve".
- **Arquitectura**: en la receta del campeón (ConvNeXt-T, 768 px) las pseudo-máscaras dan +0,017 con caja anotada pero nada en la cascada y −0,015 en CBIS.
  A16 se sostiene para el U-Net EfficientNet-B5 a alta resolución con fluctuación de escala; no se puede afirmar como propiedad general.
- **Ventana de segmentación (H-3)**: nula; 3× se queda. El segmentador nuevo es más robusto a la ventana que el del campeón (−0,009 frente a −0,042 en CBIS a 2,5×).
- **Dónde queda el Dice que falta en digital** (TOMPEI val_ext, `mitad`/`sam`, eval3): Dice de las masas halladas 0,80-0,82, igual al de la caja anotada
  (0,81) y al techo con máscaras digitales reales de A15 (0,82). La segmentación ya no es el límite: lo que queda es (i) ~9 % de masas no halladas a
  1 FP/img (≈ 0,075 de Dice; a 1,85 FP/img la sensibilidad es 0,953) y (ii) 0,025 por tomar la detección de mayor puntuación en vez de la mejor.
  El siguiente punto de Dice en digital está en **reordenar candidatos**, no en segmentar mejor (tarea H-12 de `PLAN.md`).
- **Riesgos nuevos ante un tribunal**: (a) `mitad` salió mejor que `sam` con 2 semillas y no se replicó: se reporta como advertencia de que diferencias de
  0,005-0,008 entre brazos con 2 semillas no son fiables aquí (las semillas de un mismo brazo difieren hasta 0,03 en `medsam`); (b) dosis, maestro y
  arquitectura se midieron en las mismas bases de validación con que se eligió A16: la confirmación independiente sigue siendo `test_ext`.

## 10. Actualización 15/11/2026 (planificador semanal, 06:19; todo en validación)
- **Maestros de A16 con 4 semillas** (exp054, `eval6b.log`; brazo − `ev4`, cajas de E_V10, IC 95 % por paciente). TOMPEI val_ext, cascada (mayor
  puntuación): MedSAM **−0,012 [−0,021; −0,004]**, SAM ViT-L **+0,011 [+0,005; +0,017]**, SAM 2.1 **+0,011 [+0,006; +0,017]**; con caja anotada
  +0,005 / +0,020 / +0,022; CBIS val dentro de ±0,003. **Corrige la sección 9**: con MedSAM la ganancia en la cascada no "desaparece", se vuelve
  pérdida (la lectura anterior era de 2 semillas). SAM ViT-L rinde como SAM 2.1 (diferencia directa −0,000 en TOMPEI).
- **Qué sostiene y qué no**: A16 no depende de SAM 2.1 (sirve un maestro con fuente citable, ICCV 2023), pero sí del maestro: 0,012 de Dice de
  calidad separan a MedSAM de SAM ViT-L y el alumno pasa de perder a ganar. No se afirma una relación suave "mejor maestro → mejor alumno".
- **Antecedente nuevo de H4** (`docs/novedad.md`, 15/11): Nguyen et al., IEEE Access 2026 (10.1109/access.2026.3718017), adaptación sin etiquetas
  para detección de masas CBIS-DDSM ↔ VinDr-Mammo. La afirmación de la tesis se acota a: supervisión con **cajas** de la base digital, evaluación en
  bases digitales **terceras** y efecto en el **Dice de la cascada**. AdaBN (A5) es nuestra línea base de adaptación sin etiquetas.
- **Riesgo que más pesa ante un tribunal**: todo es validación y TOMPEI `val_ext` se usó en más de 30 comparaciones. Predicción registrada
  (`docs/protocolo_prueba.md`, sección 7): el efecto del detector se confirma en `test_ext`; el de A16 puede cruzar 0.
- **Estado**: exploración cerrada. Lo que sigue es preparar y ejecutar la prueba única, tablas desde un solo guion y escritura (`PLAN.md`).

## 11. Actualización 15/11/2026, ronda de las 08:00 (P3: incertidumbre que incluye las semillas; todo en validación)
Hasta hoy los IC de los efectos de entrenamiento del segmentador remuestreaban solo pacientes (con los modelos fijos). `incertidumbre_semillas.py`
remuestrea además las semillas de cada brazo (bootstrap jerárquico) y da un intervalo analítico (varianza de pacientes + varianza entre semillas, cuantil
t), que es el que manda con 4-6 semillas. TOMPEI val_ext, cascada con la detección de mayor puntuación, cajas de E_V10:

| Contraste | Dif. | IC solo pacientes | IC con semillas (analítico) | Origen |
|---|---|---|---|---|
| A16: `sam` − `ev4` (6 semillas) | +0,013 | [+0,007; +0,018] | **[+0,004; +0,021]** | `exp054/eval2_ev10/incertidumbre_sam_ev4.json` |
| A16 con caja anotada (6 semillas) | +0,024 | [+0,017; +0,032] | [+0,008; +0,040] | ídem |
| A16: `sam` − `ev4` (4 semillas) | +0,011 | [+0,006; +0,017] | [−0,001; +0,023] | `eval6b_ev10` |
| SAM ViT-L: `saml` − `ev4` (4 semillas) | +0,011 | [+0,005; +0,017] | [−0,001; +0,022] | `eval6b_ev10` |
| MedSAM: `medsam` − `ev4` (4 semillas) | −0,012 | [−0,021; −0,004] | [−0,037; +0,013] | `eval6b_ev10` |
| A13: `ev4` − `in` (4 semillas) | +0,013 | [+0,008; +0,019] | [+0,000; +0,027] | `exp050/eval4_ev10/incertidumbre_ev4_in.json` |
| A13 + A16: `sam` (6) − `in` (2) | +0,022 | [+0,015; +0,029] | [+0,013; +0,031] | `eval2_ev10` |

**Qué cambia en lo que se afirma** (sustituye a lo dicho en las secciones 9 y 10 donde choque):
- **A16 se sostiene** al incluir las semillas, con 6 semillas: **+0,013 [+0,004; +0,021]** en la cascada y +0,024 [+0,008; +0,040] con caja anotada.
  En CBIS val −0,003 [−0,008; +0,003]. Es un efecto pequeño cuyo extremo inferior roza el ruido: se presenta así.
- **"Con MedSAM la ganancia se vuelve pérdida" (sección 10) se retira**: con las semillas el intervalo cruza 0 con holgura. Se afirma: "con MedSAM
  como maestro no se observa ganancia; SAM ViT-L y SAM 2.1 dan la misma (+0,011)". La figura "ganancia frente a calidad del maestro" lleva estas barras.
- **Dosis**: ningún punto de la curva se distingue de otro; `mitad` y `mitadB` (dos mitades disjuntas de las cajas) dan +0,016 y +0,006. Se afirma solo
  que los cinco brazos con pseudo-máscaras salen positivos (+0,006 a +0,016).
- **A13 sola queda en el límite** ([0,000; +0,027]); la receta completa del segmentador (A13 + A16) frente a ImageNet sí se sostiene: +0,022 [+0,013; +0,031].
- Estos IC siguen siendo de validación y sobre 320 masas ya usadas para elegir: la confirmación es el contraste (ii) del protocolo en `test_ext`.
