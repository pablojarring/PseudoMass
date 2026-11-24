# Revisión crítica del capítulo de resultados y discusión (20/11/2026; revisor exigente, tipo Medical Image Analysis / IEEE TMI)

**Alcance.** Se leyó `docs/capitulo_resultados.md` entero (776 líneas, borrador del 16/11 con parches hasta el 20/11).
Se contrastó con `docs/revision_metodos.md` (formato modelo; no se repiten sus objeciones ya resueltas), `docs/comparacion_literatura.md`,
`docs/n5_cv_regla_b.md`, `n6_recorte_gt.md`, `n7_sin_vindr_cascada.md`, `n8_dice_imagen.md`, `n3_inventario_comparaciones.md` y `r1_contrastes.md`.
Se abrieron los archivos de origen de unas 150 celdas (ver sección 5). Sin GPU, sin métricas nuevas, sin tocar pruebas: solo se releyeron JSON, CSV y logs ya existentes.
«Línea» = línea de `docs/capitulo_resultados.md`.

Tipo de arreglo: **texto** (solo redactar), **cálculo** (hay que correr o escribir un guion), **decisión de Pablo** (no lo resuelve el texto ni un guion).

**Veredicto corto.** Las cifras casi siempre coinciden con su origen. El problema no es de aritmética sino de lo que se concluye de ellas:
la cifra titular atribuye a VinDr una diferencia que mezcla varios cambios, la corrección por comparaciones múltiples ya calculada (N3) no está en el capítulo,
la misma diferencia candidato − campeón aparece con seis valores según la regla, y varias lecturas dependen de una sola ventana o de brazos con 2 semillas.
Todo es validación y gran parte es muestra de selección: el capítulo lo dice, pero la sección 1 y las secciones 4 y 7 lo olvidan.

---

## 1. Problemas mayores (11)

### M1. La cifra titular atribuye a VinDr lo que cambia «detector contra detector» (tipo: texto)

**APLICADO (20/11, texto):** resumen (1) y (3), amenaza 17 y sección 7 dicen que +0,091 es el efecto del detector (E_V10 frente al campeón) y dan N7 como control limpio (TOMPEI +0,148, CDD-CESM +0,047, CBIS +0,006) junto con R1.4 / `exp041`; fuera «cambiando solo el detector» y «ablación controlada» para el contraste oficial.

- **El texto dice.** L25-28: «Añadir a un detector entrenado en película … las cajas de masa de una base digital … mejora la cascada … cambiando solo el detector». L38-43 y L682: «ablación controlada». L32: el sistema completo «queda +0,120».
- **Por qué lo rechazaría.** El +0,091 es intermedio − campeón. Cambian a la vez: 10 Faster R-CNN homogéneos frente a 8 + 4 Ultralytics (L658, amenaza 17), VinDr en 10 de 10 frente a 2 de 12, y la fusión.
  El campeón usa WBF ponderado con una rejilla de `alfa`/`beta` ajustada en CBIS `val` (`estado/campeon.json`; `TESIS/DETECTOR/outputs/conjunto_heterogeneo/summary.json`, claves `weights`, `alpha_beta_grid`); E_V10 usa pesos uniformes (`n7_sin_vindr_cascada.md`).
  El capítulo reconoce el límite en la amenaza 17 (L658), pero la sección 1 y la sección 7 (L682) no lo trasladan. El control limpio existe (N7, L332): E_V10 − 30 conjuntos sin VinDr = +0,148 en TOMPEI, y el campeón (0,593) queda 0,058 por encima de esos conjuntos.
  O sea, el efecto de VinDr a igual conjunto es mayor que (i), y (i) infravalora el efecto y a la vez no lo aísla. El lector no puede saber qué número es «el efecto de VinDr».
- **Falta.** Reescribir la afirmación (1) con dos números separados: efecto de VinDr a igual conjunto (E_V10 − sin VinDr: +0,148 en TOMPEI; +0,047 en CDD-CESM; +0,006 en CBIS) y diferencia entre sistemas oficiales (+0,120). Quitar «cambiando solo el detector» y «ablación controlada» para el Dice de cascada.

### M2. N3 no está integrada: el capítulo dice «más de 30 comparaciones» y «recuento no encontrado» (tipo: texto + decisión de Pablo)

- **El texto dice.** L610-614: «más de 30 comparaciones … el recuento exacto `[NO ENCONTRADO]` … No se corrigió por comparaciones múltiples». L216-221: Holm sobre 9 contrastes, «p ≤ 10⁻⁶ y Holm ≤ 10⁻⁵». L725 y L733: el recuento sigue como pendiente.
- **Por qué lo rechazaría.** `docs/n3_inventario_comparaciones.md` ya da 235 comparaciones (168 en TOMPEI, 63 en CDD-CESM, 4 en INbreast), con Holm y Benjamini-Hochberg sobre la familia. El capítulo las ignora y deja p muy pequeños con Holm sobre 9 como si fueran confirmatorios.
  Los p de TOMPEI son cota de 10⁶ permutaciones (L218): ni «p ≤ 10⁻⁶» dice algo sobre la familia real. La estimación de +0,120 viene de la base donde se hicieron 168 decisiones (L86, L134).
- **Aplicado (20/11).** N3 integrada en 3.1 (familia completa de 235 frente a los 9 registrados con Holm), amenaza 1 y pendientes (L725, L733). Queda para Pablo decidir qué familia es la confirmatoria.
- **Falta.** Citar N3 en la amenaza 1 y en 2.5; decir cuáles de los 9 contrastes sobreviven a Holm sobre la familia completa (leer `n3_comparaciones_val_ext.csv`). Decidir qué familia es la confirmatoria y llamar «exploratorio» al resto. Borrar el pendiente 2 de L725 y L733.

### M3. Las «predicciones registradas» no son comparables con lo observado (tipo: decisión de Pablo + texto)

- **El texto dice.** L706: «Predicciones registradas **antes** de abrir». L708: las de `c_saml` se reescribieron «**con la validación a la vista**». L709: hay dos intervalos para (i) y «este capítulo usa el segundo». L717: «las cifras de `c_saml` caen dentro de ellos». L711: criterio de CBIS «el IC incluye 0 o es positivo».
- **Por qué lo rechazaría.** (i) observado = +0,091. Cae fuera del primer intervalo (+0,03 a +0,08, `fc1923a`) y dentro del segundo (+0,05 a +0,10, `08c4cc6`): se usa el que contiene la cifra.
  La regla de la predicción original es (b)-(a) con `c_sam` (+0,092, L215); el capítulo pasó la comparación principal a (b)-(b) (L120). L712 dice «(regla (b))» sin decir de cuál. Caer dentro de intervalos reescritos con validación a la vista no confirma nada.
  El criterio de CBIS (L711) no es de no inferioridad: con IC hasta −0,05 «confirmaría».
- **Falta.** Pablo decide: una regla, un contraste, un margen δ para CBIS y qué se llama «registrada». Reescribir L706-718 en tono neutro: «escritas el …, reescritas el 16/11».

### M4. La misma diferencia candidato − campeón en TOMPEI aparece con siete valores sin una tabla que los ordene (tipo: texto)

**APLICADO (20/11, texto):** Tabla 1e en 3.1 con cada valor, su regla ((b)−(b), (b)−(a), (a)−(a)), su métrica y su origen; rotuladas las apariciones de 3.1, amenazas 14, 19 y 20. Las cifras no cambian. Queda para Pablo elegir la titular.

- **Valores en el capítulo y en los análisis de robustez** (todos solo validación):

| Valor | Reglas (candidato − campeón) | Dónde | Origen comprobado |
|---|---|---|---|
| +0,120 [+0,094; +0,147] | (b) − (b) | L160, Tabla 1, resumen L32 | `exp057_prueba_unica_saml/val/tabla.json` |
| +0,117 [+0,093; +0,141] | (a) − (a) | L214 | `r1.json` (`total_a`) |
| +0,089 [+0,065; +0,113] | (b) − (a), registrada | L660 (N6) | `tabla.json` (`registrada`) |
| +0,092 [+0,068; +0,116] | (b) − (a), con `c_sam` | L215 | `exp057_prueba_unica_sam` |
| +0,076 [+0,051; +0,100] | (b) − (a), Dice por imagen (N8) | L661 | `n8_dice_imagen.md` |
| +0,094 [+0,067; +0,123] | (b) − (b), Dice por imagen (N8) | no está en el capítulo | `n8_dice_imagen.md` |
| +0,121 [+0,094; +0,147] | (b) − (b), fuera de pliegue (N5) | L655 | `n5_cv_regla_b.md` |

- **Por qué lo rechazaría.** L660 pone «+0,089 → +0,105» a cinco líneas de la tabla con +0,120 y sin escribir la regla; L661 da +0,076, +0,087 (CDD), +0,081 (INbreast) sin regla.
  Con (b)-(b) N8 da +0,094, +0,066 y +0,106: el orden entre bases cambia (la menor pasa de TOMPEI a CDD-CESM, y INbreast pasa a ser la mayor) y el capítulo no lo dice. N6 sí aclara «con igual regla +0,120 → +0,133» (L167) pero no en L660.
- **Falta.** Una tabla única «candidato − campeón por regla y métrica» (oficial, N5, N6, N8) y una regla fija en cada párrafo. Elegir cuál es la titular (decisión ya pedida en M11 de métodos).

### M5. En CDD-CESM hay dos «sensibilidades» distintas y el texto afirma que son idénticas (tipo: texto + cálculo menor)

**APLICADO (20/11, texto):** 3.1 (masas halladas), nota bajo la tabla de FP por tipo de imagen y N7 dicen que 0,881 es la sensibilidad de la cascada al umbral y 0,929 / 0,952 la de la FROC a 1 FP/img. El origen de la diferencia sigue sin comprobar (hipótesis: reajuste de caja).

- **El texto dice.** L226 y L229: tasa de hallazgo campeón → E_V10 en CDD-CESM «0,881 → 0,881 … la sensibilidad es idéntica». L193-199 (Tabla 1c): 0,881 / 0,881. L333 (N7): 0,881 en todos los conjuntos.
  Pero Tabla 2 (L257-258) da a 1 FP/img 0,929 (campeón) y 0,952 (E_V10), y la tabla de FP por tipo de imagen (L470-473) da «Sens. (centro)» 0,929 y 0,952.
- **Comprobado.** `exp057_prueba_unica_saml/val/tabla.json`: `detector.*.sens_centro["1.0"]` = 0,929 / 0,952, pero `sistemas.*.sens_umbral` = 0,881 (37 de 42). Misma discrepancia en `exp058_auditoria_exp022/val/auditoria.md` (FROC 0,952 frente a sens. al umbral 0,881). En TOMPEI y CBIS coinciden.
  La diferencia es de 2 a 3 masas de 42 (probablemente el reajuste de caja con la máscara, no confirmado) y el capítulo no la explica; la columna de cascada de `r1_contrastes.md` (0,881) se eliminó al pasar la tabla.
- **Falta.** Explicar de dónde sale la diferencia (¿reajuste?), poner las dos columnas y corregir «sensibilidad idéntica» (L229, L333): la FROC dice 0,929 frente a 0,952.

### M6. «El segmentador nuevo cede en película con caja exacta» depende de la ventana: con 2,5× y 3,6× el signo es el contrario (tipo: texto; el cálculo ya existe)

**APLICADO** (texto): Tabla 1d con las tres ventanas en 3.1; L84-85, amenaza 11 y L690 remiten a ella y dicen que la ventaja del campeón es propia de la ventana de 3,0×.

- **El texto dice.** L84-85 (decisión de diseño de `c_saml`), L232-240, L648-650 (amenaza 11) y L690: con caja anotada `c_saml` da 0,821 frente a 0,841 del campeón en CBIS, −0,021 [−0,033; −0,009]; «el intercambio película ↔ digital existe».
- **Comprobado.** En `exp055_prueba_unica_saml/val/ev10_propio/evaluar_seg.json` (`modelos.c_saml`), c_saml − campeón en CBIS con caja anotada es −0,021 [−0,033; −0,009] con ventana de 3,0× (el campeón da 0,841), pero **+0,021 [+0,010; +0,031] con 2,5×** (0,812 frente a 0,791) y **+0,033 [+0,018; +0,048] con 3,6×** (0,814 frente a 0,782).
  El campeón tiene su pico en 3,0×, la ventana operativa del sistema (L539); `c_saml` es plano (0,81). Se leen `oraculo_2.5` y `oraculo_3.6` como recortes de 2,5× y 3,6× el lado de la caja: comprobar en `evaluar_seg.py` antes de citar. En TOMPEI el signo se mantiene (+0,053, +0,030, +0,088). En CDD-CESM no hay diferencia clara en ninguna ventana.
- **Por qué lo rechazaría.** Se informa una sola de tres ventanas, la que más favorece al campeón. El «intercambio película ↔ digital» queda como hallazgo cuando es un efecto de sintonía de ventana.
- **Falta.** Dar las tres ventanas en 3.1 y reescribir amenaza 11 y L84-85: «cede con la ventana del campeón; con otras ventanas gana».

### M7. La tabla de efectos del segmentador (Tabla 4) es selectiva y varios brazos no apoyan lo que se afirma (tipo: texto)

**APLICADO EN PARTE (20/11, texto):** columna CDD-CESM en la Tabla 4 (3 celdas con IC de `exp054`; el resto `[CÁLCULO PENDIENTE]`), dosis, CBIS, A13 + A16 (2 semillas) y resumen reescritos. Queda sin hacer la descomposición de (ii) en pseudo-máscaras / codificador / resolución / conjunto.

- **El texto dice.** L29-33 (resumen): las pseudo-máscaras de SAM «añaden una mejora menor» y el sistema completo queda +0,120. L385-387: «ya con unos cientos de cajas hay ganancia del mismo orden»; los cinco brazos «son además negativos en CBIS: el coste en película no es nulo». L390: la receta completa frente a ImageNet «sí se sostiene».
- **Por qué lo rechazaría.**
  1. **Falta CDD-CESM.** `exp054_pseudo_sam/eval8_incertidumbre.txt` da para `saml − ev4` en CDD-CESM −0,011 [−0,031; +0,009] (analítico) y −0,016 [−0,051; +0,019] con caja anotada. El signo es el contrario que en TOMPEI y no está en la Tabla 4 (L354-369), que solo tiene TOMPEI y CBIS.
  2. **Atribución.** (ii) = +0,029 [+0,022; +0,037] (L160) es «efecto de la receta»; el aporte de las pseudo-máscaras con SAM ViT-L es +0,009 [−0,001; +0,019]. Unos dos tercios de (ii) vienen de otra cosa (codificador heredado +0,013, alta resolución, conjunto de 4). El resumen L29-33 lo pasa en una frase.
  3. **Dosis.** Tres de los cuatro brazos de dosis tienen IC que incluye 0 en cascada (+0,007 [−0,006; +0,021]; +0,008 [−0,005; +0,021]; +0,006 [−0,006; +0,018]). Solo 1/2 es distinguible. «Ganancia con unos cientos de cajas» no se sostiene en cascada.
  4. **CBIS.** Los cinco IC de CBIS incluyen 0 y `saml − ev4` es +0,001. «Coste no nulo» (L386-387, L646-647) es una lectura de puntos sin respaldo.
  5. **Semillas.** L558-559 fija «con menos de 4 semillas no se afirma nada». El brazo `in` de A13 + A16 tiene 2 semillas (L368) y aun así L390 dice que «sí se sostiene».
- **Falta.** Añadir la columna CDD-CESM a la Tabla 4; descomponer (ii) en pseudo-máscaras / codificador / resolución / conjunto; reescribir L385-390 y L646-647 sin las frases anteriores.

### M8. La métrica titular no es la de un sistema desplegable y el capítulo lo relega a la amenaza 20 (tipo: decisión de Pablo; consecuencia en la comparación con la literatura)

- **El texto dice.** L97-98 y L231 declaran bien el límite. L661 (amenaza 20, N8) da la cifra por imagen con falsas alarmas.
- **Por qué lo rechazaría.** Con las falsas alarmas dentro, el Dice por imagen de CBIS baja de 0,688 a 0,546 (candidato) y de 0,690 a 0,520 (campeón) (`n8_dice_imagen.md`). En TOMPEI, la ventaja del intermedio sobre el campeón con (a) es +0,059 en el Dice oficial (N6), +0,022 con todas las detecciones por imagen y +0,163 con solo la de mayor puntuación; en INbreast el intermedio pierde con todas las detecciones (−0,035 [−0,060; −0,009]) frente a +0,015 oficial.
  La sección 5 (L571-572) pone al lado de MassSeg (0,700) tres cifras propias (0,688; 0,805; 0,821). No incluye 0,546 ni el Dice sin recortar (N6). Un lector que mire esa lista concluirá que 0,688 «supera» 0,700 aunque el texto lo desmienta. MassSeg además no define las masas no halladas.
- **Falta.** Decisión de Pablo sobre la métrica secundaria (pendiente desde M8 de métodos). Si se acepta, llevarla a la Tabla 1 como columna; si no, poner N6 y N8 en la sección 5 junto a las tres cifras.

### M9. La comparación con la literatura no es justa ni completa (tipo: texto + decisión de Pablo)

- **Lo que está bien.** No se escribe «mejor que el estado del arte» (L565, L684); se avisa de «misma etiqueta de Dice» (L571) y de la unidad del HD95 (L186-187).
- **Lo que falla.**
  1. **No hay línea base externa.** El comparador es el «campeón» propio, hecho por la misma persona, con pesos de fusión ajustados en CBIS `val` (M1). Ningún trabajo publicado se reproduce en la misma partición. Un revisor pedirá al menos un baseline reconocido (nnU-Net / YOLO de una sola red entrenado igual) o decir que no hay.
  2. **La única base común es INbreast y no se usa.** Ribli (L578-582) se compara con CBIS, TOMPEI y CDD-CESM, que Ribli no usó; la cifra propia en INbreast (0,875 el campeón y 0,969 E_V10 a 0,25 FP/img, `comparacion_literatura.md` L107) no aparece. Si INbreast se aísla (M14 de métodos), la comparación queda sin base común.
  3. **Distintos denominadores de FP/img.** Nuestro denominador incluye imágenes de pacientes sin masa en las bases digitales (159 de 614, 26 %, en TOMPEI; 69 de 121, 57 %, en CDD-CESM) y ninguna en CBIS. Garrucho usa IoU > 0,1 y nosotros ≥ 0,1 (L575-576; avisado). No se sabe si su FP/img incluye normales.
  4. **Partición.** MassSeg entrena y evalúa en la misma base con partición propia no publicada (L569-571); aquí se compara con validación, no con prueba. Yan y YOLO-LOGO están leídos solo en resumen (L583-586): no deberían figurar con cifras en la versión final.
- **Falta.** Tabla «misma convención / distinta convención» con una columna «base común» y declarar que no hay línea base externa. Decidir si se añade una (cálculo con GPU, fuera del alcance de esta revisión).

### M10. Lo que un revisor pediría y no está (tipo: cálculo / decisión de Pablo)

1. **Ninguna figura incrustada.** Solo se cita `diario/2026-11-16/froc_validacion.png` (L265). Faltan curvas FROC con IC de campeón y E_V10 en cada base, histogramas o cajas del Dice por masa y 6-8 ejemplos cualitativos (aciertos, fallos, falsas alarmas). Las 3 bases digitales y la cola de pacientes con +0,5 a +0,9 (L219) piden verlas.
2. **Cota superior del detector con datos del destino.** Hay cota para el segmentador (A15, L391-393) pero no para el detector: un detector ajustado con cajas de TOMPEI `val_ext` por validación cruzada diría cuánto de la brecha queda.
3. **Control «solo VinDr».** ¿Hace falta CBIS? Un detector con solo VinDr (sin película) no se evaluó; sin él no se sabe si la película aporta.
4. **Un solo punto de operación para el Dice (1 FP/img).** Falta el Dice a 0,5 y 2 FP/img. N5 (L655) ya muestra que «1 FP/img» en el pliegue reservado varía de 0,15 a 2,36.
5. **Análisis de las falsas alarmas.** El 61-75 % de las imágenes sin masa tiene al menos una (L466-473). N2 dice que 110 de 159 imágenes de TOMPEI de pacientes sin masa llevan otro hallazgo. Falta decir cuántos FP caen sobre otro hallazgo real o sobre tejido normal.
6. **Variabilidad de reentrenar E_V10.** N7 solo muestrea conjuntos de 13 detectores ya entrenados (comparten ≥ 7 miembros). Reentrenar 2-3 conjuntos de 10 con otras semillas es el control que cierra «una sola realización».
7. **Coste de cómputo y despliegue** en el capítulo (E_V10 + `c_saml` frente al campeón): está en `n4_huella_ev10.md` y en métodos 8.2; aquí solo L346 dice que no se evaluó.
8. **TOMPEI solo vista MLO** y masas con un solo hallazgo: la generalización a CC no se puede decir (L686 ya lo dice; falta en la sección 1).

### M11. Objeciones de la revisión de métodos que el capítulo de resultados no recogió (tipo: texto)

| Línea | Qué sigue mal | Objeción de métodos |
|---|---|---|
| L73 | «Ninguna imagen de las bases de evaluación … interviene en el entrenamiento del sistema» (CBIS `val` elige épocas, Platt y umbral; `exp056` entrenó cabezas con filas `test_ext`, L141) | S1, S2 |
| L631 | «los miembros de E_V son los cuatro EfficientNet-B5 … por regla de diseño, no por rendimiento» | S3, M4 |
| L67, L641, L770 | TOMPEI «otro procesado y profundidad de bits»: el procesado no consta en los metadatos | S8 |
| L104 | La definición del Dice no dice que la verdad terreno es la unión de todas las máscaras de la imagen (recortada al cuadro); N6 muestra que importa: −0,02 en CDD-CESM | M7 |
| L167 y L660 | Atribuyen todo el −0,090 (CDD-CESM, campeón) al recorte. N6 da el «recorte puro» en −0,065; los 0,025 restantes son otras lesiones dentro del cuadro | M7 / N6 |
| L144-145, L731 | `exp056`: decisión de Pablo pendiente (excepción a la regla 2, rehacer o excluir) y código fuera de git | M15.3 |
| L8-12 y L722-734 | Cabecera de «primer borrador, 16/11» con material del 20/11; lista de pendientes numerada 1…6, 9, 11, 10 y con ítems resueltos (N3) | m1 |

---

## 2. Problemas menores (23)

1. **Marcas de borrador** en el cuerpo: `[INbreast: permiso en trámite]` (más de 25 apariciones), `[NO ENCONTRADA]`, `[DECISIÓN DE PABLO]`, `[sin releer]`, `[fuente no admitida …]`. Pasarlas a un anexo.
2. **Tabla de «Correcciones aplicadas»** (L738-776) es un registro de cambios dentro del capítulo. Mover a un anexo o quitar.
3. **Numeración de tablas desordenada.** La Tabla 7 (INbreast, §3.7) aparece antes que la Tabla 6 (§4). Las dos tablas de composición y FP/img (L456-473) no llevan número.
4. **Números de la misma cantidad con dos valores.** INbreast `c_saml − campeón` [+0,009; +0,070] en L504 frente a [+0,009; +0,069] en L202 (la primera sale de `exp059_inbreast/val/tabla.json`, 0,0703; la segunda de `exp063_r2_dice_iou/r2.json`, 0,0690). E_V10 en CDD-CESM: 0,592 en L342 y 0,591 en L161 (origen: 0,5915). TOMPEI, un solo detector: 0,665 en L340 (origen 0,6655).
5. **Corchetes que parecen IC y son rangos.** L332: «E_V10 − conjunto +0,148 [+0,125; +0,175]» es [mín.; máx.] sobre los 30 conjuntos (`n7_sin_vindr_cascada.md`); el IC por paciente es [+0,119; +0,178] y no aparece. Igual en CDD-CESM (+0,047 [+0,036; +0,059]).
6. **«p ≤ 10⁻⁶»** (L218) es la cota de 10⁶ permutaciones; escribir «p < 10⁻⁶ (cota)».
7. **Sensibilidades por tercil.** L418: «+0,080, +0,109, +0,170; todos los IC sin cruzar 0» son de la columna «total» que no está en la Tabla 5 (solo (i) y (ii)). Añadir la columna.
8. **CDD-CESM, reglas (a) y (b).** Dan el mismo Dice y la misma tasa de hallazgo (0,6155 y 0,5562 en ambas; `tabla.json`). Reportar las dos reglas en esa base no añade información; decirlo en una línea (L214).
9. **«Aspecto digital» (n = 15) de la Tabla 3** incluye 13 sin transformar más 2 con transformaciones (`vindr_transf` = `iss` y `fda` en `exp041_factores_digital/tabla.csv`). Rotular o separar.
10. **IC de «Otra familia» (Tabla 3)** sigue sin verificar (L279, L644, L733). Es leer `exp048_ultra_digital`; no debería quedar como pendiente.
11. **Orígenes `[RT §…]` y `[CL]`.** Muchas cifras citan documentos generados (`resultados_tesis.md`, `comparacion_literatura.md`) y no el JSON. Para un tribunal, citar el archivo primario como ya se hace en las Tablas 1, 1b y 2.
12. **Rutas que no resuelven desde el repositorio.** `outputs/conjunto_heterogeneo/summary.json` (L78, L658) está en `TESIS/DETECTOR/outputs/`; `estado/*.json` y `diario/…` están en `TESIS/AUTONOMO/`, no en `repo/`. Dar rutas completas o declarar la raíz.
13. **Réplicas del bootstrap.** 2.000, 5.000 y 10.000 según la tabla (L130). Si N2 mostró que no cambia el resultado (métodos 6.1), citarlo aquí.
14. **N5 en amenaza 14** (L655) da «entre 0,15 y 2,36» sin decir de qué base. Por base: TOMPEI 0,77-1,39; CDD-CESM 0,36-2,36; INbreast 0,15-2,12; CBIS 0,53-1,46.
15. **L330-331:** «coincide a 3 decimales solo en CBIS … hasta 0,005, 0,012 y 0,024 sin reajuste». Una diferencia de 0,024 en CDD-CESM entre CPU y GPU es del orden de efectos reportados (+0,035); decir cuáles filas no se comparan.
16. **L335-346 (P4):** la media ± DE de subconjuntos usa 16-20 subconjuntos no independientes de un mismo conjunto de 10, y n = 1-2 para k = 10. Escribir n y que la DE es de muestreo de miembros.
17. **L549-552 y L729:** A14 y T4 se copian «sin releer» del mapa. Releer el archivo o quitar la cifra.
18. **L40-41:** «efecto menor» en CDD-CESM sin cifra; la Tabla 3 no tiene columna CDD-CESM para los 60 detectores. Citar +0,035 [+0,018; +0,055] (Tabla 1).
19. **L452:** «Es robustez descriptiva, no una prueba de generalización a cribado»: la frase correcta está, pero la sección 1 no la repite. Poner un párrafo de alcance (masas ya diagnosticadas, no cribado) en 2.1.
20. **Terciles (L397-410):** el corte 321 aparece como límite superior de «medianas» e inferior de «grandes»; revisar los extremos del intervalo.
21. **Frases largas con incisos** (L167, L329-332, L655, L660-661). Cada una mezcla definición, cifra y salvedad; dividir.
22. **L677-680:** «Entrenar en película y usar en digital tiene antecedentes de al menos 18 años» cita a Kallenberg y Agarwal, marcados «fuente no admitida de inicio» (L591-595). Resolver con Noel o quitarlos de la sección 7.
23. **L116-118 (regla (a)):** dice «no usa información de la base de destino», pero el campeón (a) trabaja a 1,38 FP/img y E_V10 a 1,85 en TOMPEI; añadir que los FP/img de (a) son distintos entre sistemas y bases (L475 lo hace después).

---

## 3. Frases que sobreafirman (15)

| n.º | Línea | Texto literal | Cambio propuesto |
|---|---|---|---|
| S1 | 25-28 | «Añadir … las cajas de masa de una base digital … mejora la cascada … cambiando solo el detector» | «Con VinDr, el conjunto de 10 Faster R-CNN supera a 30 conjuntos de 10 sin VinDr en +0,148 en TOMPEI `val_ext` (N7). La diferencia con el campeón (+0,091) mezcla además la composición del conjunto y su fusión (amenaza 17).» |
| S2 | 555-556 | «La brecha película → digital se explica por estadísticas y curva tonal del detector y por cambio de dominio del segmentador, no por estilo de anotación ni por intensidad global (A1, X1).» | «AdaBN recupera 0,088 de una brecha de unos 0,19 en la sensibilidad (A5); A1 y X1 no encuentran efecto con caja anotada. Es lectura de tres controles, no una explicación.» |
| S3 | 391-393 | «la brecha del segmentador es cambio de dominio y se cierra con supervisión digital» | «Con unas 256 máscaras de TOMPEI el Dice con caja anotada sube de 0,779 a 0,820 (A15); `c_saml` llega a 0,811 sin ellas. No se separa dominio de tamaño de muestra.» |
| S4 | 385-386 | «Se afirma solo que ya con unos cientos de cajas hay ganancia del mismo orden.» | «Con 1/8 y 1/4 de las cajas los IC en cascada incluyen 0; solo 1/2 se distingue de 0 (+0,016 [+0,005; +0,027]).» |
| S5 | 386-387 | «el coste en película no es nulo» | «Los cinco brazos tienen punto estimado negativo en CBIS (−0,001 a −0,006) con IC que incluyen 0; no se demuestra coste.» |
| S6 | 390 | «la receta completa (A13 + A16) frente a ImageNet sí se sostiene (+0,022 [+0,013; +0,031])» | «… con 2 semillas en el brazo `in` (regla de L558-559: sin 4 semillas no se afirma). Se reporta como indicativo.» |
| S7 | 228-229 | «En CDD-CESM la sensibilidad es idéntica y la ganancia es de contorno y de ajuste de caja, no de masas recuperadas.» | «En CDD-CESM la tasa de hallazgo es la misma (0,881) y la FROC a 1 FP/img da 0,929 y 0,952; la ganancia del segmentador no supera Holm (L221). Que sea contorno o geometría de caja es hipótesis (L270).» |
| S8 | 508 | «la mayor parte de la diferencia es del segmentador» (INbreast) | «(ii) = +0,021 [+0,001; +0,042] y (i) = +0,015 [−0,006; +0,038]: con 15 pacientes no se separan.» |
| S9 | 706 y 717 | «Predicciones registradas **antes** de abrir» / «las cifras de `c_saml` caen dentro de ellos» | «Predicciones escritas antes de la prueba; las de `c_saml` se reescribieron el 16/11 con la validación a la vista; caer dentro de ellas no las confirma.» |
| S10 | 556 | «Las señales ligadas al dominio son atajos peligrosos (A10b).» | «En A10b (negativos de VinDr con objetivo vacío) el Dice de TOMPEI cae −0,500; una sola intervención no autoriza una regla general.» |
| S11 | 332-333 | «El efecto (i) de +0,091 en TOMPEI es unas siete veces la DE entre conjuntos, de modo que N7 acota … la amenaza de que (i) sea una sola realización afortunada» | «E_V10 queda 12 DE sobre los 30 conjuntos sin VinDr y el campeón 4,8 DE. La DE no incluye reentrenar (los 30 salen de 13 detectores).» |
| S12 | 73 | «Ninguna imagen de las bases de evaluación … interviene en el entrenamiento del sistema» | Ver S1 de `revision_metodos.md`: «no actualiza pesos; CBIS `val` elige época, Platt y umbral; `exp056` usó `test_ext`». |
| S13 | 631 | «por regla de diseño, no por rendimiento» | Ver S3 de `revision_metodos.md`. |
| S14 | 681-682 | «una ablación controlada, con réplicas, controles de estilo y de contorno» | «Con réplicas sobre las mismas 320 masas (L39); la ablación pareada es a nivel de detector (Tabla 3).» |
| S15 | 374 | «A16 con SAM 2.1 se sostiene, como efecto pequeño» (+0,013 [+0,004; +0,021]) | «… sin corregir por las 168 comparaciones de TOMPEI (N3); sin ese ajuste no es confirmatorio y en CDD-CESM es −0,012.» |

---

## 4. Tabla final

Gravedad: A = alta (un revisor rechazaría o exigiría rehacer), M = media (exigiría aclarar), B = baja.

| n.º | Gravedad | Línea | Arreglo propuesto | Tipo |
|---|---|---|---|---|
| M1 | A | 25-43, 658, 682 | Separar «efecto de VinDr a igual conjunto» (N7) de «diferencia entre sistemas»; quitar «solo el detector» | texto |
| M2 | A | 216-221, 610-614, 725, 733 | Integrar N3 (235 comparaciones, Holm/BH); decidir familia confirmatoria | texto + decisión de Pablo |
| M3 | A | 706-718 | Regla única y margen δ; sin «registradas» ni «caen dentro» | decisión de Pablo + texto |
| M4 | A | 160, 167, 214-215, 655, 660-661 | Tabla única de candidato − campeón por regla y métrica (oficial, N5, N6, N8) | texto |
| M5 | M | 226-229, 257-258, 333, 470-473 | Explicar 0,881 frente a 0,929 / 0,952 en CDD-CESM | texto + cálculo menor |
| M6 | A | 84-85, 232-240, 648-650, 690 | Dar caja anotada a 2,5×, 3,0× y 3,6× (ya en `evaluar_seg.json`; comprobar el significado de las claves) | texto |
| M7 | A | 29-33, 354-369, 385-390, 646-647 | Añadir CDD-CESM a la Tabla 4; descomponer (ii); reescribir dosis, CBIS y A13 + A16 | texto |
| M8 | A | 97-98, 231, 571-572, 661 | Decidir la métrica por imagen; N6 y N8 junto a las cifras de MassSeg | decisión de Pablo + texto |
| M9 | A | 565-603 | Tabla de convenciones con «base común»; declarar que no hay línea base externa | texto + decisión de Pablo |
| M10 | A | 265, 391-393, 466-473, 655 | Figuras; cota del detector; control solo VinDr; Dice a 0,5 y 2 FP/img; FP sobre otros hallazgos; reentrenar E_V10 | cálculo (GPU) + decisión de Pablo |
| M11 | M | 5-12, 67, 73, 104, 144-145, 167, 631, 660, 722-734 | Propagar las correcciones de métodos (S1-S3, S8, M7, M15.3) | texto |
| m1 | B | todo | Marcas de borrador a un anexo | texto |
| m2 | B | 738-776 | Quitar la tabla de correcciones | texto |
| m3 | B | 456-473, 496 | Numerar tablas por orden | texto |
| m4 | B | 202, 504, 161, 342, 340 | Unificar redondeos | texto |
| m5 | M | 332 | Rotular rangos [mín.; máx.] y dar el IC por paciente | texto |
| m6 | B | 218 | «p < 10⁻⁶ (cota)» | texto |
| m7 | M | 418 | Columna «total» en la Tabla 5 | texto + cálculo menor |
| m8 | B | 214 | Aclarar que (a) = (b) en CDD-CESM | texto |
| m9 | B | 286, 293 | Separar 13 + 2 transformados | texto |
| m10 | M | 279, 644, 733 | Verificar el tipo de IC de «Otra familia» | cálculo menor |
| m11 | B | 35-36, 163, 262 | Citar archivo primario | texto |
| m12 | B | 78, 658, 136 | Rutas completas | texto |
| m13 | B | 130 | Justificar réplicas (N2) | texto |
| m14 | M | 655 | Rango de FP/img por base | texto |
| m15 | B | 330-331 | Aclarar qué diferencias CPU/GPU no se comparan | texto |
| m16 | B | 335-346 | n y significado de la DE en P4 | texto |
| m17 | M | 548-552, 729 | Releer A14 y T4 | cálculo menor |
| m18 | B | 40-41 | Cifra del efecto en CDD-CESM | texto |
| m19 | M | 452, 18-33 | Alcance «masas diagnosticadas, no cribado» en 2.1 y 1 | texto |
| m20 | B | 408-410 | Límites de terciles | texto |
| m21 | B | 167, 329-332, 655, 660-661 | Dividir frases | texto |
| m22 | M | 591-595, 677-680 | Referencias no admitidas (Noel) | decisión de Pablo |
| m23 | B | 116-118 | FP/img distintos bajo (a) | texto |
| S1 | A | 25-28 | Reescribir (ver §3) | texto |
| S2 | M | 555-556 | Reescribir | texto |
| S3 | M | 391-393 | Reescribir | texto |
| S4 | M | 385-386 | Reescribir | texto |
| S5 | M | 386-387 | Reescribir | texto |
| S6 | M | 390 | Reescribir | texto |
| S7 | A | 228-229 | Reescribir | texto |
| S8 | B | 508 | Reescribir | texto |
| S9 | A | 706, 717 | Reescribir | texto |
| S10 | B | 556 | Reescribir | texto |
| S11 | M | 332-333 | Reescribir | texto |
| S12 | A | 73 | Reescribir (S1 de métodos) | texto |
| S13 | M | 631 | Reescribir (S3 de métodos) | texto |
| S14 | M | 681-682 | Reescribir | texto |
| S15 | M | 374 | Reescribir | texto |

---

## 5. Cifras comprobadas contra su archivo de origen

Se abrieron los archivos primarios (`BreastMassFeatureExtraction/outputs/experiments/…` y los documentos N) y se compararon unas 150 celdas, en 28 grupos. **Ninguna cifra tiene un valor distinto del de su origen más allá del redondeo.** Las discrepancias son entre partes del capítulo, no con el origen.

| Grupo | Origen | Resultado |
|---|---|---|
| Tabla 1 y L28-33 (Dice de cascada, (i), (ii), total, 3 bases) | `exp057_prueba_unica_saml/val/tabla.json` | coincide |
| L214-215 (regla (a), registrada, `c_sam`) | `tabla.json` y `exp057_prueba_unica_sam/val/tabla.json` | coincide (0,740; 0,624; +0,117; +0,089; +0,092) |
| Tabla 1b (IoU y HD95, 6 filas) y L186 (`c_sam`) | `tabla.json` | coincide |
| Tabla 1c (12 filas con IC y masas con acierto) | `exp063_r2_dice_iou/r2.json` | coincide (redondeos 0,787 / 0,7875) |
| Tabla 2 (FROC, AUC, mAP50-95; 3 bases) y L267-270 | `tabla.json` (`detector.*`) | coincide |
| Tabla 3 (60 detectores; 42 / 15 / 3; réplica `exp042`) | `exp041_factores_digital/tabla.csv` | coincide; el grupo de 15 incluye 2 con `iss` y `fda` (m9) |
| L61 (945 y 956 pseudo-máscaras) | `exp054_pseudo_sam/saml/pseudo_sam.json` y `pseudo_sam.json` | coincide |
| Tabla 4 (`saml − ev4`, `saml − sam`) | `exp054_pseudo_sam/eval8_incertidumbre.txt` | coincide; omite la columna CDD-CESM (M7) |
| Tabla 7 y L504-506 (INbreast) | `exp059_inbreast/val/tabla.json` | coincide (IC superior 0,0703 frente a 0,069 en Tabla 1c: m4) |
| L634-635 (E_V7, E_V8) | `exp058_auditoria_exp022/val/auditoria*.md` | coincide |
| L234, L618 (elipse inscrita) | `exp051_sam_control/sam_control.json` | coincide (0,857; 0,775; 0,818) |
| L232-240 (caja anotada, −0,021, +0,030, −0,032) | `exp055_prueba_unica_saml/val/ev10_propio/evaluar_seg.json` | coincide; **a 2,5× y 3,6× el signo en CBIS es el contrario (M6)** |
| L241-243 (F1 de borde) | `tabla.json` | coincide (0,193; 0,173; 0,190; 0,158; 0,224; 0,215; 0,138) |
| L223-227, L230 (`c_saml` frente a `c_sam`, halladas, cota) | `tabla.json` | coincide |
| L167 y L660 (N6) | `n6_recorte_gt.md` | coincide; atribución del −0,090 a recorte puro no es exacta (M11) |
| L661 (N8) | `n8_dice_imagen.md` | coincide; reglas sin rotular (M4) |
| L332-333 (N7) | `n7_sin_vindr_cascada.md` | coincide; rango tomado por IC (m5) |
| L655 (N5) | `n5_cv_regla_b.md` | coincide |
| L335-346 (P4) | `exp048_ultra_digital/p4_resumen.txt` | coincide salvo 0,5915 → 0,592 / 0,591 |
| L216-221 (permutación, Holm, 56/44/4, 213/65/22, 222/67/11, 19/2/1) | `exp060_r1_contrastes/r1.json` | coincide |
| L423-451 (Tabla 5b, estratos) | `exp056_descripcion_tompei/tabla_tompei.csv` | coincide (295 en `val_ext`; 191/63/31/10; 260/35; 121/57/53/33/31) |
| L466-473 (FP por tipo de imagen y sensibilidad) | `r1_contrastes.md`, `tabla.json` | coincide en FP; la sensibilidad de CDD-CESM (0,929 / 0,952) no es la de cascada (0,881) (M5) |
| L78, L658 (12 miembros del campeón; 2 con VinDr) | `TESIS/DETECTOR/outputs/conjunto_heterogeneo/summary.json`, `estado/campeon.json` | coincide; la ruta citada no existe tal cual (m12) |
| L531 (A5, AdaBN) | `exp043_apuestas_dominio/tabla.log` | coincide (+0,088; +0,006) |
| L633 (campeón con prueba reportada el 26/10) | `estado/campeon.json` (`prueba_reportada`) | coincide |

**Origen que no existe tal cual:** `outputs/conjunto_heterogeneo/summary.json` (está en `TESIS/DETECTOR/outputs/`); `estado/` y `diario/` viven en `TESIS/AUTONOMO/`, no en `repo/`. Los documentos citados (`docs/r2_*.md`, `r1_*.md`, `mammoclip_preentreno.md`, `auditoria_prueba_exp022.md`, `scripts/r2_tabla2.py`) existen.
**No comprobado:** Tabla 5 (terciles, requiere el índice de cajas), A14 y T4 (copiadas del mapa, ya marcadas `[sin releer]`), IC de «Otra familia» (código de `exp048`), cifras de literatura (se contrastaron solo con `comparacion_literatura.md`, no con los artículos).
