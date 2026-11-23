# Diseño: segmentador robusto a la escala y adaptado a digital solo con cajas (exp033-exp035)

Fecha: 12/11/2026 (sprint Fable, ronda de las 14:45). Todo se mide en validación (CBIS `val`, TOMPEI-CMMD `val_ext`).

## 1. Qué se sabe (origen de cada cifra)

| Hecho | CBIS val (película) | TOMPEI val_ext (digital) | Origen |
|---|---|---|---|
| Dice de cascada, todas las masas | 0,703 | 0,670 [0,634; 0,703] | exp028 |
| Dice de las masas halladas | 0,807 | 0,766 | exp028 |
| Dice con la caja anotada (solo segmentador) | 0,841 [0,825; 0,856] | 0,780 [0,763; 0,797] | exp031 |
| Sensibilidad al umbral de CBIS | 87,1 % (1,0 FP/img) | 87,5 % (1,38 FP/img) | exp028 |
| Dice con caja anotada si la ventana es 2,5× / 3,6× en vez de 3× | −0,051 / −0,060 | −0,018 / −0,071 | exp031 |
| Sensibilidad si se exige IoU ≥ 0,5 en vez de "centro dentro" | 78,7 % | 67,8 % | exp030 |

Lectura: (1) el segmentador campeón se entrenó siempre con la masa ocupando exactamente un tercio de la ventana y
pierde 0,05-0,07 de Dice con un error de ±20 % en el tamaño de la caja; (2) las cajas del detector no tienen el
tamaño exacto, sobre todo en digital (solo el 68 % de las masas de TOMPEI tiene una caja con IoU ≥ 0,5); (3) aun con
la caja perfecta, el segmentador pierde 0,06 al pasar de película a digital. Normalizar la intensidad en inferencia
no ayuda (exp031) y re-ventanear con la máscara predicha empeora (exp032).

## 2. Hipótesis

- **H1 (escala).** Entrenar con fluctuación de la escala de la ventana (recorte de 512·k px, k ~ logU[0,72; 1,39],
  reescalado a 512) hace al segmentador tolerante al error de tamaño de la caja y sube el Dice de la cascada en las
  dos bases sin tocar el detector.
- **H2 (cajas digitales).** Añadir al entrenamiento ventanas de masas de VinDr-Mammo (digital), de las que solo se
  conoce la caja, reduce la brecha película → digital del segmentador (Dice en TOMPEI) sin usar ninguna máscara
  digital y sin perder Dice en CBIS.

## 3. Fundamento (DOI verificados en Crossref, ver `docs/novedad.md`, tema b)

- Término de proyección de caja: Tian et al., BoxInst, CVPR 2021, DOI 10.1109/cvpr46437.2021.00540.
- Maestro-alumno con pseudo-máscaras filtradas por calidad: Cheng et al., BoxTeacher, CVPR 2023,
  DOI 10.1109/cvpr52729.2023.00307.
- Restricciones débiles en segmentación médica: Kervadec et al., Med. Image Anal. 2019, DOI 10.1016/j.media.2019.02.009.
- En `novedad.md` (tema b) no se encontró un segmentador de masas de mamografía entrenado con cajas mediante
  proyección o pseudo-máscaras y evaluado en una base digital externa con máscaras expertas. No se afirma novedad
  más allá de lo que esa búsqueda documenta.

## 4. Protocolo

Receta común (la del campeón, exp005 `r1_enc_convnext_t`): U-Net ConvNeXt-T, 60 épocas, lote 16, AdamW 3e-4,
OneCycle, pérdida BCE + Dice. Solo parches `train`/`val` de CBIS; la prueba no se lee. Época elegida con la
validación de CBIS (media del Dice con ventana centrada a k = 0,8; 1,0; 1,25), igual en todos los brazos.

| Brazo | Datos | Pérdida extra | Exp. |
|---|---|---|---|
| `base` (control de receta) | CBIS | — | exp033 |
| `esc` (H1) | CBIS + fluctuación de escala | — | exp033 |
| `P` | `esc` + 989 cajas de VinDr (split oficial de entrenamiento) | fuera de la caja = 0; proyección | exp034 |
| `S` | ídem | fuera de la caja = 0; pseudo-máscara del maestro `esc_s1` si IoU(caja de la pseudo-máscara, caja) ≥ 0,5 | exp034 |
| `PS` | ídem | las tres | exp034 |

Peso de la pérdida débil 0,5 con rampa lineal de 10 épocas; 8 ventanas de VinDr por cada 16 de CBIS. Dos semillas
por brazo. La prueba oficial de VinDr no se usa (queda para medir coherencia caja-máscara más adelante).

Evaluación (`evaluar_seg.py`): mismas detecciones y mismo umbral del campeón; solo cambia el segmentador, así que la
sensibilidad es idéntica y la diferencia de Dice es pareada masa a masa, con IC 95 % remuestreando pacientes. Se
informa cascada (todas / halladas) y caja anotada a 2,5×, 3× y 3,6×.

## 5. Criterios

- **Éxito de H1:** media de `esc` menos media de `base` en Dice de cascada (todas) > 0 con IC que no cruza 0 en
  CBIS val, y no negativa en TOMPEI val_ext.
- **Éxito de H2:** el mejor brazo con cajas menos `esc` > 0 con IC que no cruza 0 en TOMPEI val_ext (cascada), sin
  diferencia negativa significativa en CBIS val.
- **Fracaso:** IC que cruza 0 o diferencia negativa; se reporta igual y el campeón no cambia.
- **Cambio de campeón** (regla del objetivo): solo si mejora el Dice de cascada en CBIS val con 2 semillas o IC
  que no cruza 0.

## 6. Riesgos y sesgos conocidos

- Elegir entre P, S y PS mirando TOMPEI val_ext es optimista (3 brazos); la confirmación limpia es `test_ext`
  (bloqueada, la desbloquea Pablo).
- Las cajas de VinDr pueden no ser ajustadas: la proyección empujaría la máscara a crecer. Por eso se separan los
  brazos P y S.
- El maestro es `esc_s1`: los alumnos de semilla 1 comparten inicialización de datos con él; se mira también la semilla 2.
- VinDr (Hanoi) y CMMD/TOMPEI (China) son hospitales y equipos distintos: no hay pacientes compartidos.

## 7. Resultados (12/11/2026, validación; diferencias pareadas, IC 95 % por pacientes)

- **Corrección del protocolo.** El primer aumento de escala (parches de 768, exp033) remuestreaba dos veces y sesgaba al
  modelo hacia imágenes suavizadas (`esc_s1`: −0,032 en cascada CBIS). Se rehízo con parches de 1.536 px a 4,5× (un solo
  remuestreo, `--fuente hd`); todos los brazos de exp034, exp036 y exp038 usan esa fuente. exp033 con escala no se cita.
- **H1 (escala, exp034, 2 semillas): no confirmada.** Cascada `eschd` − `basehd`: CBIS −0,001 [−0,007; +0,004]; TOMPEI
  +0,001 [−0,004; +0,006]. La robustez existe (caja anotada a 3,6×: +0,018 CBIS, +0,057 TOMPEI) pero cuesta ~0,02 a 3×.
- **H2 (cajas de VinDr, exp036): negativa.** PS (2 semillas) − `eschd`: TOMPEI cascada −0,007 [−0,012; −0,001], caja anotada
  −0,004 [−0,011; +0,002]; S (1 semilla): −0,014 [−0,020; −0,007]. `P_s1` entrenado, sin evaluar.
- **H3 (añadida el 12/11): atenuación del contraste de la masa** (`entrenar_seg --p-atenuar 0.5`, exp038). Motivo: con caja
  anotada, el Dice en TOMPEI va de 0,715 a 0,830 del cuartil de menor al de mayor contraste (CBIS 0,822 a 0,842). Con 2 semillas,
  `conhd` − `basehd`: TOMPEI cascada +0,009 [+0,004; +0,013], caja anotada +0,010 [+0,001; +0,018]; CBIS cascada −0,005
  [−0,008; −0,002]. Frente al campeón en TOMPEI +0,005 [−0,000; +0,009]. Pendiente: 4 semillas y dosis p = 1,0 (en curso).
  Fuente relacionada: Cha et al., J. Med. Imaging 7(1), 2020, DOI 10.1117/1.JMI.7.1.012703 (SPIE; aceptación pendiente de Pablo).
  Sin búsqueda de novedad todavía: no se afirma que sea nuevo.
