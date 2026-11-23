# R1: contrastes pareados por paciente, composición y estabilidad del umbral (solo validación)

Análisis de robustez para el capítulo de resultados (`docs/revision_capitulo.md` §5, puntos 1 y 2). **No elige nada** ni cambia el candidato (E_V10 + `c_saml`) ni el protocolo. Solo validación: CBIS val, TOMPEI `val_ext`, CDD-CESM `val_ext`; no se calcula nada sobre la prueba. Origen: `/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp057_prueba_unica_saml/val/{campeon,ev10}_{cbis,propio}/` (`dice_por_masa_*.npz`, `evaluar_seg.json`) y `tabla.json`; código `scripts/r1_contrastes.py`; resultados completos en `/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp060_r1_contrastes/r1.json`. Figura: `/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/diario/2026-11-17/r1_contrastes.png`.

## 1. Diferencias pareadas (Dice de la detección de mayor puntuación; masa no hallada = 0)

Remuestreo de pacientes: 10000 réplicas (semilla 0). Permutación con cambio de signo por paciente, bilateral: exacta si hay ≤ 22 pacientes con diferencia no nula, si no 10⁶ cambios de signo (p = (1 + cuenta)/(1 + N)). 'Dif. masa' = media de las diferencias de todas las masas; 'Dif. paciente' = media de las medias por paciente. Gana A / B = pacientes en cuya media pareada es mayor el primer / segundo sistema.

| Base | Contraste (A − B) | Regla | Dice A | Dice B | Dif. masa [IC 95 %] | Dif. paciente [IC 95 %] | p perm. (masa) | p perm. (paciente) | Gana A / B / empate |
|---|---|---|---|---|---|---|---|---|---|
| CBIS val | candidato − campeón | (a) = (b) | 0,688 | 0,690 | -0,002 [-0,020; +0,016] | -0,008 [-0,031; +0,011] | 0,84 | 0,49 | 44 / 56 / 4 |
| CBIS val | (i) intermedio − campeón | (a) = (b) | 0,685 | 0,690 | -0,005 [-0,023; +0,012] | -0,010 [-0,032; +0,008] | 0,59 | 0,37 | 49 / 51 / 4 |
| CBIS val | (ii) candidato − intermedio | (a) = (b) | 0,688 | 0,685 | +0,003 [-0,003; +0,010] | +0,002 [-0,006; +0,010] | 0,36 | 0,67 | 45 / 53 / 6 |
| CBIS val | registrada: candidato(b) − campeón(a) | mixta | 0,688 | 0,690 | -0,002 [-0,020; +0,016] | -0,008 [-0,031; +0,011] | 0,84 | 0,49 | 44 / 56 / 4 |
| TOMPEI val_ext | candidato − campeón | (a) | 0,740 | 0,624 | +0,117 [+0,093; +0,141] | +0,117 [+0,093; +0,143] | ≤ 1e-6 | ≤ 1e-6 | 222 / 67 / 11 |
| TOMPEI val_ext | candidato − campeón | (b) | 0,713 | 0,593 | +0,120 [+0,094; +0,147] | +0,123 [+0,097; +0,150] | ≤ 1e-6 | ≤ 1e-6 | 213 / 65 / 22 |
| TOMPEI val_ext | (i) intermedio − campeón | (a) | 0,709 | 0,624 | +0,085 [+0,064; +0,108] | +0,086 [+0,063; +0,110] | ≤ 1e-6 | ≤ 1e-6 | 210 / 79 / 11 |
| TOMPEI val_ext | (i) intermedio − campeón | (b) | 0,683 | 0,593 | +0,091 [+0,066; +0,116] | +0,093 [+0,068; +0,119] | ≤ 1e-6 | ≤ 1e-6 | 199 / 79 / 22 |
| TOMPEI val_ext | (ii) candidato − intermedio | (a) | 0,740 | 0,709 | +0,031 [+0,023; +0,039] | +0,032 [+0,023; +0,040] | ≤ 1e-6 | ≤ 1e-6 | 206 / 83 / 11 |
| TOMPEI val_ext | (ii) candidato − intermedio | (b) | 0,713 | 0,683 | +0,029 [+0,021; +0,037] | +0,030 [+0,022; +0,037] | ≤ 1e-6 | ≤ 1e-6 | 199 / 77 / 24 |
| TOMPEI val_ext | registrada: candidato(b) − campeón(a) | mixta | 0,713 | 0,624 | +0,089 [+0,065; +0,113] | +0,090 [+0,065; +0,115] | ≤ 1e-6 | ≤ 1e-6 | 209 / 74 / 17 |
| CDD-CESM val_ext | candidato − campeón | (a) | 0,615 | 0,556 | +0,059 [+0,029; +0,095] | +0,067 [+0,037; +0,102] | 0,00042 (exacta) | 5,1e-05 (exacta) | 19 / 2 / 1 |
| CDD-CESM val_ext | candidato − campeón | (b) | 0,615 | 0,556 | +0,059 [+0,029; +0,095] | +0,067 [+0,037; +0,102] | 0,00042 (exacta) | 5,1e-05 (exacta) | 19 / 2 / 1 |
| CDD-CESM val_ext | (i) intermedio − campeón | (a) | 0,591 | 0,556 | +0,035 [+0,017; +0,055] | +0,032 [+0,018; +0,047] | 8,2e-05 (exacta) | 3e-05 (exacta) | 18 / 3 / 1 |
| CDD-CESM val_ext | (i) intermedio − campeón | (b) | 0,591 | 0,556 | +0,035 [+0,017; +0,055] | +0,032 [+0,018; +0,047] | 8,2e-05 (exacta) | 3e-05 (exacta) | 18 / 3 / 1 |
| CDD-CESM val_ext | (ii) candidato − intermedio | (a) | 0,615 | 0,591 | +0,024 [-0,001; +0,054] | +0,035 [+0,008; +0,067] | 0,093 (exacta) | 0,028 (exacta) | 14 / 7 / 1 |
| CDD-CESM val_ext | (ii) candidato − intermedio | (b) | 0,615 | 0,591 | +0,024 [-0,001; +0,054] | +0,035 [+0,008; +0,067] | 0,093 (exacta) | 0,028 (exacta) | 14 / 7 / 1 |
| CDD-CESM val_ext | registrada: candidato(b) − campeón(a) | mixta | 0,615 | 0,556 | +0,059 [+0,029; +0,095] | +0,067 [+0,037; +0,102] | 0,00042 (exacta) | 5,1e-05 (exacta) | 19 / 2 / 1 |

### IC t por paciente (media de medias por paciente; n = pacientes con masa)

| Base | Contraste, regla (b) | n pac. | Dif. paciente | IC 95 % t | IC 95 % bootstrap |
|---|---|---|---|---|---|
| CBIS val | candidato − campeón | 104 | -0,008 | [-0,029; +0,013] | [-0,031; +0,011] |
| CBIS val | (i) detector | 104 | -0,010 | [-0,030; +0,010] | [-0,032; +0,008] |
| CBIS val | (ii) segmentador | 104 | +0,002 | [-0,006; +0,010] | [-0,006; +0,010] |
| TOMPEI val_ext | candidato − campeón | 300 | +0,123 | [+0,096; +0,150] | [+0,097; +0,150] |
| TOMPEI val_ext | (i) detector | 300 | +0,093 | [+0,067; +0,119] | [+0,068; +0,119] |
| TOMPEI val_ext | (ii) segmentador | 300 | +0,030 | [+0,022; +0,037] | [+0,022; +0,037] |
| CDD-CESM val_ext | candidato − campeón | 22 | +0,067 | [+0,032; +0,102] | [+0,037; +0,102] |
| CDD-CESM val_ext | (i) detector | 22 | +0,032 | [+0,016; +0,047] | [+0,018; +0,047] |
| CDD-CESM val_ext | (ii) segmentador | 22 | +0,035 | [+0,003; +0,068] | [+0,008; +0,067] |

### Familia registrada de 9 contrastes con Holm (3 bases × {total, (i), (ii)}, regla (b))

p de la permutación con cambio de signo por paciente. Holm sobre los 9 p de cada estadístico (masa y paciente).

| Base | Contraste | Dif. masa | p perm. (masa) | p Holm (masa) | p perm. (paciente) | p Holm (paciente) |
|---|---|---|---|---|---|---|
| CBIS val | total | -0,002 | 0,84 | 1 | 0,49 | 1 |
| CBIS val | (i) detector | -0,005 | 0,59 | 1 | 0,37 | 1 |
| CBIS val | (ii) segmentador | +0,003 | 0,36 | 1 | 0,67 | 1 |
| TOMPEI val_ext | total | +0,120 | ≤ 1e-6 | ≤ 1e-5 | ≤ 1e-6 | ≤ 1e-5 |
| TOMPEI val_ext | (i) detector | +0,091 | ≤ 1e-6 | ≤ 1e-5 | ≤ 1e-6 | ≤ 1e-5 |
| TOMPEI val_ext | (ii) segmentador | +0,029 | ≤ 1e-6 | ≤ 1e-5 | ≤ 1e-6 | ≤ 1e-5 |
| CDD-CESM val_ext | total | +0,059 | 0,00042 (exacta) | 0,0021 | 5,1e-05 (exacta) | 0,00026 |
| CDD-CESM val_ext | (i) detector | +0,035 | 8,2e-05 (exacta) | 0,00049 | 3e-05 (exacta) | 0,00018 |
| CDD-CESM val_ext | (ii) segmentador | +0,024 | 0,093 (exacta) | 0,37 | 0,028 (exacta) | 0,11 |

Los p con cota (`≤ 1e-6`) son el mínimo alcanzable con 10⁶ permutaciones (ninguna alcanzó el estadístico observado); Holm se aplica a ese valor, así que el ajustado es una cota superior.

## 2. Reproducción de `tabla.json` (diferencias por masa, 5000 réplicas, misma función `ic_pareado`)

| Base | Diferencia | Mío | `tabla.json` | máx. diferencia absoluta |
|---|---|---|---|---|
| CBIS val | registrada: candidato(propio) - campeon(cbis) | -0,002 [-0,020; +0,016] | -0,002 [-0,020; +0,016] | 0,0e+00 |
| CBIS val | igual regla (cbis): candidato - campeon | -0,002 [-0,020; +0,016] | -0,002 [-0,020; +0,016] | 0,0e+00 |
| CBIS val | (i) detector (cbis): intermedio - campeon | -0,005 [-0,023; +0,012] | -0,005 [-0,023; +0,012] | 0,0e+00 |
| CBIS val | (ii) segmentador (cbis): candidato - intermedio | +0,003 [-0,003; +0,010] | +0,003 [-0,003; +0,010] | 0,0e+00 |
| CBIS val | igual regla (propio): candidato - campeon | -0,002 [-0,020; +0,016] | -0,002 [-0,020; +0,016] | 0,0e+00 |
| CBIS val | (i) detector (propio): intermedio - campeon | -0,005 [-0,023; +0,012] | -0,005 [-0,023; +0,012] | 0,0e+00 |
| CBIS val | (ii) segmentador (propio): candidato - intermedio | +0,003 [-0,003; +0,010] | +0,003 [-0,003; +0,010] | 0,0e+00 |
| CBIS val | (i) detector (registrada): intermedio(propio) - campeon(cbis) | -0,005 [-0,023; +0,012] | -0,005 [-0,023; +0,012] | 0,0e+00 |
| TOMPEI val_ext | registrada: candidato(propio) - campeon(cbis) | +0,089 [+0,065; +0,113] | +0,089 [+0,065; +0,113] | 0,0e+00 |
| TOMPEI val_ext | igual regla (cbis): candidato - campeon | +0,117 [+0,093; +0,141] | +0,117 [+0,093; +0,141] | 0,0e+00 |
| TOMPEI val_ext | (i) detector (cbis): intermedio - campeon | +0,085 [+0,063; +0,108] | +0,085 [+0,063; +0,108] | 0,0e+00 |
| TOMPEI val_ext | (ii) segmentador (cbis): candidato - intermedio | +0,031 [+0,023; +0,040] | +0,031 [+0,023; +0,040] | 0,0e+00 |
| TOMPEI val_ext | igual regla (propio): candidato - campeon | +0,120 [+0,094; +0,147] | +0,120 [+0,094; +0,147] | 0,0e+00 |
| TOMPEI val_ext | (i) detector (propio): intermedio - campeon | +0,091 [+0,066; +0,116] | +0,091 [+0,066; +0,116] | 0,0e+00 |
| TOMPEI val_ext | (ii) segmentador (propio): candidato - intermedio | +0,029 [+0,022; +0,037] | +0,029 [+0,022; +0,037] | 0,0e+00 |
| TOMPEI val_ext | (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,059 [+0,036; +0,082] | +0,059 [+0,036; +0,082] | 0,0e+00 |
| CDD-CESM val_ext | registrada: candidato(propio) - campeon(cbis) | +0,059 [+0,029; +0,095] | +0,059 [+0,029; +0,095] | 0,0e+00 |
| CDD-CESM val_ext | igual regla (cbis): candidato - campeon | +0,059 [+0,029; +0,095] | +0,059 [+0,029; +0,095] | 0,0e+00 |
| CDD-CESM val_ext | (i) detector (cbis): intermedio - campeon | +0,035 [+0,018; +0,055] | +0,035 [+0,018; +0,055] | 0,0e+00 |
| CDD-CESM val_ext | (ii) segmentador (cbis): candidato - intermedio | +0,024 [-0,001; +0,055] | +0,024 [-0,001; +0,055] | 0,0e+00 |
| CDD-CESM val_ext | igual regla (propio): candidato - campeon | +0,059 [+0,029; +0,095] | +0,059 [+0,029; +0,095] | 0,0e+00 |
| CDD-CESM val_ext | (i) detector (propio): intermedio - campeon | +0,035 [+0,018; +0,055] | +0,035 [+0,018; +0,055] | 0,0e+00 |
| CDD-CESM val_ext | (ii) segmentador (propio): candidato - intermedio | +0,024 [-0,001; +0,055] | +0,024 [-0,001; +0,055] | 0,0e+00 |
| CDD-CESM val_ext | (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,035 [+0,018; +0,055] | +0,035 [+0,018; +0,055] | 0,0e+00 |

## 3. Composición de cada base y FP/img por tipo de imagen

Imagen "con masa" = imagen de un paciente con alguna masa anotada en la base; "sin masa" = imagen de un paciente sin ninguna (el npz no guarda la imagen de cada masa, así que las imágenes contralaterales de un paciente con masa cuentan como "con masa"). La sensibilidad solo existe donde hay masas. "Sens. (centro)" = fracción de masas con una detección ≥ umbral cuyo centro cae en la caja (criterio de la FROC); "`hallada`" es la columna "Sens. al umbral" de `tabla.json` (criterio de la cascada), que en CDD-CESM es menor (37 de 42 frente a 40 de 42).

| Base | Imágenes | Pacientes | Con masa | Sin masa | Masas |
|---|---|---|---|---|---|
| CBIS val | 188 | 104 | 104 | 0 | 202 |
| TOMPEI val_ext | 614 | 409 | 300 | 109 | 320 |
| CDD-CESM val_ext | 121 | 59 | 22 | 37 | 42 |

FP/img = falsas alarmas por centro con puntuación ≥ umbral, entre las imágenes del tipo (IC 95 % por bootstrap de pacientes, 5000 réplicas).

| Base | Regla | Sistema | Umbral | FP/img total | FP/img con masa [IC] | FP/img sin masa [IC] | % imág. sin masa con ≥ 1 FP | Sens. (centro) | Sens. (`hallada` de la cascada) |
|---|---|---|---|---|---|---|---|---|---|
| CBIS val | (a) = (b) | candidato | 0,1234 | 1,01 | 1,01 [0,82; 1,20] | — | — | 0,871 | 0,871 |
| CBIS val | (a) = (b) | campeón | 0,1372 | 1,01 | 1,01 [0,83; 1,19] | — | — | 0,871 | 0,871 |
| TOMPEI val_ext | (b) | candidato | 0,1847 | 1,00 | 0,84 [0,74; 0,93] | 1,47 [1,26; 1,68] | 75 % | 0,906 | 0,906 |
| TOMPEI val_ext | (b) | campeón | 0,1712 | 1,00 | 0,89 [0,80; 0,99] | 1,31 [1,12; 1,52] | 73 % | 0,822 | 0,822 |
| TOMPEI val_ext | (a) | candidato | 0,1234 | 1,85 | 1,56 [1,42; 1,70] | 2,69 [2,43; 2,94] | 95 % | 0,956 | 0,956 |
| TOMPEI val_ext | (a) | campeón | 0,1372 | 1,38 | 1,21 [1,10; 1,33] | 1,86 [1,64; 2,09] | 85 % | 0,875 | 0,875 |
| CDD-CESM val_ext | (b) | candidato | 0,1139 | 1,01 | 0,71 [0,40; 1,13] | 1,23 [0,85; 1,66] | 61 % | 0,952 | 0,881 |
| CDD-CESM val_ext | (b) | campeón | 0,1174 | 1,01 | 0,79 [0,54; 1,12] | 1,17 [0,83; 1,54] | 61 % | 0,929 | 0,881 |
| CDD-CESM val_ext | (a) | candidato | 0,1234 | 0,93 | 0,65 [0,35; 1,04] | 1,13 [0,77; 1,53] | 58 % | 0,952 | 0,881 |
| CDD-CESM val_ext | (a) | campeón | 0,1372 | 0,79 | 0,62 [0,43; 0,88] | 0,91 [0,61; 1,25] | 49 % | 0,929 | 0,881 |

## 4. Estabilidad del umbral (b) por mitades de pacientes

50 particiones aleatorias de los pacientes de cada base en dos mitades (semilla 12345); el umbral a 1 FP/img se fija en la mitad A y se mide en la mitad B. Media y percentiles 2,5–97,5 sobre las particiones.

| Base | Sistema | Umbral base completa | Umbral mitad A (media; p2,5–p97,5) | FP/img en B (media; p2,5–p97,5) | Sens. en B (media; p2,5–p97,5) | Sens. base completa |
|---|---|---|---|---|---|---|
| CBIS val | candidato | 0,1234 | 0,1267; 0,1070–0,1456 | 0,99; 0,68–1,42 | 0,866; 0,817–0,913 | 0,871 |
| CBIS val | campeón | 0,1372 | 0,1406; 0,1213–0,1597 | 0,99; 0,72–1,42 | 0,870; 0,824–0,925 | 0,871 |
| TOMPEI val_ext | candidato | 0,1847 | 0,1848; 0,1761–0,1937 | 1,01; 0,85–1,21 | 0,907; 0,879–0,939 | 0,906 |
| TOMPEI val_ext | campeón | 0,1712 | 0,1718; 0,1608–0,1813 | 1,00; 0,85–1,18 | 0,824; 0,789–0,872 | 0,822 |
| CDD-CESM val_ext | candidato | 0,1139 | 0,1133; 0,0923–0,1331 | 1,08; 0,64–1,75 | 0,942; 0,895–1,000 | 0,952 |
| CDD-CESM val_ext | campeón | 0,1174 | 0,1157; 0,1003–0,1331 | 1,06; 0,62–1,45 | 0,934; 0,872–1,000 | 0,929 |

## 5. Lectura (análisis de robustez; no elige nada)

1. **CBIS val: el candidato no supera al campeón.** Total −0,002 por masa [−0,020; +0,016] y −0,008 por paciente [−0,031; +0,011]; permutación p = 0,84 (masa) y 0,49 (paciente). En media por paciente el campeón gana en más pacientes (56 frente a 44, 4 empates). La diferencia no es distinguible de cero ni a favor ni en contra; la regla (a) y la (b) coinciden en esta base por construcción.
2. **TOMPEI val_ext: el efecto es grande y robusto al método.** Regla (b): +0,120 por masa [+0,094; +0,147] y +0,123 por paciente [+0,097; +0,150]; p de permutación ≤ 10⁻⁶ (ninguna de 10⁶ permutaciones lo alcanza) y p de Holm ≤ 10⁻⁵ en los tres contrastes. Pero no es uniforme: el candidato gana en 213 de 300 pacientes, el campeón en 65 y 22 empatan; la media la arrastra una cola de pacientes con diferencias de +0,5 a +0,9, y unos pocos pacientes con −0,5 o menos. Con la regla (a) el resultado es parecido (+0,117); con la comparación registrada (candidato (b) frente a campeón (a)) es +0,089 [+0,065; +0,113]. La mitad del segmentador es pequeña (+0,029 [+0,021; +0,037]) y el detector aporta el grueso (+0,091).
3. **CDD-CESM val_ext: efecto positivo con 22 pacientes, y el segmentador no se distingue de cero.** Total +0,059 [+0,029; +0,095]; el candidato gana en 19 de 22 pacientes, p exacto = 0,00042 (masa) y 5·10⁻⁵ (paciente), p de Holm 0,0021 (masa) / 0,00026 (paciente); el IC t por paciente [+0,032; +0,102] es casi igual al bootstrap. El contraste (ii) segmentador (+0,024 por masa [−0,001; +0,054]) no supera Holm (p = 0,37 por masa, 0,11 por paciente), aunque por paciente su IC t [+0,003; +0,068] no incluye 0 sin ajustar. Con 22 pacientes y 42 masas los IC son anchos; las reglas (a) y (b) dan el mismo Dice en esta base (mismas masas halladas).
4. **El umbral (b) es poco preciso en las bases pequeñas, y las falsas alarmas se concentran en pacientes sin masa.** Al fijar el umbral en una mitad de pacientes, FP/img en la otra mitad sale 0,99 (CBIS; p2,5–p97,5 0,68–1,42), 1,01 (TOMPEI; 0,85–1,21) y 1,08 (CDD-CESM; 0,64–1,75) para el candidato, con sensibilidad (centro) de 0,866, 0,907 y 0,942 frente a 0,871, 0,906 y 0,952 con la base completa: es decir, el umbral de 1 FP/img de una base de 22 pacientes con masa es impreciso, aunque sin sesgo aparente. En las imágenes de pacientes sin masa el candidato da 1,47 FP/img en TOMPEI [1,26; 1,68] y 1,23 en CDD-CESM [0,85; 1,66], frente a 0,84 [0,74; 0,93] y 0,71 [0,40; 1,13] en las imágenes de pacientes con masa; el campeón da 1,31 y 1,17 en las primeras. Los dos sistemas dan más FP/img en pacientes sin masa que en los que tienen masa (el candidato algo más que el campeón en las primeras), y la comparación de Dice solo cubre las masas.
5. **Qué no se puede decir.** (i) Los IC y p tratan a los pacientes como independientes; los de CDD-CESM y los de CBIS dependen de pocos pacientes y de una sola partición de validación. (ii) Los 9 contrastes comparten masas, así que Holm es conservador pero no independiente. (iii) "Imagen con masa" es "imagen de paciente con masa": no distingue la imagen contralateral sin lesión. (iv) El Dice de la detección de mayor puntuación mezcla acierto del detector y calidad de máscara; no hay aquí un análisis por tamaño ni por densidad. (v) Nada de esto es prueba: es validación (`val_ext` incluido), no la prueba bloqueada.

