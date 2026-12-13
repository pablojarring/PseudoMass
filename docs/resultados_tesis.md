# Resultados para la tesis (generado por `scripts/documento/tablas_tesis.py`; no editar a mano)

Todo en **validación** (CBIS `val`, TOMPEI-CMMD y CDD-CESM `val_ext`). Ninguna cifra de prueba. Campeón = 12 detectores + U-Net ConvNeXt-T; intermedio = E_V10 + segmentador del campeón; candidato = E_V10 + `c_sam` (SAM 2.1-L) y, desde el 15/11, el candidato oficial `c_saml` (SAM ViT-L, sección 2b).

## 1. Sistema completo en validación (Dice de cascada; masa no hallada = 0)

Origen: `exp057_prueba_unica_sam/val/tabla.json` (ablación con `c_sam`, SAM 2.1-L; ensayo de `scripts/sistema/prueba_unica.sh`, git 2d949761). Regla (a): umbral de 1 FP/img de CBIS val trasladado; regla (b): 1 FP/img en la validación de cada base.

| Base | Sistema | Regla | Mayor puntuación | Mejor detección | Halladas | Sens. al umbral | F1 de borde |
|---|---|---|---|---|---|---|---|
| cbis_val (202 masas) | campeon | (a) | 0,690 | 0,703 | 0,807 | 0,871 | 0,193 |
| cbis_val (202 masas) | intermedio | (a) | 0,685 | 0,705 | 0,809 | 0,871 | 0,190 |
| cbis_val (202 masas) | candidato | (a) | 0,685 | 0,699 | 0,803 | 0,871 | 0,158 |
| tompei_val_ext (320 masas) | campeon | (a) | 0,624 | 0,670 | 0,766 | 0,875 | 0,138 |
| tompei_val_ext (320 masas) | campeon | (b) | 0,593 | 0,623 | 0,758 | 0,822 | 0,131 |
| tompei_val_ext (320 masas) | intermedio | (a) | 0,709 | 0,743 | 0,777 | 0,956 | 0,170 |
| tompei_val_ext (320 masas) | intermedio | (b) | 0,683 | 0,709 | 0,783 | 0,906 | 0,165 |
| tompei_val_ext (320 masas) | candidato | (a) | 0,744 | 0,776 | 0,812 | 0,956 | 0,224 |
| tompei_val_ext (320 masas) | candidato | (b) | 0,716 | 0,740 | 0,816 | 0,906 | 0,219 |
| cesm_val_ext (42 masas) | campeon | (a) | 0,556 | 0,610 | 0,693 | 0,881 | 0,065 |
| cesm_val_ext (42 masas) | campeon | (b) | 0,556 | 0,623 | 0,707 | 0,881 | 0,065 |
| cesm_val_ext (42 masas) | intermedio | (a) | 0,591 | 0,654 | 0,742 | 0,881 | 0,086 |
| cesm_val_ext (42 masas) | intermedio | (b) | 0,591 | 0,656 | 0,745 | 0,881 | 0,086 |
| cesm_val_ext (42 masas) | candidato | (a) | 0,625 | 0,667 | 0,757 | 0,881 | 0,097 |
| cesm_val_ext (42 masas) | candidato | (b) | 0,625 | 0,668 | 0,759 | 0,881 | 0,097 |

## 2. Diferencias pareadas por masa (mayor puntuación; IC 95 % por paciente, 5.000 réplicas)

| Base | Contraste | Diferencia |
|---|---|---|
| cbis_val | igual regla (cbis): candidato - campeon | -0,005 [-0,023; +0,013] |
| cbis_val | (i) detector (cbis): intermedio - campeon | -0,005 [-0,023; +0,012] |
| cbis_val | (ii) segmentador (cbis): candidato - intermedio | +0,000 [-0,006; +0,006] |
| tompei_val_ext | registrada: candidato(propio) - campeon(cbis) | +0,092 [+0,068; +0,116] |
| tompei_val_ext | igual regla (cbis): candidato - campeon | +0,120 [+0,096; +0,144] |
| tompei_val_ext | (i) detector (cbis): intermedio - campeon | +0,085 [+0,063; +0,108] |
| tompei_val_ext | (ii) segmentador (cbis): candidato - intermedio | +0,034 [+0,027; +0,042] |
| tompei_val_ext | igual regla (propio): candidato - campeon | +0,123 [+0,097; +0,149] |
| tompei_val_ext | (i) detector (propio): intermedio - campeon | +0,091 [+0,066; +0,116] |
| tompei_val_ext | (ii) segmentador (propio): candidato - intermedio | +0,033 [+0,025; +0,040] |
| tompei_val_ext | (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,059 [+0,036; +0,082] |
| cesm_val_ext | registrada: candidato(propio) - campeon(cbis) | +0,069 [+0,038; +0,107] |
| cesm_val_ext | igual regla (cbis): candidato - campeon | +0,069 [+0,038; +0,107] |
| cesm_val_ext | (i) detector (cbis): intermedio - campeon | +0,035 [+0,018; +0,055] |
| cesm_val_ext | (ii) segmentador (cbis): candidato - intermedio | +0,034 [+0,008; +0,067] |
| cesm_val_ext | igual regla (propio): candidato - campeon | +0,069 [+0,038; +0,107] |
| cesm_val_ext | (i) detector (propio): intermedio - campeon | +0,035 [+0,018; +0,055] |
| cesm_val_ext | (ii) segmentador (propio): candidato - intermedio | +0,034 [+0,008; +0,067] |
| cesm_val_ext | (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,035 [+0,018; +0,055] |

Detector solo (FROC, criterio de centro e IoU ≥ 0,5; mAP):

| Base | Detector | Sens. 0,25 / 0,5 / 0,75 / 1 / 2 / 4 FP/img (centro) | Ídem con IoU ≥ 0,5 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| cbis_val | campeon | 0,743 / 0,817 / 0,851 / 0,871 / 0,916 / 0,936 | 0,550 / 0,688 / 0,738 / 0,757 / 0,817 / 0,896 | 0,651 | 0,265 |
| cbis_val | ev10 | 0,748 / 0,812 / 0,837 / 0,871 / 0,921 / 0,936 | 0,540 / 0,683 / 0,728 / 0,757 / 0,856 / 0,876 | 0,651 | 0,257 |
| tompei_val_ext | campeon | 0,553 / 0,697 / 0,759 / 0,822 / 0,916 / 0,966 | 0,338 / 0,434 / 0,497 / 0,547 / 0,694 / 0,797 | 0,358 | 0,143 |
| tompei_val_ext | ev10 | 0,762 / 0,838 / 0,875 / 0,906 / 0,956 / 0,969 | 0,572 / 0,681 / 0,719 / 0,756 / 0,822 / 0,878 | 0,541 | 0,243 |
| cesm_val_ext | campeon | 0,905 / 0,929 / 0,929 / 0,929 / 0,976 / 0,976 | 0,357 / 0,476 / 0,500 / 0,524 / 0,619 / 0,690 | 0,281 | 0,125 |
| cesm_val_ext | ev10 | 0,905 / 0,929 / 0,929 / 0,952 / 0,976 / 0,976 | 0,476 / 0,619 / 0,643 / 0,690 / 0,714 / 0,714 | 0,375 | 0,180 |

### 2b. Candidato oficial desde el 15/11: E_V10 + `c_saml` (maestro SAM ViT-L; ICCV 2023)

Origen: `exp057_prueba_unica_saml/val/tabla.json` (mismo guion, `SEGP=saml`, git a6bd288e). Regla (b), mayor puntuación; diferencia pareada con el campeón, IC 95 % por paciente.

| Base | Dice candidato `c_saml` (regla b) | Dice campeón (regla b) | Candidato − campeón (misma regla) | (i) detector | (ii) segmentador |
|---|---|---|---|---|---|
| cbis_val (202 masas) | 0,688 | 0,690 | -0,002 [-0,020; +0,016] | -0,005 [-0,023; +0,012] | +0,003 [-0,003; +0,010] |
| tompei_val_ext (320 masas) | 0,713 | 0,593 | +0,120 [+0,094; +0,147] | +0,091 [+0,066; +0,116] | +0,029 [+0,022; +0,037] |
| cesm_val_ext (42 masas) | 0,615 | 0,556 | +0,059 [+0,029; +0,095] | +0,035 [+0,018; +0,055] | +0,024 [-0,001; +0,055] |

### 2c. Métricas estándar de detección (FROC) y de segmentación, con IC 95 % por paciente

Origen: `exp057_prueba_unica_saml/val/tabla.json` (candidato oficial `c_saml`, git a6bd288e) y `exp057_prueba_unica_sam/val/tabla.json` (ablación `c_sam`, git 2d949761); solo validación. IC 95 % por bootstrap de pacientes (la detección: 2.000 réplicas; la segmentación: 5.000). Los detectores no dependen del segmentador: la detección del candidato es la de E_V10 (la misma con `c_sam` y con `c_saml`; se comprueba que las tablas de las dos carpetas coinciden).

**Detección.** Sensibilidad (TPR) a 0,25 / 0,5 / 0,75 / 1 / 2 / 4 falsos positivos por imagen (FP/img) y AUC de la FROC en [0, 1] FP/img (área bajo sensibilidad frente a FP/img entre 0 y 1; el ancho es 1, así que va de 0 a 1; exacta, por escalera). Acierto: IoU de cajas ≥ 0,1 (convención de Garrucho et al. 2022, la principal), centro de la detección dentro de la caja anotada, e IoU ≥ 0,5. Umbral de la FROC: el propio de cada base (curva completa, sin regla de umbral).

**cbis_val** (202 masas, 104 pacientes)

| Detector | Acierto | TPR a 0,25 FP/img | TPR a 0,5 FP/img | TPR a 0,75 FP/img | TPR a 1,0 FP/img | TPR a 2,0 FP/img | TPR a 4,0 FP/img | AUC FROC [0, 1] |
|---|---|---|---|---|---|---|---|---|
| Campeón | IoU ≥ 0,1 | 0,743 [0,617; 0,825] | 0,817 [0,735; 0,882] | 0,851 [0,794; 0,900] | 0,871 [0,812; 0,913] | 0,926 [0,884; 0,962] | 0,946 [0,914; 0,975] | 0,763 [0,691; 0,828] |
| Candidato | IoU ≥ 0,1 | 0,748 [0,633; 0,821] | 0,812 [0,754; 0,868] | 0,847 [0,784; 0,899] | 0,871 [0,817; 0,917] | 0,926 [0,886; 0,959] | 0,941 [0,904; 0,971] | 0,763 [0,694; 0,826] |
| Campeón | centro | 0,743 [0,617; 0,825] | 0,817 [0,735; 0,882] | 0,851 [0,794; 0,900] | 0,871 [0,813; 0,913] | 0,916 [0,873; 0,950] | 0,936 [0,902; 0,968] | 0,763 [0,691; 0,828] |
| Candidato | centro | 0,748 [0,633; 0,820] | 0,812 [0,754; 0,868] | 0,837 [0,783; 0,895] | 0,871 [0,813; 0,915] | 0,921 [0,880; 0,955] | 0,936 [0,897; 0,967] | 0,762 [0,693; 0,825] |
| Campeón | IoU ≥ 0,5 | 0,550 [0,435; 0,684] | 0,688 [0,594; 0,759] | 0,738 [0,648; 0,804] | 0,757 [0,683; 0,827] | 0,817 [0,758; 0,870] | 0,896 [0,846; 0,934] | 0,621 [0,533; 0,704] |
| Candidato | IoU ≥ 0,5 | 0,540 [0,443; 0,670] | 0,683 [0,579; 0,758] | 0,728 [0,648; 0,793] | 0,757 [0,683; 0,835] | 0,856 [0,793; 0,902] | 0,876 [0,831; 0,920] | 0,617 [0,531; 0,700] |

**tompei_val_ext** (320 masas, 300 pacientes)

| Detector | Acierto | TPR a 0,25 FP/img | TPR a 0,5 FP/img | TPR a 0,75 FP/img | TPR a 1,0 FP/img | TPR a 2,0 FP/img | TPR a 4,0 FP/img | AUC FROC [0, 1] |
|---|---|---|---|---|---|---|---|---|
| Campeón | IoU ≥ 0,1 | 0,525 [0,457; 0,588] | 0,662 [0,604; 0,724] | 0,741 [0,675; 0,790] | 0,794 [0,740; 0,847] | 0,891 [0,851; 0,927] | 0,950 [0,923; 0,980] | 0,610 [0,559; 0,659] |
| Candidato | IoU ≥ 0,1 | 0,756 [0,691; 0,809] | 0,828 [0,777; 0,873] | 0,859 [0,810; 0,903] | 0,903 [0,858; 0,939] | 0,959 [0,933; 0,984] | 0,975 [0,950; 0,994] | 0,772 [0,727; 0,813] |
| Campeón | centro | 0,553 [0,485; 0,614] | 0,697 [0,629; 0,747] | 0,759 [0,701; 0,810] | 0,822 [0,769; 0,866] | 0,916 [0,882; 0,948] | 0,966 [0,939; 0,987] | 0,631 [0,579; 0,679] |
| Candidato | centro | 0,762 [0,701; 0,815] | 0,838 [0,788; 0,882] | 0,875 [0,826; 0,912] | 0,906 [0,864; 0,940] | 0,956 [0,929; 0,980] | 0,969 [0,943; 0,990] | 0,780 [0,736; 0,820] |
| Campeón | IoU ≥ 0,5 | 0,338 [0,281; 0,402] | 0,434 [0,381; 0,504] | 0,497 [0,436; 0,558] | 0,547 [0,483; 0,607] | 0,694 [0,639; 0,748] | 0,797 [0,749; 0,846] | 0,413 [0,362; 0,467] |
| Candidato | IoU ≥ 0,5 | 0,572 [0,507; 0,635] | 0,681 [0,622; 0,742] | 0,719 [0,665; 0,776] | 0,756 [0,698; 0,810] | 0,822 [0,775; 0,872] | 0,878 [0,834; 0,918] | 0,626 [0,572; 0,679] |

**cesm_val_ext** (42 masas, 22 pacientes)

| Detector | Acierto | TPR a 0,25 FP/img | TPR a 0,5 FP/img | TPR a 0,75 FP/img | TPR a 1,0 FP/img | TPR a 2,0 FP/img | TPR a 4,0 FP/img | AUC FROC [0, 1] |
|---|---|---|---|---|---|---|---|---|
| Campeón | IoU ≥ 0,1 | 0,619 [0,364; 0,875] | 0,786 [0,574; 0,923] | 0,810 [0,681; 0,939] | 0,833 [0,700; 0,957] | 0,857 [0,754; 0,973] | 0,905 [0,795; 1,000] | 0,680 [0,521; 0,844] |
| Candidato | IoU ≥ 0,1 | 0,762 [0,544; 0,921] | 0,786 [0,645; 0,955] | 0,857 [0,690; 0,974] | 0,881 [0,763; 1,000] | 0,905 [0,795; 1,000] | 0,929 [0,825; 1,000] | 0,751 [0,600; 0,897] |
| Campeón | centro | 0,905 [0,786; 0,976] | 0,929 [0,833; 1,000] | 0,929 [0,846; 1,000] | 0,929 [0,861; 1,000] | 0,976 [0,905; 1,000] | 0,976 [0,914; 1,000] | 0,871 [0,782; 0,946] |
| Candidato | centro | 0,905 [0,800; 0,978] | 0,929 [0,838; 1,000] | 0,929 [0,854; 1,000] | 0,952 [0,872; 1,000] | 0,976 [0,903; 1,000] | 0,976 [0,914; 1,000] | 0,901 [0,809; 0,969] |
| Campeón | IoU ≥ 0,5 | 0,357 [0,193; 0,594] | 0,476 [0,297; 0,675] | 0,500 [0,333; 0,682] | 0,524 [0,340; 0,698] | 0,619 [0,415; 0,824] | 0,690 [0,538; 0,846] | 0,423 [0,263; 0,595] |
| Candidato | IoU ≥ 0,5 | 0,476 [0,259; 0,700] | 0,619 [0,364; 0,818] | 0,643 [0,467; 0,861] | 0,690 [0,500; 0,865] | 0,714 [0,551; 0,872] | 0,714 [0,556; 0,884] | 0,547 [0,356; 0,737] |

**Segmentación.** IoU de máscaras y distancia de Hausdorff al 95 % (HD95) entre la máscara predicha y la anotada, **medias sobre las masas halladas** (la detección de mayor puntuación que acierta la masa es la que se segmenta; las masas no halladas no entran). HD95 en **píxeles de la ventana de evaluación**: la ventana es de 512 × 512 px y mide 3 veces el lado de la caja detectada (no son píxeles de la imagen original ni milímetros); una predicción vacía vale la diagonal (724 px). Como el conjunto de masas halladas cambia con el detector, las filas con detector distinto no comparan las mismas masas (en TOMPEI, regla (b), el campeón halla 263 de 320 y el candidato 290): para comparar segmentadores a igual detector, usar las filas con E_V10 (candidato `c_saml` frente a ablación `c_sam`). Regla (a): umbral de 1 FP/img de CBIS val trasladado; regla (b): 1 FP/img en la validación de cada base.

| Base | Sistema | Regla | Masas halladas | IoU de halladas [IC 95 %] | HD95 de halladas, px [IC 95 %] |
|---|---|---|---|---|---|
| cbis_val | campeón | (a) | 176 de 202 | 0,671 [0,645; 0,697] | 55,5 [47,9; 64,8] |
| cbis_val | candidato `c_saml` (oficial) | (a) | 176 de 202 | 0,670 [0,643; 0,695] | 56,3 [48,5; 65,3] |
| cbis_val | ablación `c_sam` | (a) | 176 de 202 | 0,665 [0,639; 0,691] | 57,0 [49,0; 66,1] |
| tompei_val_ext | campeón | (a) | 280 de 320 | 0,579 [0,557; 0,602] | 96,4 [88,4; 104,1] |
| tompei_val_ext | campeón | (b) | 263 de 320 | 0,587 [0,565; 0,611] | 95,5 [87,3; 103,6] |
| tompei_val_ext | candidato `c_saml` (oficial) | (a) | 306 de 320 | 0,660 [0,637; 0,684] | 72,8 [65,3; 80,5] |
| tompei_val_ext | candidato `c_saml` (oficial) | (b) | 290 de 320 | 0,673 [0,651; 0,695] | 69,7 [62,7; 77,0] |
| tompei_val_ext | ablación `c_sam` | (a) | 306 de 320 | 0,665 [0,642; 0,689] | 72,5 [65,0; 80,4] |
| tompei_val_ext | ablación `c_sam` | (b) | 290 de 320 | 0,678 [0,656; 0,700] | 69,2 [62,2; 76,6] |
| cesm_val_ext | campeón | (a) | 37 de 42 | 0,483 [0,421; 0,537] | 117,2 [91,0; 145,9] |
| cesm_val_ext | campeón | (b) | 37 de 42 | 0,483 [0,421; 0,537] | 117,2 [91,0; 145,9] |
| cesm_val_ext | candidato `c_saml` (oficial) | (a) | 37 de 42 | 0,560 [0,486; 0,632] | 99,4 [70,6; 130,4] |
| cesm_val_ext | candidato `c_saml` (oficial) | (b) | 37 de 42 | 0,560 [0,486; 0,632] | 99,4 [70,6; 130,4] |
| cesm_val_ext | ablación `c_sam` | (a) | 37 de 42 | 0,576 [0,501; 0,651] | 97,7 [68,2; 128,6] |
| cesm_val_ext | ablación `c_sam` | (b) | 37 de 42 | 0,576 [0,501; 0,651] | 97,7 [68,2; 128,6] |


## 3. H4: cajas digitales (VinDr, sin máscaras) en el entrenamiento del detector

Todo en validación. Cada subsección dice su origen. La base de partida es película (CBIS-DDSM, con máscaras); VinDr-Mammo aporta solo cajas de masa digitales.

### 3a. Efecto de añadir VinDr al entrenamiento: 60 Faster R-CNN ya entrenados (sin entrenar nada nuevo)

Origen: `exp041_factores_digital/tabla.csv` (66 filas: 60 anteriores a la réplica + 6 detectores `exp042_*`, que se tratan aparte). Sensibilidad a 1 FP/img (criterio de centro, umbral propio de cada base). IC 95 % por **bootstrap sobre detectores** (5.000 réplicas, cada grupo remuestreado por separado; no es variación entre pacientes: los detectores comparten datos y a veces semilla, `docs/historico/diseno_detector_digital.md`).

| Grupo | n | Sens. 1 FP/img CBIS val (media ± DE) | TOMPEI val_ext (media ± DE) |
|---|---|---|---|
| Sin VinDr | 42 | 0,819 ± 0,026 | 0,683 ± 0,062 |
| Con VinDr, aspecto digital (sin transformar, ISS o FDA) | 15 | 0,836 ± 0,015 | 0,874 ± 0,017 |
| Con VinDr transformado a estilo película | 3 | 0,818 ± 0,010 | 0,754 ± 0,024 |
| Con VinDr (los dos anteriores) | 18 | 0,833 ± 0,015 | 0,854 ± 0,049 |

| Contraste (sensibilidad a 1 FP/img) | CBIS val | TOMPEI val_ext |
|---|---|---|
| `vindr`=1 − `vindr`=0 (18 − 42) | +0,014 [+0,003; +0,024] | +0,171 [+0,141; +0,199] |
| VinDr aspecto digital − sin VinDr (15 − 42) | +0,017 [+0,006; +0,027] | +0,191 [+0,171; +0,211] |
| VinDr estilo película − sin VinDr (3 − 42) | -0,000 [-0,013; +0,012] | +0,071 [+0,043; +0,101] |
| Modelo lineal ajustado por arquitectura: VinDr aspecto digital (bootstrap de detectores, 2.000 réplicas) | +0,018 [+0,008; +0,027] | +0,192 [+0,172; +0,212] |
| Ídem: VinDr estilo película (bootstrap de detectores, 2.000 réplicas) | +0,009 [-0,006; +0,021] | +0,088 [+0,000; +0,121] |

- Réplica con detectores nuevos (los 6 `exp042_*`, con VinDr, entrenados después de registrar la predicción): sensibilidad a 1 FP/img en TOMPEI val_ext 0,889 ± 0,010 (mín. 0,875; máx. 0,897), en CBIS val 0,856 (misma tabla).
- Para comparar: el modelo lineal con más factores (Cutout, tasa de aprendizaje, EMA, etc.) de la ronda del 13/11 dio **+0,202 [+0,182; +0,224]** en TOMPEI y +0,017 [+0,005; +0,028] en CBIS; con VinDr en estilo película +0,088 [+0,000; +0,109] (cifras copiadas de `diario/2026-11-13.md`, línea 31, y `docs/historico/diseno_detector_digital.md`, sección Resultados; ese modelo no está en un archivo; el contraste simple (15 − 42) y el modelo ajustado por arquitectura de arriba son de este guion y dan +0,191 y +0,192, unas 0,01 menos que +0,202). Cinco pares emparejados exactos (misma arquitectura, tasa y EMA; solo cambia VinDr): TOMPEI +0,196, CBIS +0,012 (mismo diario).
- Control "VinDr con estilo película": a igual número de lesiones digitales, convertirlas a aspecto de película reduce el efecto a menos de la mitad (el contraste de arriba con 3 detectores; IC muy ancho por n = 3). Lo que protege es el aspecto digital de las cajas, no tener más lesiones.

### 3b. Conjuntos con VinDr frente al campeón y réplicas con otras familias de detectores

Dice de cascada con la detección de mayor puntuación (emparejada por centro con la anotación) y diferencia pareada con el campeón (12 detectores heterogéneos, 2 de ellos con cajas de VinDr en el entrenamiento y el resto solo con película, + U-Net ConvNeXt-T), IC 95 % por paciente. Regla (a): umbral de 1 FP/img de CBIS val trasladado; regla (b): 1 FP/img en la validación de cada base. Mismo segmentador (el del campeón) en todas las filas: solo cambia el detector.

Orígenes: `exp041_factores_digital/conjuntos_v10.json` (E_V10, E_V6n, E_V), `exp048_ultra_digital/conjuntos.json` (CBIS, TOMPEI) y `exp048_ultra_digital/cesm/conjuntos.json` (CDD-CESM) para H14, U4V, U4P; `exp047_cdd_cesm/conjuntos.json` (CDD-CESM de E_V10, E_V6n, E_V).

| Base | Conjunto | Dice (a) (dif. con el campeón) | Dice (b) (dif. con el campeón) |
|---|---|---|---|
| cbis_val | E_V10: 10 Faster R-CNN con VinDr | 0,685 (-0,005 [-0,022; +0,011]) | 0,685 (-0,005 [-0,022; +0,011]) |
| cbis_val | E_V6n: réplica, 6 detectores nuevos con VinDr | 0,688 (-0,002 [-0,020; +0,016]) | 0,688 (-0,002 [-0,020; +0,016]) |
| cbis_val | E_V: 4 con VinDr (los del hallazgo original) | 0,673 (-0,017 [-0,040; +0,004]) | 0,673 (-0,017 [-0,040; +0,004]) |
| cbis_val | H14: E_V10 + U4V (heterogéneo) | 0,681 (-0,009 [-0,021; -0,000]) | 0,681 (-0,009 [-0,021; -0,000]) |
| cbis_val | U4V: réplica, 4 Ultralytics (YOLO11-L/X, RT-DETR-X) con VinDr | 0,664 (-0,027 [-0,051; -0,004]) | 0,664 (-0,027 [-0,051; -0,004]) |
| cbis_val | U4P: 4 Ultralytics iguales sin VinDr | 0,661 (-0,030 [-0,061; -0,001]) | 0,661 (-0,030 [-0,061; -0,001]) |
| cbis_val | Campeón (referencia) | 0,690 | 0,690 |
| tompei_val_ext | E_V10: 10 Faster R-CNN con VinDr | 0,709 (+0,085 [+0,063; +0,108]) | 0,683 (+0,091 [+0,066; +0,117]) |
| tompei_val_ext | E_V6n: réplica, 6 detectores nuevos con VinDr | 0,703 (+0,079 [+0,059; +0,101]) | 0,682 (+0,089 [+0,066; +0,115]) |
| tompei_val_ext | E_V: 4 con VinDr (los del hallazgo original) | 0,706 (+0,082 [+0,060; +0,105]) | 0,683 (+0,091 [+0,064; +0,119]) |
| tompei_val_ext | H14: E_V10 + U4V (heterogéneo) | 0,709 (+0,085 [+0,063; +0,109]) | 0,681 (+0,088 [+0,063; +0,116]) |
| tompei_val_ext | U4V: réplica, 4 Ultralytics (YOLO11-L/X, RT-DETR-X) con VinDr | 0,650 (+0,027 [-0,001; +0,053]) | 0,598 (+0,005 [-0,025; +0,035]) |
| tompei_val_ext | U4P: 4 Ultralytics iguales sin VinDr | 0,399 (-0,225 [-0,262; -0,190]) | 0,381 (-0,212 [-0,249; -0,175]) |
| tompei_val_ext | Campeón (referencia) | 0,624 | 0,593 |
| cesm_val_ext | E_V10: 10 Faster R-CNN con VinDr | 0,591 (+0,035 [+0,017; +0,055]) | 0,591 (+0,035 [+0,017; +0,055]) |
| cesm_val_ext | E_V6n: réplica, 6 detectores nuevos con VinDr | 0,593 (+0,037 [+0,017; +0,058]) | 0,593 (+0,037 [+0,017; +0,058]) |
| cesm_val_ext | E_V: 4 con VinDr (los del hallazgo original) | 0,591 (+0,035 [+0,017; +0,054]) | 0,591 (+0,035 [+0,017; +0,054]) |
| cesm_val_ext | H14: E_V10 + U4V (heterogéneo) | 0,608 (+0,052 [+0,027; +0,082]) | 0,608 (+0,052 [+0,027; +0,082]) |
| cesm_val_ext | U4V: réplica, 4 Ultralytics (YOLO11-L/X, RT-DETR-X) con VinDr | 0,576 (+0,020 [-0,042; +0,074]) | 0,576 (+0,020 [-0,042; +0,074]) |
| cesm_val_ext | U4P: 4 Ultralytics iguales sin VinDr | 0,413 (-0,143 [-0,231; -0,059]) | 0,423 (-0,133 [-0,228; -0,046]) |
| cesm_val_ext | Campeón (referencia) | 0,556 | 0,556 |

Réplica en otras familias, por detector (`exp048_ultra_digital/tabla_ultra.json`; sensibilidad a 1 FP/img, criterio de centro, umbral propio de cada base):

| Detector | CBIS val | TOMPEI val_ext | CDD-CESM val_ext |
|---|---|---|---|
| ultra_rtdetr_x_s0 | 0,743 | 0,319 | 0,524 |
| ultra_rtdetr_x_vd_s0 | 0,802 | 0,647 | 0,905 |
| ultra_yolo11l_s0 | 0,708 | 0,559 | 0,643 |
| ultra_yolo11l_s1 | 0,738 | 0,562 | 0,667 |
| ultra_yolo11l_vd_s0 | 0,733 | 0,716 | 0,738 |
| ultra_yolo11l_vd_s1 | 0,733 | 0,713 | 0,786 |
| ultra_yolo11x_s0 | 0,723 | 0,512 | 0,571 |
| ultra_yolo11x_vd_s0 | 0,713 | 0,669 | 0,738 |

| Con VinDr (4) − sin VinDr (4), mismas arquitecturas | Diferencia de medias [IC 95 % bootstrap sobre los 4 detectores] |
|---|---|
| CBIS val | +0,017 [-0,012; +0,057] |
| TOMPEI val_ext | +0,198 [+0,115; +0,312] |
| CDD-CESM val_ext | +0,190 [+0,107; +0,280] |

Efecto de VinDr en el conjunto de 4 Ultralytics (U4V − U4P, regla b, Dice de cascada; diferencia de dos conjuntos, sin IC pareado aquí): tompei_val_ext +0,217 (mayor puntuación), +0,220 (mejor detección); cesm_val_ext +0,153 (mayor puntuación), +0,174 (mejor detección).

Con n = 4 por brazo el IC es indicativo (los detectores no son independientes: hay pares con la misma arquitectura y semilla). El efecto de VinDr se repite en las tres familias (Faster R-CNN, YOLO11, RT-DETR); el conjunto heterogéneo H14 no mejora a E_V10 en CBIS val ni en TOMPEI (comparar las filas H14 y E_V10 de arriba).

### 3c. P4: ¿cuántos detectores hacen falta? (subconjuntos de los 10 de E_V10; Dice de cascada con la detección de mayor puntuación)

Origen: `exp048_ultra_digital/p4_resumen.txt` (de `p4_subconjuntos.json` y `cesm/p4_subconjuntos.json`; sin entrenar nada). Media ± DE sobre los subconjuntos de cada tamaño (n = nº de subconjuntos evaluados; el tamaño 10 es el conjunto completo, un solo subconjunto en TOMPEI y CDD-CESM y dos en CBIS val: DE no informativa). Mismo segmentador del campeón.

Regla (b): 1 FP/img en la validación de cada base:

| Detectores | CBIS val | TOMPEI val_ext | CDD-CESM val_ext |
|---|---|---|---|
| 1 | 0,672 ± 0,012 (n=20) | 0,665 ± 0,010 (n=10) | 0,587 ± 0,010 (n=10) |
| 2 | 0,685 ± 0,008 (n=16) | 0,672 ± 0,012 (n=8) | 0,592 ± 0,008 (n=8) |
| 4 | 0,688 ± 0,009 (n=16) | 0,680 ± 0,005 (n=8) | 0,590 ± 0,003 (n=8) |
| 6 | 0,686 ± 0,009 (n=16) | 0,684 ± 0,002 (n=8) | 0,590 ± 0,004 (n=8) |
| 10 | 0,685 ± 0,000 (n=2) | 0,683 ± 0,000 (n=1) | 0,592 ± 0,000 (n=1) |

Regla (a): umbral de 1 FP/img de CBIS val trasladado:

| Detectores | CBIS val | TOMPEI val_ext | CDD-CESM val_ext |
|---|---|---|---|
| 1 | 0,672 ± 0,012 (n=20) | 0,692 ± 0,012 (n=10) | 0,589 ± 0,008 (n=10) |
| 2 | 0,685 ± 0,008 (n=16) | 0,702 ± 0,010 (n=8) | 0,590 ± 0,006 (n=8) |
| 4 | 0,688 ± 0,009 (n=16) | 0,704 ± 0,006 (n=8) | 0,590 ± 0,003 (n=8) |
| 6 | 0,686 ± 0,009 (n=16) | 0,705 ± 0,003 (n=8) | 0,590 ± 0,004 (n=8) |
| 10 | 0,685 ± 0,000 (n=2) | 0,709 ± 0,000 (n=1) | 0,592 ± 0,000 (n=1) |

**Con 4 detectores el Dice queda a ≤ 0,003 de los 10 con la regla (b) en las tres bases** (|10 − 4|: CBIS val 0,002; TOMPEI val_ext 0,003; CDD-CESM val_ext 0,001). Con la regla (a) la brecha máxima es 0,005 (TOMPEI val_ext), es decir, mayor que 0,003; la frase "≤ 0,003" vale solo para la regla (b). Un solo detector queda a 0,015 por debajo de 4 en TOMPEI (regla b), y de 4 a 10 el Dice casi no cambia.

## 4. Efectos de entrenamiento del segmentador, con la varianza entre semillas

Cajas de E_V10. "Pacientes": IC por bootstrap de pacientes con los modelos fijos. "Con semillas": varianza de pacientes + varianza entre semillas (cuantil t), `massfeat/autonomo/incertidumbre_semillas.py`. Manda el segundo.

| Contraste | Serie | Dif. [IC pacientes] | IC con semillas | Origen |
|---|---|---|---|---|
| A16: pseudo-máscaras de SAM 2.1 (`sam` − `ev4`), 6 semillas | TOMPEI cascada | +0,013 [+0,007; +0,018] | [+0,004; +0,021] | `exp054_pseudo_sam/eval2_ev10` |
| A16: pseudo-máscaras de SAM 2.1 (`sam` − `ev4`), 6 semillas | TOMPEI caja anotada | +0,024 [+0,017; +0,032] | [+0,008; +0,040] | `exp054_pseudo_sam/eval2_ev10` |
| A16: pseudo-máscaras de SAM 2.1 (`sam` − `ev4`), 6 semillas | CBIS cascada | -0,003 [-0,005; +0,000] | [-0,008; +0,003] | `exp054_pseudo_sam/eval2_ev10` |
| Control: elipse inscrita como máscara (`elipse` − `ev4`), 4 semillas | TOMPEI cascada | -0,034 [-0,041; -0,027] | [-0,049; -0,019] | `exp054_pseudo_sam/eval7_ev10` |
| Control: elipse inscrita como máscara (`elipse` − `ev4`), 4 semillas | TOMPEI caja anotada | -0,043 [-0,051; -0,034] | [-0,070; -0,015] | `exp054_pseudo_sam/eval7_ev10` |
| Control: elipse inscrita como máscara (`elipse` − `ev4`), 4 semillas | CBIS cascada | -0,002 [-0,005; +0,001] | [-0,007; +0,003] | `exp054_pseudo_sam/eval7_ev10` |
| A16 frente al control de la elipse (`sam` − `elipse`), 4 semillas | TOMPEI cascada | +0,045 [+0,038; +0,053] | [+0,031; +0,060] | `exp054_pseudo_sam/eval7_ev10` |
| A16 frente al control de la elipse (`sam` − `elipse`), 4 semillas | TOMPEI caja anotada | +0,065 [+0,058; +0,072] | [+0,044; +0,086] | `exp054_pseudo_sam/eval7_ev10` |
| A16 frente al control de la elipse (`sam` − `elipse`), 4 semillas | CBIS cascada | -0,001 [-0,004; +0,003] | [-0,005; +0,004] | `exp054_pseudo_sam/eval7_ev10` |
| Maestro SAM ViT-L (`saml` − `ev4`), 4 semillas | TOMPEI cascada | +0,011 [+0,004; +0,017] | [-0,001; +0,022] | `exp054_pseudo_sam/eval6b_ev10` |
| Maestro SAM ViT-L (`saml` − `ev4`), 4 semillas | TOMPEI caja anotada | +0,020 [+0,011; +0,029] | [-0,007; +0,046] | `exp054_pseudo_sam/eval6b_ev10` |
| Maestro SAM ViT-L (`saml` − `ev4`), 4 semillas | CBIS cascada | -0,001 [-0,004; +0,003] | [-0,006; +0,005] | `exp054_pseudo_sam/eval6b_ev10` |
| Maestro SAM ViT-L, 6 semillas (`saml` − `ev4`), eval8 | TOMPEI cascada | +0,009 [+0,003; +0,016] | [-0,001; +0,019] | `exp054_pseudo_sam/eval8_ev10` |
| Maestro SAM ViT-L, 6 semillas (`saml` − `ev4`), eval8 | TOMPEI caja anotada | +0,018 [+0,010; +0,026] | [+0,002; +0,034] | `exp054_pseudo_sam/eval8_ev10` |
| Maestro SAM ViT-L, 6 semillas (`saml` − `ev4`), eval8 | CBIS cascada | +0,001 [-0,002; +0,004] | [-0,004; +0,006] | `exp054_pseudo_sam/eval8_ev10` |
| Maestro SAM ViT-L frente a SAM 2.1 (`saml` − `sam`), 6 semillas, eval8 | TOMPEI cascada | -0,004 [-0,006; -0,001] | [-0,012; +0,005] | `exp054_pseudo_sam/eval8_ev10` |
| Maestro SAM ViT-L frente a SAM 2.1 (`saml` − `sam`), 6 semillas, eval8 | TOMPEI caja anotada | -0,006 [-0,013; -0,000] | [-0,016; +0,005] | `exp054_pseudo_sam/eval8_ev10` |
| Maestro SAM ViT-L frente a SAM 2.1 (`saml` − `sam`), 6 semillas, eval8 | CBIS cascada | +0,004 [+0,001; +0,006] | [-0,001; +0,008] | `exp054_pseudo_sam/eval8_ev10` |
| Maestro MedSAM (`medsam` − `ev4`), 4 semillas | TOMPEI cascada | -0,012 [-0,021; -0,004] | [-0,037; +0,013] | `exp054_pseudo_sam/eval6b_ev10` |
| Maestro MedSAM (`medsam` − `ev4`), 4 semillas | TOMPEI caja anotada | +0,005 [-0,005; +0,015] | [-0,023; +0,033] | `exp054_pseudo_sam/eval6b_ev10` |
| Maestro MedSAM (`medsam` − `ev4`), 4 semillas | CBIS cascada | +0,001 [-0,002; +0,004] | [-0,004; +0,006] | `exp054_pseudo_sam/eval6b_ev10` |
| Dosis 1/8 de las cajas (`octavo` − `ev4`), 4 semillas | TOMPEI cascada | +0,007 [+0,002; +0,014] | [-0,006; +0,021] | `exp054_pseudo_sam/eval5_ev10` |
| Dosis 1/8 de las cajas (`octavo` − `ev4`), 4 semillas | TOMPEI caja anotada | +0,024 [+0,018; +0,031] | [-0,002; +0,051] | `exp054_pseudo_sam/eval5_ev10` |
| Dosis 1/8 de las cajas (`octavo` − `ev4`), 4 semillas | CBIS cascada | -0,001 [-0,004; +0,001] | [-0,007; +0,005] | `exp054_pseudo_sam/eval5_ev10` |
| Dosis 1/4 (`cuarto` − `ev4`), 4 semillas | TOMPEI cascada | +0,008 [+0,003; +0,014] | [-0,005; +0,021] | `exp054_pseudo_sam/eval5_ev10` |
| Dosis 1/4 (`cuarto` − `ev4`), 4 semillas | TOMPEI caja anotada | +0,027 [+0,020; +0,034] | [+0,001; +0,053] | `exp054_pseudo_sam/eval5_ev10` |
| Dosis 1/4 (`cuarto` − `ev4`), 4 semillas | CBIS cascada | -0,003 [-0,006; +0,001] | [-0,009; +0,003] | `exp054_pseudo_sam/eval5_ev10` |
| Dosis 1/2 (`mitad` − `ev4`), 4 semillas | TOMPEI cascada | +0,016 [+0,011; +0,021] | [+0,005; +0,027] | `exp054_pseudo_sam/eval5_ev10` |
| Dosis 1/2 (`mitad` − `ev4`), 4 semillas | TOMPEI caja anotada | +0,029 [+0,023; +0,037] | [+0,003; +0,056] | `exp054_pseudo_sam/eval5_ev10` |
| Dosis 1/2 (`mitad` − `ev4`), 4 semillas | CBIS cascada | -0,003 [-0,006; +0,001] | [-0,009; +0,004] | `exp054_pseudo_sam/eval5_ev10` |
| Dosis 1/2, otra mitad (`mitadB` − `ev4`), 4 semillas | TOMPEI cascada | +0,006 [+0,001; +0,012] | [-0,006; +0,018] | `exp054_pseudo_sam/eval5_ev10` |
| Dosis 1/2, otra mitad (`mitadB` − `ev4`), 4 semillas | TOMPEI caja anotada | +0,014 [+0,007; +0,022] | [-0,012; +0,041] | `exp054_pseudo_sam/eval5_ev10` |
| Dosis 1/2, otra mitad (`mitadB` − `ev4`), 4 semillas | CBIS cascada | -0,006 [-0,010; -0,001] | [-0,013; +0,001] | `exp054_pseudo_sam/eval5_ev10` |
| A13: codificador del detector, 4 capas congeladas (`ev4` − `in`), 4 semillas | TOMPEI cascada | +0,013 [+0,008; +0,019] | [+0,000; +0,027] | `exp050_codificador/eval4_ev10` |
| A13: codificador del detector, 4 capas congeladas (`ev4` − `in`), 4 semillas | TOMPEI caja anotada | +0,008 [+0,001; +0,014] | [-0,018; +0,033] | `exp050_codificador/eval4_ev10` |
| A13: codificador del detector, 4 capas congeladas (`ev4` − `in`), 4 semillas | CBIS cascada | +0,007 [+0,000; +0,012] | [-0,003; +0,017] | `exp050_codificador/eval4_ev10` |
| A13 + A16 (`sam` − `in`), 6 y 2 semillas | TOMPEI cascada | +0,022 [+0,015; +0,029] | [+0,013; +0,031] | `exp054_pseudo_sam/eval2_ev10` |
| A13 + A16 (`sam` − `in`), 6 y 2 semillas | TOMPEI caja anotada | +0,026 [+0,018; +0,035] | [+0,014; +0,038] | `exp054_pseudo_sam/eval2_ev10` |
| A13 + A16 (`sam` − `in`), 6 y 2 semillas | CBIS cascada | +0,001 [-0,006; +0,007] | [-0,012; +0,013] | `exp054_pseudo_sam/eval2_ev10` |

## 5. Lo que se probó y no funcionó

21 filas, una por experimento. Todo en validación; el IC es por paciente salvo que se indique. La columna "releído" dice si la cifra se comprobó contra el archivo al escribir este guion (las demás se copian del documento citado; si el archivo existe, verificarlas es una línea de código). "Mecanismo" es lectura, no prueba, salvo donde cita una cifra.

| ID | Idea | Resultado | Origen | ¿Releído? | Mecanismo / lectura |
|---|---|---|---|---|---|
| T1 | Motor evolutivo de la cascada, sin entrenar | Dice de cascada, CBIS val (202 masas): `motor_exp026` − campeón −0,006 [−0,021; +0,009]; `motor_exp025` −0,011 [−0,036; +0,013]. El +0,003 [−0,001; +0,007] que el mapa (§3) atribuía a exp025-027 no es del motor: es el barrido de segmentación de exp027 (800 configuraciones, CV anidada, Dice de cascada de la configuración elegida − la por defecto): +0,0028 [−0,0014; +0,0070] | `exp026_motorA2/dice_reservado.log`; `exp027_seg_barrido/resumen.json` (`diferencia_procedimiento_menos_defecto`, `ic95_diferencia_bootstrap_paciente`) | sí (las tres cifras; exp025 solo vía `dice_reservado.log`) | La cascada ya estaba cerca de su techo con los mismos datos: la reserva está en las masas no halladas (`mapa_tesis.md` §4), no en reajustar parámetros. |
| H1 | Fluctuación de escala al entrenar el segmentador (2 semillas) | Frente al control, mayor puntuación: CBIS +0,003 [−0,002; +0,007]; TOMPEI +0,007 [+0,002; +0,012]. Con la métrica "mejor detección": CBIS −0,001 [−0,007; +0,004]; TOMPEI +0,001 [−0,004; +0,006] | `exp034_seg_escala_hd/eval_2semillas.log` | sí | Mejora la robustez a la ventana (caja anotada con 3,6×: +0,057 [+0,049; +0,066] en TOMPEI, mismo log) pero no el Dice a la ventana operativa. Con la métrica de mayor puntuación el efecto en TOMPEI es pequeño y no se replicó con más semillas. |
| H2 | Cajas de VinDr como supervisión de proyección (PS) y como máscara (S) en el segmentador | TOMPEI, mayor puntuación: PS − control −0,009 [−0,014; −0,003]; PS − campeón −0,004 [−0,011; +0,004]; S − campeón −0,011 [−0,019; −0,003]. CBIS: PS − campeón +0,001 [−0,005; +0,007] | `exp036_caja_digital/eval.log` | sí | Lectura: una caja no enseña el contorno de la masa (el segmentador aprende el rectángulo). Cuando el contorno lo dibuja un maestro (SAM, A16) sí hay efecto, y la elipse inscrita como máscara empeora (sección 4). |
| H3 | Atenuación del contraste de la masa en el entrenamiento (4 semillas) | TOMPEI, mayor puntuación: `con` − campeón −0,002 [−0,006; +0,002]; `con` − control +0,005 [+0,001; +0,008]; CBIS `con` − control −0,005 [−0,008; −0,003] | `exp038_contraste/eval_4semillas.log` | sí | Con 2 semillas parecía +0,009 frente al control; con 4 desaparece frente al campeón y cuesta en película. |
| A1 | Estilo de anotación: dilatar o erosionar la máscara (radio fijo elegido por validación cruzada) | TOMPEI, caja anotada: 0,780 → 0,783, +0,003 [+0,001; +0,005]; con el radio ideal por masa (oráculo) solo 0,807 | `exp035_estilo_anotacion/estilo_anotacion.json` (`tompei_val_ext`: `dice_base` 0,7802, `dice_cv` 0,7834, `dif_cv` +0,0032, `ic95_dif_cv` [+0,0011; +0,0054], `dice_oraculo_por_masa_ideal` 0,8065); cuartiles de contraste de `exp031_diagnostico_digital/masas_oraculo.csv` (TOMPEI 0,715 → 0,830) | sí | La brecha película → digital no es una convención uniforme de contorno: está en masas de bajo contraste (Dice por cuartil de contraste 0,715 → 0,830). |
| A5 | AdaBN: re-estimar las estadísticas de BatchNorm en digital, sin entrenar | Sens. a 1 FP/img, TOMPEI: detectores de solo película +0,088 [+0,049; +0,130]; detectores con VinDr (E_V) +0,006 [−0,024; +0,029] | `exp043_apuestas_dominio/tabla.log` | sí | No es un negativo para el diagnóstico: parte de la brecha del detector de película son estadísticas de activación, y las cajas digitales ya la absorben (no mejora a E_V). |
| A6 | Curva tonal en S (película) o gamma aplicada a la imagen digital, sin entrenar | Sens. a 1 FP/img, TOMPEI, curva (1,6; 0,35): solo película +0,053 [+0,015; +0,093]; con VinDr (E_V) −0,025 [−0,048; +0,006]; igualar histograma: E_V −0,056 [−0,096; −0,022] | `exp043_apuestas_dominio/tabla.log` | sí | La curva tonal explica otra parte de la brecha del detector de solo película y no añade a uno entrenado con cajas digitales. |
| A7 | FDA: intercambio de amplitud de baja frecuencia | Sens. a 1 FP/img, TOMPEI, E_V: β = 0,005 −0,103 [−0,148; −0,064]; β = 0,02 −0,259 [−0,311; −0,208]; solo película β = 0,005 −0,025 [−0,075; +0,023] | `exp043_apuestas_dominio/tabla.log` | sí | Lectura: cambia la anatomía visible además del estilo; solo empeora. No se midió un mecanismo. |
| A8 | Umbral por imagen (regla relativa a la puntuación máxima), sin entrenar | Regla `rel_0.25`, mayor puntuación, a 1 FP/img propio: TOMPEI +0,007 [−0,002; +0,016]; CBIS val +0,012 [−0,003; +0,030]. Con el umbral trasladado de CBIS sube los FP de TOMPEI a 2,46/img | `exp044_umbral_imagen/dice.log` | sí | Dice de cascada ≈ sensibilidad × Dice de halladas: aceptar más o menos candidatos por imagen no recupera las masas no halladas. |
| A9 | Segmentador como detector de las masas no halladas (ventanas deslizantes) | Sens. a 1 FP/img del segmentador solo: CBIS 0,104; TOMPEI 0,156. Re-puntuar con logit(p) + 0,25·logit(seg): TOMPEI −0,031 [−0,053; −0,003] (campeón), −0,019 [−0,041; 0,000] (E_V) | `exp045_seg_detector/analizar.log` | sí | El segmentador responde (> 0,5) en 55 de las 57 masas que el campeón pierde en TOMPEI, pero también en casi cualquier tejido denso centrado: no discrimina. |
| A10a | Trasplante de masas de película a tejido digital (4 semillas) | TOMPEI, cascada (mayor puntuación): aditivo (`traa`) − base +0,002 [−0,004; +0,007]; pegado ingenuo (`trai`) − base −0,026 [−0,031; −0,021]. Caja anotada 3×, aditivo −0,004 [−0,014; +0,005] y CDD-CESM cascada +0,011 [+0,003; +0,019] (mapa §3) | `exp046_trasplante/eval_4semillas.log`; `mapa_tesis.md` §3 | sí (cascada) | El pegado ingenuo deja una costura que el segmentador aprende; el armonizado no aporta frente a la base. |
| A10b | Negativos digitales de VinDr con objetivo vacío (A10 parte 2) | TOMPEI, cascada (mayor puntuación): −0,500 [−0,531; −0,469] (sin trasplante); con trasplante −0,017 [−0,031; −0,004]; caja anotada 3× con trasplante −0,086 [−0,110; −0,062] | `exp046_trasplante/eval_negativos.log` | sí | Atajo de dominio: "digital = sin masa" (el segmentador separa los dominios sin esfuerzo y cualquier señal ligada al dominio se vuelve atajo; `mapa_tesis.md` §6). |
| A11 | Recortar la máscara a la caja detectada (margen 0,3 elegido en CBIS val) | Mayor puntuación, frente al flujo actual: CBIS +0,002 [0,000; +0,003]; TOMPEI −0,000 [−0,007; +0,006]; CDD-CESM +0,004 [+0,000; +0,008]. Con la caja **anotada** (cota superior) +0,026 / +0,031 / +0,029 (mapa §3) | `exp049_recorte_caja/cascada.log`; `mapa_tesis.md` §3 | sí (cascada) | La extensión exacta de la masa vale ~0,03 de Dice, pero solo con la caja exacta; la caja del detector no lo es. |
| H-3 | Ventana de segmentación (2,2-3,3× la caja detectada), sin entrenar | Recalculado de las series por masa (`cascada_top_<ventana>x__c_sam` − `cascada_top__c_sam`, IC 95 % por paciente, 2.000 réplicas): TOMPEI, la mejor es 2,75× con +0,002 [−0,001; +0,005] (3,3× −0,003 [−0,006; +0,001]; 2,5× −0,001 [−0,007; +0,005]); CBIS: 2,75× −0,002 [−0,005; 0,000] y 3,3× −0,001 [−0,005; +0,003], gana 3× (la actual). El diario del 14/11 daba el extremo superior de TOMPEI como +0,006 (misma media) | `exp054_pseudo_sam/eval4_ev10/dice_por_masa_{tompei_val_ext,cbis_val}.npz`; `diario/2026-11-14.md` línea 282 | sí (recalculado; diferencia de +0,001 en un extremo) | El segmentador nuevo es más robusto a la ventana que el del campeón (−0,009 frente a −0,042 en CBIS a 2,5×; mapa §9): no hay ventana mejor que explotar. |
| H-8 | Reordenar candidatos por tamaño de caja, sobre E_V10 | Sens. a 1 FP/img (reordenado − sin reordenar): CBIS 0,000 [−0,010; +0,015]; TOMPEI −0,006 [−0,020; +0,009]; CDD-CESM 0,000 [0,000; 0,000] | `exp053_tamano_ev10/tamano_conjunto.json` | sí | El +0,032 que daba al campeón era un síntoma de la calibración en digital del detector de solo película; E_V10 ya no lo tiene. |
| H14 | Conjunto heterogéneo E_V10 + 4 Ultralytics con VinDr | CBIS val, mayor puntuación, frente al campeón: −0,009 [−0,021; −0,000]; TOMPEI (regla b) +0,088 [+0,063; +0,116], no supera a E_V10 (+0,091) | `exp048_ultra_digital/conjuntos.json` | sí | Los miembros Ultralytics tienen peor sensibilidad en CBIS (0,71-0,80 a 1 FP/img, `tabla_ultra.json`) y no suman a diez Faster R-CNN. |
| A16-M | MedSAM como maestro de las pseudo-máscaras (en lugar de SAM 2.1 o SAM ViT-L) | TOMPEI, cascada (mayor puntuación), `medsam` − `ev4` (4 semillas): -0,012 [-0,021; -0,004] con solo pacientes; [-0,037; +0,013] incluyendo semillas | `exp054_pseudo_sam/eval6b_ev10/`; sección 4 de este documento | sí (en vivo) | Con MedSAM no se observa ganancia; SAM ViT-L (+0,009, 6 semillas) y SAM 2.1 (+0,013, 6 semillas) dan una ganancia pequeña. No se afirma una relación suave entre calidad del maestro y del alumno (cuatro puntos). |
| X1 | Normalizar la intensidad en inferencia (gamma, igualar histograma, desenfoque) | Es caja anotada (diagnóstico del segmentador, 3×), no cascada, y no es siempre ≤ 0. Diferencia con la base, CBIS / TOMPEI: gamma 1,5 −0,001 [−0,004; +0,002] / +0,001 [−0,001; +0,003]; gamma 0,5 −0,005 [−0,009; −0,001] / −0,004 [−0,007; −0,001]; igualar histograma a CBIS −0,015 [−0,026; −0,006] / −0,023 [−0,029; −0,016]; desenfoque σ = 2 +0,000 [−0,001; +0,001] / −0,013 [−0,016; −0,010]. Ninguna normalización tiene el IC por encima de 0 | `exp031_diagnostico_digital/diagnostico.json` (`variantes`) | sí (el mapa decía "≤ 0 de Dice de cascada": corregido) | La brecha no es de intensidad global sino de masas de bajo contraste. |
| X2 | Re-ventaneo con la máscara (campeón y modelo robusto) | Dice de cascada (mejor detección), una iteración con α = 1: campeón CBIS −0,006 [−0,009; −0,004], TOMPEI −0,005 [−0,007; −0,003]; modelo robusto (exp037) CBIS −0,006 [−0,009; −0,003], TOMPEI −0,007 [−0,011; −0,004]. Con α = 0,5 la mitad (−0,003); más iteraciones empeoran (4 iteraciones del campeón: −0,023 CBIS, −0,020 TOMPEI) | `exp032_reventana/reventana.json` y `exp037_reventana_esc/reventana.json` | sí | Cambiar la ventana de entrada tras una primera máscara no mejora al segmentador. |
| X3 | Promedio de 5 segmentadores | Cascada (mejor detección), 5 segmentadores (campeón + 2 `basehd` + 2 `eschd`, según las filas del log) − campeón: CBIS +0,003 [+0,000; +0,006]; TOMPEI +0,002 [−0,001; +0,005]. Con la detección de mayor puntuación sube a CBIS +0,004 [+0,001; +0,006] y TOMPEI +0,004 [+0,002; +0,007] | `exp034_seg_escala_hd/eval_conjuntos.log` (`todos_menos_campeon`) | sí | El error no es de varianza entre modelos: el segmentador está cerca de su techo con estos datos. |
| X4 | Fusión de máscaras duplicadas | Fusión de duplicados − mayor puntuación (Dice de cascada, IoU de agrupación 0,3): CBIS +0,000 [−0,002; +0,003]; TOMPEI +0,002 [−0,004; +0,008] (con 0,1 y 0,5: +0,000 a +0,001). Mejor detección − fusión en TOMPEI: 0,044 | `exp039_fusion_mascaras/log.txt` | sí | Los duplicados cuestan 0,046 entre "mejor detección" y "mayor puntuación" en TOMPEI, pero fusionarlos no lo recupera. |

## 6. Dice por tamaño de masa (terciles del lado de la caja anotada)

Dice de cascada con la detección de mayor puntuación (masa no hallada = 0), regla (b): 1 FP/img en la validación de cada base. Lado = raíz del área de la caja anotada dividida por la escala de la imagen (píxeles originales); los terciles se calculan en cada base. Campeón = `campeon_propio`; candidato `c_sam` y `c_saml` = `ev10_propio` (E_V10 + segmentador de 4 semillas con maestro SAM 2.1-L o SAM ViT-L). IC 95 % remuestreando pacientes (5.000 réplicas, las mismas para las tres series: las diferencias son pareadas). "Sens." = fracción de masas con una detección al umbral de la regla.

Origen: `exp057_prueba_unica_sam/val/{campeon,ev10}_propio/dice_por_masa_<base>.npz` y `exp057_prueba_unica_saml/val/ev10_propio/...` (series por masa; idénticas columna a columna a las de `exp055_*`, que se usaron hasta el 15/11), cajas de `auditoria.cargar_cbis` y `cargar_tompei`. Alineamiento: el nº de masas de las cajas anotadas coincide con el de los `.npz` y el paciente de cada masa (`grupos_cascada`) coincide posición por posición en las tres corridas; el campeón de las dos carpetas es idéntico (`hallada`). Todo se comprueba en cada ejecución (si falla, el guion se detiene). Densidad mamaria: no analizada en esta versión.

**CBIS val** (202 masas, 104 pacientes; cortes del lado: 248 y 342 px)

| Tercil (lado, px) | Masas / pacientes | Campeón | `c_sam` | `c_saml` | `c_sam` − campeón | `c_saml` − campeón | Sens. campeón / `c_sam` / `c_saml` |
|---|---|---|---|---|---|---|---|
| pequeñas (81-247) | 67 / 43 | 0,717 [0,658; 0,769] | 0,709 [0,640; 0,768] | 0,712 [0,642; 0,770] | -0,007 [-0,047; +0,030] | -0,005 [-0,044; +0,031] | 0,896 / 0,881 / 0,881 |
| medianas (248-341) | 67 / 44 | 0,693 [0,618; 0,765] | 0,693 [0,618; 0,762] | 0,698 [0,623; 0,767] | -0,000 [-0,041; +0,037] | +0,005 [-0,036; +0,043] | 0,851 / 0,851 / 0,851 |
| grandes (342-1044) | 68 / 41 | 0,662 [0,570; 0,742] | 0,655 [0,564; 0,733] | 0,656 [0,565; 0,735] | -0,007 [-0,021; +0,006] | -0,006 [-0,020; +0,008] | 0,868 / 0,882 / 0,882 |

**TOMPEI val_ext** (320 masas, 300 pacientes; cortes del lado: 219 y 321 px; correlación del lado con la raíz del área anotada del índice: 0,907, n = 320)

| Tercil (lado, px) | Masas / pacientes | Campeón | `c_sam` | `c_saml` | `c_sam` − campeón | `c_saml` − campeón | Sens. campeón / `c_sam` / `c_saml` |
|---|---|---|---|---|---|---|---|
| pequeñas (35-218) | 107 / 96 | 0,628 [0,559; 0,698] | 0,707 [0,638; 0,776] | 0,708 [0,641; 0,777] | +0,079 [+0,045; +0,120] | +0,080 [+0,045; +0,121] | 0,794 / 0,841 / 0,841 |
| medianas (219-321) | 106 / 106 | 0,631 [0,576; 0,684] | 0,748 [0,706; 0,788] | 0,740 [0,697; 0,781] | +0,117 [+0,071; +0,165] | +0,109 [+0,062; +0,157] | 0,858 / 0,953 / 0,953 |
| grandes (321-1118) | 107 / 107 | 0,519 [0,461; 0,576] | 0,692 [0,641; 0,741] | 0,690 [0,639; 0,739] | +0,173 [+0,127; +0,223] | +0,170 [+0,125; +0,220] | 0,813 / 0,925 / 0,925 |

### 6b. Descomposición por tercil: detector frente a segmentador

La misma descomposición que `prueba_unica` hace a nivel global, por tercil de tamaño, con la regla (b) y el candidato oficial `c_saml`: (i) detector = (E_V10 + segmentador del campeón) − campeón; (ii) segmentador = `c_saml` − (E_V10 + segmentador del campeón); (i) + (ii) = `c_saml` − campeón. "E_V10 + seg. campeón" sale de la columna `cascada_top__campeon` de `exp057_prueba_unica_sam/val/ev10_propio/dice_por_masa_<base>.npz` (serie por masa, mismas masas y mismos pacientes; igual en la carpeta `_saml`, se comprueba). IC 95 % por paciente con las mismas 5.000 réplicas.

**CBIS val**

| Tercil | Campeón | E_V10 + seg. campeón | `c_saml` | (i) detector | (ii) segmentador | total (i) + (ii) |
|---|---|---|---|---|---|---|
| pequeñas | 0,717 [0,658; 0,769] | 0,712 [0,644; 0,770] | 0,712 [0,642; 0,770] | -0,004 [-0,043; +0,034] | -0,001 [-0,012; +0,013] | -0,005 [-0,044; +0,031] |
| medianas | 0,693 [0,618; 0,765] | 0,687 [0,611; 0,756] | 0,698 [0,623; 0,767] | -0,006 [-0,045; +0,027] | +0,011 [+0,002; +0,021] | +0,005 [-0,036; +0,043] |
| grandes | 0,662 [0,570; 0,742] | 0,657 [0,567; 0,735] | 0,656 [0,565; 0,735] | -0,004 [-0,017; +0,009] | -0,001 [-0,012; +0,010] | -0,006 [-0,020; +0,008] |

Tasa de masa hallada (una detección por encima del umbral acierta la masa; la detección de mayor puntuación entre las que aciertan es la que se segmenta) y Dice solo de las halladas. E_V10 tiene las mismas halladas con cualquiera de los dos segmentadores. Dice de cascada = tasa × Dice de halladas.

| Tercil | Halladas campeón / E_V10 | Tasa campeón | Tasa E_V10 | E_V10 − campeón | Dice halladas campeón | Dice halladas E_V10 + seg. campeón | Dice halladas `c_saml` |
|---|---|---|---|---|---|---|---|
| pequeñas | 60 / 59 de 67 | 0,896 [0,821; 0,958] | 0,881 [0,797; 0,950] | -0,015 [-0,070; +0,033] | 0,800 [0,769; 0,828] | 0,809 [0,779; 0,836] | 0,808 [0,779; 0,835] |
| medianas | 57 / 57 de 67 | 0,851 [0,768; 0,925] | 0,851 [0,766; 0,927] | +0,000 [-0,045; +0,042] | 0,814 [0,786; 0,840] | 0,807 [0,779; 0,834] | 0,820 [0,796; 0,843] |
| grandes | 59 / 60 de 68 | 0,868 [0,754; 0,964] | 0,882 [0,779; 0,966] | +0,015 [+0,000; +0,048] | 0,763 [0,723; 0,798] | 0,745 [0,698; 0,788] | 0,743 [0,695; 0,787] |

**TOMPEI val_ext**

| Tercil | Campeón | E_V10 + seg. campeón | `c_saml` | (i) detector | (ii) segmentador | total (i) + (ii) |
|---|---|---|---|---|---|---|
| pequeñas | 0,628 [0,559; 0,698] | 0,671 [0,604; 0,740] | 0,708 [0,641; 0,777] | +0,043 [+0,012; +0,081] | +0,037 [+0,025; +0,051] | +0,080 [+0,045; +0,121] |
| medianas | 0,631 [0,576; 0,684] | 0,718 [0,678; 0,757] | 0,740 [0,697; 0,781] | +0,087 [+0,041; +0,135] | +0,022 [+0,008; +0,036] | +0,109 [+0,062; +0,157] |
| grandes | 0,519 [0,461; 0,576] | 0,661 [0,611; 0,708] | 0,690 [0,639; 0,739] | +0,142 [+0,098; +0,189] | +0,029 [+0,016; +0,043] | +0,170 [+0,125; +0,220] |

Tasa de masa hallada (una detección por encima del umbral acierta la masa; la detección de mayor puntuación entre las que aciertan es la que se segmenta) y Dice solo de las halladas. E_V10 tiene las mismas halladas con cualquiera de los dos segmentadores. Dice de cascada = tasa × Dice de halladas.

| Tercil | Halladas campeón / E_V10 | Tasa campeón | Tasa E_V10 | E_V10 − campeón | Dice halladas campeón | Dice halladas E_V10 + seg. campeón | Dice halladas `c_saml` |
|---|---|---|---|---|---|---|---|
| pequeñas | 85 / 90 de 107 | 0,794 [0,717; 0,870] | 0,841 [0,769; 0,913] | +0,047 [+0,000; +0,097] | 0,790 [0,762; 0,818] | 0,798 [0,771; 0,823] | 0,842 [0,818; 0,864] |
| medianas | 91 / 101 de 106 | 0,858 [0,790; 0,920] | 0,953 [0,908; 0,990] | +0,094 [+0,036; +0,157] | 0,735 [0,708; 0,762] | 0,754 [0,726; 0,780] | 0,777 [0,746; 0,805] |
| grandes | 87 / 99 de 107 | 0,813 [0,734; 0,885] | 0,925 [0,873; 0,971] | +0,112 [+0,056; +0,179] | 0,639 [0,600; 0,677] | 0,714 [0,676; 0,749] | 0,745 [0,707; 0,783] |


## 7. INbreast (validación externa) [INbreast: permiso en trámite]

Origen: `exp059_inbreast/val/tabla.json` y `tabla.md` (git eaa1ff57; en esas salidas la clave `cesm_val_ext` es INbreast `val_ext`). Solo `val_ext` (32 masas, 15 pacientes con masa; 122 imágenes); la parte `test_ext` sigue bloqueada. Sin datos de INbreast en el entrenamiento ni en la elección del candidato. Campeón = 12 detectores + U-Net ConvNeXt-T; candidato = E_V10 + `c_saml`. Regla (b): umbral de 1 FP/img de la validación de la base; IC 95 % por paciente (5.000 réplicas en Dice, 2.000 en FROC). Con 15 pacientes los IC son anchos. [INbreast: permiso en trámite]

**Segmentación en cascada (masa no hallada = 0).**

| Sistema | Dice, mayor puntuación (regla b) | Dice, mejor detección | Dice de halladas | Sens. al umbral | IoU de halladas [IC 95 %] | HD95 de halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|
| Campeón | 0,805 | 0,813 | 0,840 | 0,969 | 0,723 [0,660; 0,773] | 43,8 [34,3; 55,9] |
| Intermedio (E_V10 + segmentador del campeón) | 0,819 | 0,822 | 0,849 | 0,969 | 0,744 [0,674; 0,795] | 35,0 [29,1; 41,7] |
| Candidato `c_saml` | 0,840 | 0,848 | 0,876 | 0,969 | 0,775 [0,714; 0,822] | 31,9 [27,1; 37,1] |

| Contraste (Dice de mayor puntuación, regla b) | Diferencia [IC 95 % por paciente] |
|---|---|
| Candidato − campeón | +0,035 [+0,009; +0,070] |
| (i) detector: intermedio − campeón | +0,015 [-0,006; +0,038] |
| (ii) segmentador: candidato − intermedio | +0,021 [+0,001; +0,042] |

Semillas sueltas de `saml` (E_V10, regla b): media 0,837, de 0,831 a 0,844. Los IC de esta sección no incluyen la varianza entre semillas (solo la de pacientes). [INbreast: permiso en trámite]

**Detección (FROC).** Sensibilidad a 0,75 y 1 FP/img con acierto IoU de cajas ≥ 0,1 y AUC de la FROC en [0, 1] FP/img.

| Detector | TPR a 0,75 FP/img (IoU ≥ 0,1) | TPR a 1 FP/img (IoU ≥ 0,1) | AUC FROC [0, 1] (IoU ≥ 0,1) | TPR a 1 FP/img (IoU ≥ 0,5) | FP/img de la regla (a) |
|---|---|---|---|---|---|
| Campeón | 0,969 [0,895; 1,000] | 0,969 [0,909; 1,000] | 0,905 [0,819; 0,993] | 0,969 [0,909; 1,000] | 0,811 |
| Candidato | 0,969 [0,909; 1,000] | 0,969 [0,909; 1,000] | 0,957 [0,887; 1,000] | 0,906 [0,762; 1,000] | 0,844 |

Comparación con la literatura y qué es comparable: `docs/comparacion_literatura.md`. [INbreast: permiso en trámite]


## 8. Dice de cascada según el criterio de acierto (R2)

Origen: `exp063_r2_dice_iou/r2.json` y `tabla2.json` (`src/pseudomass/descartados/autonomo/r2_dice_iou.py`; los guiones `archivo/scripts/r2_dice_iou.sh` y `archivo/scripts/r2_tabla2.py`, en la etiqueta `v2.0-final`; análisis en `docs/historico/r2_dice_iou_tabla2.md`). Solo validación (CBIS `val`, `val_ext` de las externas); descriptivo, no elige nada. Se mantiene la detección de mayor puntuación entre las que aciertan por centro (la que se segmenta) y la masa cuenta 0 si su IoU de caja con la anotada es menor que t (0,1 o 0,5); la fila «Centro» es el criterio vigente y reproduce `exp057` con diferencia 0. Las falsas alarmas no se penalizan. IC 95 % por bootstrap de pacientes † (10.000 réplicas, semilla 0); la diferencia candidato − campeón es pareada por masa y por paciente (media de las medias por paciente). Campeón con su segmentador y candidato = E_V10 + `c_saml`. La última columna es la fracción de masas cuya detección de mayor puntuación de centro cumple el criterio. Las filas de INbreast llevan la marca [INbreast: permiso en trámite].

### 8.1 Regla (b) en ambos sistemas (umbral de 1 FP/img de la validación de cada base)

| Base | Criterio de acierto | Campeón [IC 95 %] | Candidato [IC 95 %] | Dif. por masa [IC 95 %] | Dif. por paciente [IC 95 %] | Masas con acierto, campeón / candidato |
|---|---|---|---|---|---|---|
| CBIS val | Centro (vigente) | 0,690 [0,646; 0,732] | 0,688 [0,645; 0,729] | -0,002 [-0,020; +0,016] | -0,008 [-0,031; +0,011] | 0,871 / 0,871 |
| CBIS val | IoU ≥ 0,1 (estricto) | 0,690 [0,646; 0,732] | 0,688 [0,645; 0,729] | -0,002 [-0,020; +0,016] | -0,008 [-0,031; +0,011] | 0,871 / 0,871 |
| CBIS val | IoU ≥ 0,5 (estricto) | 0,615 [0,556; 0,669] | 0,613 [0,556; 0,667] | -0,001 [-0,017; +0,014] | -0,006 [-0,026; +0,009] | 0,743 / 0,743 |
| TOMPEI val_ext | Centro (vigente) | 0,593 [0,557; 0,627] | 0,713 [0,680; 0,744] | +0,120 [+0,094; +0,147] | +0,123 [+0,097; +0,150] | 0,822 / 0,906 |
| TOMPEI val_ext | IoU ≥ 0,1 (estricto) | 0,579 [0,542; 0,616] | 0,704 [0,670; 0,737] | +0,125 [+0,098; +0,153] | +0,128 [+0,101; +0,157] | 0,787 / 0,887 |
| TOMPEI val_ext | IoU ≥ 0,5 (estricto) | 0,423 [0,377; 0,469] | 0,587 [0,541; 0,632] | +0,164 [+0,124; +0,204] | +0,169 [+0,129; +0,210] | 0,516 / 0,691 |
| CDD-CESM val_ext | Centro (vigente) | 0,556 [0,460; 0,655] | 0,615 [0,507; 0,729] | +0,059 [+0,029; +0,095] | +0,067 [+0,037; +0,102] | 0,881 / 0,881 |
| CDD-CESM val_ext | IoU ≥ 0,1 (estricto) | 0,460 [0,311; 0,618] | 0,531 [0,379; 0,690] | +0,071 [+0,030; +0,118] | +0,071 [+0,037; +0,109] | 0,667 / 0,714 |
| CDD-CESM val_ext | IoU ≥ 0,5 (estricto) | 0,342 [0,207; 0,489] | 0,405 [0,257; 0,569] | +0,063 [+0,017; +0,122] | +0,066 [+0,022; +0,119] | 0,452 / 0,500 |
| INbreast val_ext [INbreast: permiso en trámite] | Centro (vigente) | 0,805 [0,737; 0,866] | 0,840 [0,772; 0,898] | +0,035 [+0,009; +0,069] | +0,036 [+0,008; +0,072] | 0,969 / 0,969 |
| INbreast val_ext [INbreast: permiso en trámite] | IoU ≥ 0,1 (estricto) | 0,805 [0,737; 0,866] | 0,840 [0,772; 0,898] | +0,035 [+0,009; +0,069] | +0,036 [+0,008; +0,072] | 0,969 / 0,969 |
| INbreast val_ext [INbreast: permiso en trámite] | IoU ≥ 0,5 (estricto) | 0,789 [0,710; 0,863] | 0,803 [0,675; 0,898] | +0,013 [-0,090; +0,106] | +0,013 [-0,095; +0,112] | 0,938 / 0,906 |

### 8.2 Cota: elegir con la anotación entre las detecciones de IoU ≥ t (regla (b))

Solo cota superior del estricto: la detección se elige mirando la anotación, igual que el criterio de centro elige entre las que aciertan.

| Base | Criterio de acierto | Campeón [IC 95 %] | Candidato [IC 95 %] | Dif. por masa [IC 95 %] | Dif. por paciente [IC 95 %] | Masas con acierto, campeón / candidato |
|---|---|---|---|---|---|---|
| CBIS val | IoU ≥ 0,1 (cota: elige con la anotación) | 0,690 [0,646; 0,732] | 0,688 [0,645; 0,729] | -0,002 [-0,020; +0,016] | -0,008 [-0,031; +0,011] | — |
| CBIS val | IoU ≥ 0,5 (cota: elige con la anotación) | 0,651 [0,600; 0,700] | 0,665 [0,614; 0,714] | +0,014 [-0,012; +0,041] | +0,004 [-0,021; +0,028] | — |
| TOMPEI val_ext | IoU ≥ 0,1 (cota: elige con la anotación) | 0,589 [0,552; 0,624] | 0,710 [0,677; 0,742] | +0,121 [+0,096; +0,148] | +0,124 [+0,098; +0,152] | — |
| TOMPEI val_ext | IoU ≥ 0,5 (cota: elige con la anotación) | 0,491 [0,445; 0,536] | 0,661 [0,618; 0,702] | +0,170 [+0,137; +0,207] | +0,175 [+0,141; +0,211] | — |
| CDD-CESM val_ext | IoU ≥ 0,1 (cota: elige con la anotación) | 0,514 [0,382; 0,643] | 0,587 [0,441; 0,728] | +0,073 [+0,040; +0,114] | +0,079 [+0,045; +0,118] | — |
| CDD-CESM val_ext | IoU ≥ 0,5 (cota: elige con la anotación) | 0,410 [0,260; 0,570] | 0,516 [0,346; 0,697] | +0,106 [+0,047; +0,175] | +0,106 [+0,050; +0,169] | — |
| INbreast val_ext [INbreast: permiso en trámite] | IoU ≥ 0,1 (cota: elige con la anotación) | 0,805 [0,737; 0,866] | 0,840 [0,772; 0,898] | +0,035 [+0,009; +0,069] | +0,036 [+0,008; +0,072] | — |
| INbreast val_ext [INbreast: permiso en trámite] | IoU ≥ 0,5 (cota: elige con la anotación) | 0,813 [0,747; 0,871] | 0,803 [0,675; 0,898] | -0,011 [-0,097; +0,040] | -0,013 [-0,100; +0,041] | — |

### 8.3 TOMPEI `val_ext` con las otras combinaciones de regla

Registrada: campeón con la regla (a) (umbral de CBIS val trasladado; 1,38 FP/img) y candidato con la (b). Después, regla (a) en ambos.

| Combinación | Criterio de acierto | Campeón [IC 95 %] | Candidato [IC 95 %] | Dif. por masa [IC 95 %] | Dif. por paciente [IC 95 %] | Masas con acierto, campeón / candidato |
|---|---|---|---|---|---|---|
| Registrada (campeón (a), candidato (b)) | Centro (vigente) | 0,624 [0,591; 0,656] | 0,713 [0,680; 0,744] | +0,089 [+0,065; +0,113] | +0,090 [+0,065; +0,115] | 0,875 / 0,906 |
| Registrada (campeón (a), candidato (b)) | IoU ≥ 0,1 (estricto) | 0,608 [0,573; 0,643] | 0,704 [0,670; 0,737] | +0,097 [+0,072; +0,122] | +0,098 [+0,072; +0,124] | 0,834 / 0,887 |
| Registrada (campeón (a), candidato (b)) | IoU ≥ 0,5 (estricto) | 0,437 [0,391; 0,483] | 0,587 [0,541; 0,632] | +0,150 [+0,112; +0,189] | +0,154 [+0,115; +0,193] | 0,534 / 0,691 |
| Regla (a) en ambos | Centro (vigente) | 0,624 [0,591; 0,656] | 0,740 [0,712; 0,768] | +0,117 [+0,093; +0,141] | +0,117 [+0,093; +0,143] | 0,875 / 0,956 |
| Regla (a) en ambos | IoU ≥ 0,1 (estricto) | 0,608 [0,573; 0,643] | 0,732 [0,702; 0,761] | +0,124 [+0,099; +0,150] | +0,126 [+0,100; +0,152] | 0,834 / 0,938 |
| Regla (a) en ambos | IoU ≥ 0,5 (estricto) | 0,437 [0,391; 0,483] | 0,600 [0,555; 0,644] | +0,163 [+0,124; +0,203] | +0,167 [+0,127; +0,208] | 0,534 / 0,709 |

### 8.4 Tabla 2 con IC 95 % por paciente † en todas las celdas

Origen: `exp057_prueba_unica_saml/val/tabla.json`, `bases.<base>.detector.<sistema>.froc_ic` (2.000 réplicas); se comprobó que los valores puntuales de las 6 filas × 8 columnas coinciden con la Tabla 2 del capítulo (todas coinciden). Sensibilidad por criterio de centro a 0,25 / 1 / 4 FP/img; con IoU ≥ 0,5 a 1 / 4 FP/img; TPR a 0,75 FP/img con IoU ≥ 0,1 (convención de Garrucho) y AUC de la FROC en [0, 1] con IoU ≥ 0,1. El mAP50-95 es una media sobre umbrales de IoU y no tiene IC en `tabla.json`: va sin IC. **† IC 95 % por paciente** (bootstrap que remuestrea pacientes con todas sus imágenes y masas; no incluye la varianza entre entrenamientos).

| Base | Detector | Centro 0,25 FP/img † | Centro 1 FP/img † | Centro 4 FP/img † | IoU ≥ 0,5 a 1 FP/img † | IoU ≥ 0,5 a 4 FP/img † | TPR 0,75 FP/img (IoU ≥ 0,1) † | AUC FROC [0, 1] (IoU ≥ 0,1) † | mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|
| CBIS val | campeón | 0,743 [0,617; 0,825] | 0,871 [0,813; 0,913] | 0,936 [0,902; 0,968] | 0,757 [0,683; 0,827] | 0,896 [0,846; 0,934] | 0,851 [0,794; 0,900] | 0,763 [0,691; 0,828] | 0,265 |
| CBIS val | E_V10 | 0,748 [0,633; 0,820] | 0,871 [0,813; 0,915] | 0,936 [0,897; 0,967] | 0,757 [0,683; 0,835] | 0,876 [0,831; 0,920] | 0,847 [0,784; 0,899] | 0,763 [0,694; 0,826] | 0,257 |
| TOMPEI val_ext | campeón | 0,553 [0,485; 0,614] | 0,822 [0,769; 0,866] | 0,966 [0,939; 0,987] | 0,547 [0,483; 0,607] | 0,797 [0,749; 0,846] | 0,741 [0,675; 0,790] | 0,610 [0,559; 0,659] | 0,143 |
| TOMPEI val_ext | E_V10 | 0,762 [0,701; 0,815] | 0,906 [0,864; 0,940] | 0,969 [0,943; 0,990] | 0,756 [0,698; 0,810] | 0,878 [0,834; 0,918] | 0,859 [0,810; 0,903] | 0,772 [0,727; 0,813] | 0,243 |
| CDD-CESM val_ext | campeón | 0,905 [0,786; 0,976] | 0,929 [0,861; 1,000] | 0,976 [0,914; 1,000] | 0,524 [0,340; 0,698] | 0,690 [0,538; 0,846] | 0,810 [0,681; 0,939] | 0,680 [0,521; 0,844] | 0,125 |
| CDD-CESM val_ext | E_V10 | 0,905 [0,800; 0,978] | 0,952 [0,872; 1,000] | 0,976 [0,914; 1,000] | 0,690 [0,500; 0,865] | 0,714 [0,556; 0,884] | 0,857 [0,690; 0,974] | 0,751 [0,600; 0,897] | 0,180 |

