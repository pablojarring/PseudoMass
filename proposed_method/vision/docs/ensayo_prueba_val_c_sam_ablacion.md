# Prueba unica: tabla (val)

Fecha 2026-11-16T08:59:42 · git 2d94976165e162c7f47fba7245659b2b7cf698c9 · 5000 replicas por paciente.
Dice de cascada con la deteccion de mayor puntuacion (masa no hallada = 0). IoU (de mascaras) y HD95 (distancia de Hausdorff al 95 %, en **pixeles de la ventana de evaluacion**: 512 x 512 px = 3 veces el lado de la caja detectada; prediccion vacia = diagonal, 724 px) son medias sobre las masas halladas con la deteccion de mayor puntuacion que acierta. Regla `cbis`: umbral de 1 FP/img de CBIS val trasladado; `propio`: el de la validacion de cada base.

## cbis_val (202 masas, 104 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,690 | 0,703 | 0,807 | 0,871 | 0,193 | 0,671 [0,645; 0,697] | 55,5 [47,9; 64,8] |
| campeon | propio | 0,690 | 0,703 | 0,807 | 0,871 | 0,193 | 0,671 [0,645; 0,697] | 55,5 [47,9; 64,8] |
| intermedio | cbis | 0,685 | 0,705 | 0,809 | 0,871 | 0,190 | 0,665 [0,638; 0,692] | 56,4 [48,7; 65,6] |
| intermedio | propio | 0,685 | 0,705 | 0,809 | 0,871 | 0,190 | 0,665 [0,638; 0,692] | 56,4 [48,7; 65,6] |
| candidato | cbis | 0,685 | 0,699 | 0,803 | 0,871 | 0,158 | 0,665 [0,639; 0,691] | 57,0 [49,0; 66,1] |
| candidato | propio | 0,685 | 0,699 | 0,803 | 0,871 | 0,158 | 0,665 [0,639; 0,691] | 57,0 [49,0; 66,1] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | -0,005 [-0,023; +0,013] |
| igual regla (cbis): candidato - campeon | -0,005 [-0,023; +0,013] |
| (i) detector (cbis): intermedio - campeon | -0,005 [-0,023; +0,012] |
| (ii) segmentador (cbis): candidato - intermedio | +0,000 [-0,006; +0,006] |
| igual regla (propio): candidato - campeon | -0,005 [-0,023; +0,013] |
| (i) detector (propio): intermedio - campeon | -0,005 [-0,023; +0,012] |
| (ii) segmentador (propio): candidato - intermedio | +0,000 [-0,006; +0,006] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | -0,005 [-0,023; +0,012] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,743 | 0,817 | 0,851 | 0,871 | 0,916 | 0,936 | 0,743 | 0,817 | 0,851 | 0,871 | 0,926 | 0,946 | 0,550 | 0,688 | 0,738 | 0,757 | 0,817 | 0,896 | 0,763 | 0,763 | 0,621 | 0,651 | 0,265 | 1,01 |
| ev10 | 0,748 | 0,812 | 0,837 | 0,871 | 0,921 | 0,936 | 0,748 | 0,812 | 0,847 | 0,871 | 0,926 | 0,941 | 0,540 | 0,683 | 0,728 | 0,757 | 0,856 | 0,876 | 0,762 | 0,763 | 0,617 | 0,651 | 0,257 | 1,01 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,851 [0,794; 0,900] | 0,871 [0,813; 0,913] | 0,763 [0,691; 0,828] |
| campeon | IoU >= 0,1 | 0,851 [0,794; 0,900] | 0,871 [0,812; 0,913] | 0,763 [0,691; 0,828] |
| campeon | IoU >= 0,5 | 0,738 [0,648; 0,804] | 0,757 [0,683; 0,827] | 0,621 [0,533; 0,704] |
| ev10 | centro | 0,837 [0,783; 0,895] | 0,871 [0,813; 0,915] | 0,762 [0,693; 0,825] |
| ev10 | IoU >= 0,1 | 0,847 [0,784; 0,899] | 0,871 [0,817; 0,917] | 0,763 [0,694; 0,826] |
| ev10 | IoU >= 0,5 | 0,728 [0,648; 0,793] | 0,757 [0,683; 0,835] | 0,617 [0,531; 0,700] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `sam` (E_V10, regla propio): media 0,683, de 0,681 a 0,686.

## tompei_val_ext (320 masas, 300 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,624 | 0,670 | 0,766 | 0,875 | 0,138 | 0,579 [0,557; 0,602] | 96,4 [88,4; 104,1] |
| campeon | propio | 0,593 | 0,623 | 0,758 | 0,822 | 0,131 | 0,587 [0,565; 0,611] | 95,5 [87,3; 103,6] |
| intermedio | cbis | 0,709 | 0,743 | 0,777 | 0,956 | 0,170 | 0,614 [0,592; 0,636] | 76,2 [69,2; 83,6] |
| intermedio | propio | 0,683 | 0,709 | 0,783 | 0,906 | 0,165 | 0,627 [0,606; 0,648] | 73,0 [66,3; 79,9] |
| candidato | cbis | 0,744 | 0,776 | 0,812 | 0,956 | 0,224 | 0,665 [0,642; 0,689] | 72,5 [65,0; 80,4] |
| candidato | propio | 0,716 | 0,740 | 0,816 | 0,906 | 0,219 | 0,678 [0,656; 0,700] | 69,2 [62,2; 76,6] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,092 [+0,068; +0,116] |
| igual regla (cbis): candidato - campeon | +0,120 [+0,096; +0,144] |
| (i) detector (cbis): intermedio - campeon | +0,085 [+0,063; +0,108] |
| (ii) segmentador (cbis): candidato - intermedio | +0,034 [+0,027; +0,042] |
| igual regla (propio): candidato - campeon | +0,123 [+0,097; +0,149] |
| (i) detector (propio): intermedio - campeon | +0,091 [+0,066; +0,116] |
| (ii) segmentador (propio): candidato - intermedio | +0,033 [+0,025; +0,040] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,059 [+0,036; +0,082] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,553 | 0,697 | 0,759 | 0,822 | 0,916 | 0,966 | 0,525 | 0,662 | 0,741 | 0,794 | 0,891 | 0,950 | 0,338 | 0,434 | 0,497 | 0,547 | 0,694 | 0,797 | 0,631 | 0,610 | 0,413 | 0,358 | 0,143 | 1,38 |
| ev10 | 0,762 | 0,838 | 0,875 | 0,906 | 0,956 | 0,969 | 0,756 | 0,828 | 0,859 | 0,903 | 0,959 | 0,975 | 0,572 | 0,681 | 0,719 | 0,756 | 0,822 | 0,878 | 0,780 | 0,772 | 0,626 | 0,541 | 0,243 | 1,85 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,759 [0,701; 0,810] | 0,822 [0,769; 0,866] | 0,631 [0,579; 0,679] |
| campeon | IoU >= 0,1 | 0,741 [0,675; 0,790] | 0,794 [0,740; 0,847] | 0,610 [0,559; 0,659] |
| campeon | IoU >= 0,5 | 0,497 [0,436; 0,558] | 0,547 [0,483; 0,607] | 0,413 [0,362; 0,467] |
| ev10 | centro | 0,875 [0,826; 0,912] | 0,906 [0,864; 0,940] | 0,780 [0,736; 0,820] |
| ev10 | IoU >= 0,1 | 0,859 [0,810; 0,903] | 0,903 [0,858; 0,939] | 0,772 [0,727; 0,813] |
| ev10 | IoU >= 0,5 | 0,719 [0,665; 0,776] | 0,756 [0,698; 0,810] | 0,626 [0,572; 0,679] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `sam` (E_V10, regla propio): media 0,710, de 0,703 a 0,717.

## cesm_val_ext (42 masas, 22 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,556 | 0,610 | 0,693 | 0,881 | 0,065 | 0,483 [0,421; 0,537] | 117,2 [91,0; 145,9] |
| campeon | propio | 0,556 | 0,623 | 0,707 | 0,881 | 0,065 | 0,483 [0,421; 0,537] | 117,2 [91,0; 145,9] |
| intermedio | cbis | 0,591 | 0,654 | 0,742 | 0,881 | 0,086 | 0,528 [0,468; 0,582] | 105,5 [80,2; 132,9] |
| intermedio | propio | 0,591 | 0,656 | 0,745 | 0,881 | 0,086 | 0,528 [0,468; 0,582] | 105,5 [80,2; 132,9] |
| candidato | cbis | 0,625 | 0,667 | 0,757 | 0,881 | 0,097 | 0,576 [0,501; 0,651] | 97,7 [68,2; 128,6] |
| candidato | propio | 0,625 | 0,668 | 0,759 | 0,881 | 0,097 | 0,576 [0,501; 0,651] | 97,7 [68,2; 128,6] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,069 [+0,038; +0,107] |
| igual regla (cbis): candidato - campeon | +0,069 [+0,038; +0,107] |
| (i) detector (cbis): intermedio - campeon | +0,035 [+0,018; +0,055] |
| (ii) segmentador (cbis): candidato - intermedio | +0,034 [+0,008; +0,067] |
| igual regla (propio): candidato - campeon | +0,069 [+0,038; +0,107] |
| (i) detector (propio): intermedio - campeon | +0,035 [+0,018; +0,055] |
| (ii) segmentador (propio): candidato - intermedio | +0,034 [+0,008; +0,067] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,035 [+0,018; +0,055] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,905 | 0,929 | 0,929 | 0,929 | 0,976 | 0,976 | 0,619 | 0,786 | 0,810 | 0,833 | 0,857 | 0,905 | 0,357 | 0,476 | 0,500 | 0,524 | 0,619 | 0,690 | 0,871 | 0,680 | 0,423 | 0,281 | 0,125 | 0,79 |
| ev10 | 0,905 | 0,929 | 0,929 | 0,952 | 0,976 | 0,976 | 0,762 | 0,786 | 0,857 | 0,881 | 0,905 | 0,929 | 0,476 | 0,619 | 0,643 | 0,690 | 0,714 | 0,714 | 0,901 | 0,751 | 0,547 | 0,375 | 0,180 | 0,93 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,929 [0,846; 1,000] | 0,929 [0,861; 1,000] | 0,871 [0,782; 0,946] |
| campeon | IoU >= 0,1 | 0,810 [0,681; 0,939] | 0,833 [0,700; 0,957] | 0,680 [0,521; 0,844] |
| campeon | IoU >= 0,5 | 0,500 [0,333; 0,682] | 0,524 [0,340; 0,698] | 0,423 [0,263; 0,595] |
| ev10 | centro | 0,929 [0,854; 1,000] | 0,952 [0,872; 1,000] | 0,901 [0,809; 0,969] |
| ev10 | IoU >= 0,1 | 0,857 [0,690; 0,974] | 0,881 [0,763; 1,000] | 0,751 [0,600; 0,897] |
| ev10 | IoU >= 0,5 | 0,643 [0,467; 0,861] | 0,690 [0,500; 0,865] | 0,547 [0,356; 0,737] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `sam` (E_V10, regla propio): media 0,624, de 0,609 a 0,630.
