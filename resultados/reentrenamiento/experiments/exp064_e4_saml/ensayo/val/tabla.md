# Prueba unica: tabla (val)

Fecha 2026-12-14T23:53:06 · git  · 5000 replicas por paciente.
Dice de cascada con la deteccion de mayor puntuacion (masa no hallada = 0). IoU (de mascaras) y HD95 (distancia de Hausdorff al 95 %, en **pixeles de la ventana de evaluacion**: 512 x 512 px = 3 veces el lado de la caja detectada; prediccion vacia = diagonal, 724 px) son medias sobre las masas halladas con la deteccion de mayor puntuacion que acierta. Regla `cbis`: umbral de 1 FP/img de CBIS val trasladado; `propio`: el de la validacion de cada base.

## cbis_val (202 masas, 104 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,690 | 0,703 | 0,807 | 0,871 | 0,193 | 0,671 [0,645; 0,697] | 55,5 [47,9; 64,8] |
| campeon | propio | 0,690 | 0,703 | 0,807 | 0,871 | 0,193 | 0,671 [0,645; 0,697] | 55,5 [47,9; 64,8] |
| intermedio | cbis | 0,687 | 0,704 | 0,809 | 0,871 | 0,191 | 0,668 [0,640; 0,695] | 56,4 [48,1; 66,1] |
| intermedio | propio | 0,687 | 0,704 | 0,809 | 0,871 | 0,191 | 0,668 [0,640; 0,695] | 56,4 [48,1; 66,1] |
| candidato | cbis | 0,689 | 0,700 | 0,803 | 0,871 | 0,169 | 0,670 [0,642; 0,695] | 56,3 [48,2; 66,0] |
| candidato | propio | 0,689 | 0,700 | 0,803 | 0,871 | 0,169 | 0,670 [0,642; 0,695] | 56,3 [48,2; 66,0] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | -0,002 [-0,021; +0,018] |
| igual regla (cbis): candidato - campeon | -0,002 [-0,021; +0,018] |
| (i) detector (cbis): intermedio - campeon | -0,003 [-0,023; +0,016] |
| (ii) segmentador (cbis): candidato - intermedio | +0,002 [-0,004; +0,009] |
| igual regla (propio): candidato - campeon | -0,002 [-0,021; +0,018] |
| (i) detector (propio): intermedio - campeon | -0,003 [-0,023; +0,016] |
| (ii) segmentador (propio): candidato - intermedio | +0,002 [-0,004; +0,009] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | -0,003 [-0,023; +0,016] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,743 | 0,817 | 0,851 | 0,871 | 0,916 | 0,936 | 0,743 | 0,817 | 0,851 | 0,871 | 0,926 | 0,946 | 0,550 | 0,688 | 0,738 | 0,757 | 0,817 | 0,896 | 0,763 | 0,763 | 0,621 | 0,651 | 0,265 | 1,01 |
| ev10 | 0,733 | 0,807 | 0,842 | 0,871 | 0,911 | 0,926 | 0,748 | 0,807 | 0,847 | 0,876 | 0,916 | 0,941 | 0,559 | 0,678 | 0,713 | 0,767 | 0,847 | 0,876 | 0,760 | 0,762 | 0,623 | 0,653 | 0,258 | 1,01 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,851 [0,794; 0,900] | 0,871 [0,813; 0,913] | 0,763 [0,691; 0,828] |
| campeon | IoU >= 0,1 | 0,851 [0,794; 0,900] | 0,871 [0,812; 0,913] | 0,763 [0,691; 0,828] |
| campeon | IoU >= 0,5 | 0,738 [0,648; 0,804] | 0,757 [0,683; 0,827] | 0,621 [0,533; 0,704] |
| ev10 | centro | 0,842 [0,782; 0,892] | 0,871 [0,818; 0,923] | 0,760 [0,690; 0,825] |
| ev10 | IoU >= 0,1 | 0,847 [0,784; 0,895] | 0,876 [0,817; 0,929] | 0,762 [0,692; 0,827] |
| ev10 | IoU >= 0,5 | 0,713 [0,635; 0,805] | 0,767 [0,692; 0,829] | 0,623 [0,533; 0,709] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,685, de 0,683 a 0,689.

## tompei_val_ext (320 masas, 300 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,624 | 0,670 | 0,766 | 0,875 | 0,138 | 0,579 [0,557; 0,602] | 96,4 [88,4; 104,1] |
| campeon | propio | 0,593 | 0,623 | 0,758 | 0,822 | 0,131 | 0,587 [0,565; 0,611] | 95,5 [87,3; 103,6] |
| intermedio | cbis | 0,715 | 0,750 | 0,784 | 0,956 | 0,173 | 0,622 [0,600; 0,644] | 78,1 [70,7; 85,8] |
| intermedio | propio | 0,683 | 0,705 | 0,784 | 0,900 | 0,166 | 0,634 [0,613; 0,655] | 74,8 [67,7; 82,1] |
| candidato | cbis | 0,747 | 0,778 | 0,814 | 0,956 | 0,222 | 0,668 [0,645; 0,691] | 75,5 [67,7; 83,5] |
| candidato | propio | 0,710 | 0,733 | 0,814 | 0,900 | 0,213 | 0,678 [0,656; 0,700] | 72,5 [65,0; 80,2] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,086 [+0,067; +0,107] |
| igual regla (cbis): candidato - campeon | +0,123 [+0,100; +0,147] |
| (i) detector (cbis): intermedio - campeon | +0,091 [+0,071; +0,114] |
| (ii) segmentador (cbis): candidato - intermedio | +0,031 [+0,024; +0,040] |
| igual regla (propio): candidato - campeon | +0,118 [+0,095; +0,142] |
| (i) detector (propio): intermedio - campeon | +0,090 [+0,068; +0,114] |
| (ii) segmentador (propio): candidato - intermedio | +0,028 [+0,020; +0,035] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,059 [+0,040; +0,078] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,553 | 0,697 | 0,759 | 0,822 | 0,916 | 0,966 | 0,525 | 0,662 | 0,741 | 0,794 | 0,891 | 0,950 | 0,338 | 0,434 | 0,497 | 0,547 | 0,694 | 0,797 | 0,631 | 0,610 | 0,413 | 0,358 | 0,143 | 1,38 |
| ev10 | 0,747 | 0,838 | 0,897 | 0,900 | 0,956 | 0,966 | 0,741 | 0,825 | 0,884 | 0,891 | 0,959 | 0,972 | 0,594 | 0,678 | 0,731 | 0,756 | 0,828 | 0,878 | 0,789 | 0,780 | 0,631 | 0,549 | 0,244 | 1,85 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,759 [0,701; 0,810] | 0,822 [0,769; 0,866] | 0,631 [0,579; 0,679] |
| campeon | IoU >= 0,1 | 0,741 [0,675; 0,790] | 0,794 [0,740; 0,847] | 0,610 [0,559; 0,659] |
| campeon | IoU >= 0,5 | 0,497 [0,436; 0,558] | 0,547 [0,483; 0,607] | 0,413 [0,362; 0,467] |
| ev10 | centro | 0,897 [0,855; 0,928] | 0,900 [0,867; 0,936] | 0,789 [0,747; 0,827] |
| ev10 | IoU >= 0,1 | 0,884 [0,841; 0,919] | 0,891 [0,854; 0,925] | 0,780 [0,736; 0,819] |
| ev10 | IoU >= 0,5 | 0,731 [0,675; 0,783] | 0,756 [0,706; 0,805] | 0,631 [0,580; 0,682] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,707, de 0,705 a 0,710.

## cesm_val_ext (42 masas, 22 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,556 | 0,610 | 0,693 | 0,881 | 0,065 | 0,483 [0,421; 0,537] | 117,2 [91,0; 145,9] |
| campeon | propio | 0,556 | 0,623 | 0,707 | 0,881 | 0,065 | 0,483 [0,421; 0,537] | 117,2 [91,0; 145,9] |
| intermedio | cbis | 0,593 | 0,645 | 0,733 | 0,881 | 0,088 | 0,532 [0,466; 0,593] | 111,1 [83,7; 140,0] |
| intermedio | propio | 0,601 | 0,665 | 0,735 | 0,905 | 0,088 | 0,524 [0,454; 0,590] | 113,8 [85,2; 143,2] |
| candidato | cbis | 0,619 | 0,661 | 0,750 | 0,881 | 0,112 | 0,570 [0,489; 0,652] | 104,3 [73,1; 137,2] |
| candidato | propio | 0,624 | 0,670 | 0,740 | 0,905 | 0,112 | 0,558 [0,473; 0,646] | 108,3 [75,1; 141,5] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,068 [+0,036; +0,110] |
| igual regla (cbis): candidato - campeon | +0,063 [+0,031; +0,105] |
| (i) detector (cbis): intermedio - campeon | +0,037 [+0,017; +0,062] |
| (ii) segmentador (cbis): candidato - intermedio | +0,026 [+0,003; +0,053] |
| igual regla (propio): candidato - campeon | +0,068 [+0,036; +0,110] |
| (i) detector (propio): intermedio - campeon | +0,045 [+0,023; +0,071] |
| (ii) segmentador (propio): candidato - intermedio | +0,023 [+0,000; +0,050] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,045 [+0,023; +0,071] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,905 | 0,929 | 0,929 | 0,929 | 0,976 | 0,976 | 0,619 | 0,786 | 0,810 | 0,833 | 0,857 | 0,905 | 0,357 | 0,476 | 0,500 | 0,524 | 0,619 | 0,690 | 0,871 | 0,680 | 0,423 | 0,281 | 0,125 | 0,79 |
| ev10 | 0,881 | 0,929 | 0,952 | 0,976 | 0,976 | 0,976 | 0,762 | 0,833 | 0,857 | 0,905 | 0,905 | 0,905 | 0,548 | 0,643 | 0,667 | 0,690 | 0,738 | 0,738 | 0,911 | 0,773 | 0,576 | 0,415 | 0,185 | 0,69 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,929 [0,846; 1,000] | 0,929 [0,861; 1,000] | 0,871 [0,782; 0,946] |
| campeon | IoU >= 0,1 | 0,810 [0,681; 0,939] | 0,833 [0,700; 0,957] | 0,680 [0,521; 0,844] |
| campeon | IoU >= 0,5 | 0,500 [0,333; 0,682] | 0,524 [0,340; 0,698] | 0,423 [0,263; 0,595] |
| ev10 | centro | 0,952 [0,867; 1,000] | 0,976 [0,902; 1,000] | 0,911 [0,826; 0,975] |
| ev10 | IoU >= 0,1 | 0,857 [0,735; 0,974] | 0,905 [0,771; 1,000] | 0,773 [0,633; 0,905] |
| ev10 | IoU >= 0,5 | 0,667 [0,474; 0,861] | 0,690 [0,500; 0,870] | 0,576 [0,380; 0,764] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,625, de 0,614 a 0,634.
