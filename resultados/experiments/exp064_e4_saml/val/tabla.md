# Prueba unica: tabla (val)

Fecha 2026-11-18T10:49:39 · git 044c345d8f13803758b9ab37c6e87fbd4fac4b37 · 5000 replicas por paciente.
Dice de cascada con la deteccion de mayor puntuacion (masa no hallada = 0). IoU (de mascaras) y HD95 (distancia de Hausdorff al 95 %, en **pixeles de la ventana de evaluacion**: 512 x 512 px = 3 veces el lado de la caja detectada; prediccion vacia = diagonal, 724 px) son medias sobre las masas halladas con la deteccion de mayor puntuacion que acierta. Regla `cbis`: umbral de 1 FP/img de CBIS val trasladado; `propio`: el de la validacion de cada base.

## cbis_val (202 masas, 104 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,690 | 0,703 | 0,807 | 0,871 | 0,193 | 0,671 [0,645; 0,697] | 55,5 [47,9; 64,8] |
| campeon | propio | 0,690 | 0,703 | 0,807 | 0,871 | 0,193 | 0,671 [0,645; 0,697] | 55,5 [47,9; 64,8] |
| intermedio | cbis | 0,695 | 0,710 | 0,811 | 0,876 | 0,195 | 0,672 [0,646; 0,698] | 54,7 [47,4; 63,5] |
| intermedio | propio | 0,695 | 0,710 | 0,811 | 0,876 | 0,195 | 0,672 [0,646; 0,698] | 54,7 [47,4; 63,5] |
| candidato | cbis | 0,696 | 0,706 | 0,806 | 0,876 | 0,173 | 0,673 [0,647; 0,698] | 54,7 [47,3; 63,9] |
| candidato | propio | 0,696 | 0,706 | 0,806 | 0,876 | 0,173 | 0,673 [0,647; 0,698] | 54,7 [47,3; 63,9] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,006 [-0,018; +0,030] |
| igual regla (cbis): candidato - campeon | +0,006 [-0,018; +0,030] |
| (i) detector (cbis): intermedio - campeon | +0,005 [-0,017; +0,027] |
| (ii) segmentador (cbis): candidato - intermedio | +0,001 [-0,005; +0,008] |
| igual regla (propio): candidato - campeon | +0,006 [-0,018; +0,030] |
| (i) detector (propio): intermedio - campeon | +0,005 [-0,017; +0,027] |
| (ii) segmentador (propio): candidato - intermedio | +0,001 [-0,005; +0,008] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,005 [-0,017; +0,027] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,743 | 0,817 | 0,851 | 0,871 | 0,916 | 0,936 | 0,743 | 0,817 | 0,851 | 0,871 | 0,926 | 0,946 | 0,550 | 0,688 | 0,738 | 0,757 | 0,817 | 0,896 | 0,763 | 0,763 | 0,621 | 0,651 | 0,265 | 1,01 |
| ev10 | 0,728 | 0,812 | 0,856 | 0,876 | 0,921 | 0,931 | 0,728 | 0,812 | 0,866 | 0,876 | 0,926 | 0,946 | 0,574 | 0,698 | 0,767 | 0,802 | 0,851 | 0,891 | 0,767 | 0,769 | 0,643 | 0,672 | 0,263 | 1,01 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,851 [0,794; 0,900] | 0,871 [0,813; 0,913] | 0,763 [0,691; 0,828] |
| campeon | IoU >= 0,1 | 0,851 [0,794; 0,900] | 0,871 [0,812; 0,913] | 0,763 [0,691; 0,828] |
| campeon | IoU >= 0,5 | 0,738 [0,648; 0,804] | 0,757 [0,683; 0,827] | 0,621 [0,533; 0,704] |
| ev10 | centro | 0,856 [0,801; 0,904] | 0,876 [0,819; 0,921] | 0,767 [0,697; 0,830] |
| ev10 | IoU >= 0,1 | 0,866 [0,804; 0,909] | 0,876 [0,823; 0,926] | 0,769 [0,698; 0,832] |
| ev10 | IoU >= 0,5 | 0,767 [0,669; 0,835] | 0,802 [0,731; 0,860] | 0,643 [0,559; 0,721] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,693, de 0,690 a 0,695.

## tompei_val_ext (320 masas, 300 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,624 | 0,670 | 0,766 | 0,875 | 0,138 | 0,579 [0,557; 0,602] | 96,4 [88,4; 104,1] |
| campeon | propio | 0,593 | 0,623 | 0,758 | 0,822 | 0,131 | 0,587 [0,565; 0,611] | 95,5 [87,3; 103,6] |
| intermedio | cbis | 0,709 | 0,742 | 0,781 | 0,950 | 0,170 | 0,621 [0,598; 0,643] | 78,8 [71,3; 86,7] |
| intermedio | propio | 0,680 | 0,701 | 0,784 | 0,894 | 0,164 | 0,636 [0,615; 0,657] | 74,7 [67,7; 82,2] |
| candidato | cbis | 0,738 | 0,769 | 0,809 | 0,950 | 0,205 | 0,664 [0,640; 0,688] | 75,5 [67,7; 83,8] |
| candidato | propio | 0,707 | 0,726 | 0,812 | 0,894 | 0,199 | 0,680 [0,657; 0,702] | 71,3 [64,0; 79,1] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,083 [+0,063; +0,104] |
| igual regla (cbis): candidato - campeon | +0,114 [+0,092; +0,137] |
| (i) detector (cbis): intermedio - campeon | +0,085 [+0,065; +0,107] |
| (ii) segmentador (cbis): candidato - intermedio | +0,029 [+0,022; +0,037] |
| igual regla (propio): candidato - campeon | +0,115 [+0,091; +0,139] |
| (i) detector (propio): intermedio - campeon | +0,088 [+0,065; +0,111] |
| (ii) segmentador (propio): candidato - intermedio | +0,027 [+0,020; +0,034] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,056 [+0,037; +0,076] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,553 | 0,697 | 0,759 | 0,822 | 0,916 | 0,966 | 0,525 | 0,662 | 0,741 | 0,794 | 0,891 | 0,950 | 0,338 | 0,434 | 0,497 | 0,547 | 0,694 | 0,797 | 0,631 | 0,610 | 0,413 | 0,358 | 0,143 | 1,38 |
| ev10 | 0,744 | 0,841 | 0,872 | 0,894 | 0,953 | 0,969 | 0,731 | 0,831 | 0,863 | 0,887 | 0,956 | 0,972 | 0,588 | 0,672 | 0,719 | 0,744 | 0,816 | 0,869 | 0,781 | 0,772 | 0,623 | 0,540 | 0,241 | 1,69 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,759 [0,701; 0,810] | 0,822 [0,769; 0,866] | 0,631 [0,579; 0,679] |
| campeon | IoU >= 0,1 | 0,741 [0,675; 0,790] | 0,794 [0,740; 0,847] | 0,610 [0,559; 0,659] |
| campeon | IoU >= 0,5 | 0,497 [0,436; 0,558] | 0,547 [0,483; 0,607] | 0,413 [0,362; 0,467] |
| ev10 | centro | 0,872 [0,833; 0,909] | 0,894 [0,855; 0,930] | 0,781 [0,739; 0,820] |
| ev10 | IoU >= 0,1 | 0,863 [0,822; 0,903] | 0,887 [0,847; 0,922] | 0,772 [0,730; 0,813] |
| ev10 | IoU >= 0,5 | 0,719 [0,663; 0,771] | 0,744 [0,691; 0,795] | 0,623 [0,570; 0,676] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,704, de 0,702 a 0,711.

## cesm_val_ext (42 masas, 22 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,556 | 0,610 | 0,693 | 0,881 | 0,065 | 0,483 [0,421; 0,537] | 117,2 [91,0; 145,9] |
| campeon | propio | 0,556 | 0,623 | 0,707 | 0,881 | 0,065 | 0,483 [0,421; 0,537] | 117,2 [91,0; 145,9] |
| intermedio | cbis | 0,591 | 0,647 | 0,735 | 0,881 | 0,084 | 0,527 [0,467; 0,580] | 109,9 [85,0; 136,5] |
| intermedio | propio | 0,591 | 0,654 | 0,743 | 0,881 | 0,084 | 0,527 [0,467; 0,580] | 109,9 [85,0; 136,5] |
| candidato | cbis | 0,623 | 0,660 | 0,749 | 0,881 | 0,099 | 0,570 [0,491; 0,649] | 99,2 [70,8; 130,2] |
| candidato | propio | 0,623 | 0,664 | 0,753 | 0,881 | 0,099 | 0,570 [0,491; 0,649] | 99,2 [70,8; 130,2] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,067 [+0,035; +0,106] |
| igual regla (cbis): candidato - campeon | +0,067 [+0,035; +0,106] |
| (i) detector (cbis): intermedio - campeon | +0,035 [+0,016; +0,056] |
| (ii) segmentador (cbis): candidato - intermedio | +0,032 [+0,006; +0,063] |
| igual regla (propio): candidato - campeon | +0,067 [+0,035; +0,106] |
| (i) detector (propio): intermedio - campeon | +0,035 [+0,016; +0,056] |
| (ii) segmentador (propio): candidato - intermedio | +0,032 [+0,006; +0,063] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,035 [+0,016; +0,056] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,905 | 0,929 | 0,929 | 0,929 | 0,976 | 0,976 | 0,619 | 0,786 | 0,810 | 0,833 | 0,857 | 0,905 | 0,357 | 0,476 | 0,500 | 0,524 | 0,619 | 0,690 | 0,871 | 0,680 | 0,423 | 0,281 | 0,125 | 0,79 |
| ev10 | 0,905 | 0,929 | 0,929 | 0,952 | 0,976 | 0,976 | 0,762 | 0,810 | 0,857 | 0,881 | 0,905 | 0,905 | 0,476 | 0,595 | 0,643 | 0,667 | 0,690 | 0,714 | 0,906 | 0,764 | 0,542 | 0,353 | 0,156 | 0,69 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,929 [0,846; 1,000] | 0,929 [0,861; 1,000] | 0,871 [0,782; 0,946] |
| campeon | IoU >= 0,1 | 0,810 [0,681; 0,939] | 0,833 [0,700; 0,957] | 0,680 [0,521; 0,844] |
| campeon | IoU >= 0,5 | 0,500 [0,333; 0,682] | 0,524 [0,340; 0,698] | 0,423 [0,263; 0,595] |
| ev10 | centro | 0,929 [0,854; 1,000] | 0,952 [0,872; 1,000] | 0,906 [0,818; 0,974] |
| ev10 | IoU >= 0,1 | 0,857 [0,727; 0,970] | 0,881 [0,765; 1,000] | 0,764 [0,627; 0,904] |
| ev10 | IoU >= 0,5 | 0,643 [0,450; 0,839] | 0,667 [0,488; 0,844] | 0,542 [0,355; 0,730] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,620, de 0,614 a 0,627.
