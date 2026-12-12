# Prueba unica: tabla (val)

Fecha 2026-11-16T18:06:34 · git eaa1ff57b20fd22c726f0f6bcf0a4ee2d6b9bd52 · 5000 replicas por paciente.
Dice de cascada con la deteccion de mayor puntuacion (masa no hallada = 0). IoU (de mascaras) y HD95 (distancia de Hausdorff al 95 %, en **pixeles de la ventana de evaluacion**: 512 x 512 px = 3 veces el lado de la caja detectada; prediccion vacia = diagonal, 724 px) son medias sobre las masas halladas con la deteccion de mayor puntuacion que acierta. Regla `cbis`: umbral de 1 FP/img de CBIS val trasladado; `propio`: el de la validacion de cada base.

## cbis_val (202 masas, 104 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,690 | 0,703 | 0,807 | 0,871 | 0,193 | 0,671 [0,645; 0,697] | 55,5 [47,9; 64,8] |
| campeon | propio | 0,690 | 0,703 | 0,807 | 0,871 | 0,193 | 0,671 [0,645; 0,697] | 55,5 [47,9; 64,8] |
| intermedio | cbis | 0,685 | 0,705 | 0,809 | 0,871 | 0,190 | 0,665 [0,638; 0,692] | 56,4 [48,7; 65,6] |
| intermedio | propio | 0,685 | 0,705 | 0,809 | 0,871 | 0,190 | 0,665 [0,638; 0,692] | 56,4 [48,7; 65,6] |
| candidato | cbis | 0,688 | 0,702 | 0,805 | 0,871 | 0,173 | 0,670 [0,643; 0,695] | 56,3 [48,5; 65,3] |
| candidato | propio | 0,688 | 0,702 | 0,805 | 0,871 | 0,173 | 0,670 [0,643; 0,695] | 56,3 [48,5; 65,3] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | -0,002 [-0,020; +0,016] |
| igual regla (cbis): candidato - campeon | -0,002 [-0,020; +0,016] |
| (i) detector (cbis): intermedio - campeon | -0,005 [-0,023; +0,012] |
| (ii) segmentador (cbis): candidato - intermedio | +0,003 [-0,003; +0,010] |
| igual regla (propio): candidato - campeon | -0,002 [-0,020; +0,016] |
| (i) detector (propio): intermedio - campeon | -0,005 [-0,023; +0,012] |
| (ii) segmentador (propio): candidato - intermedio | +0,003 [-0,003; +0,010] |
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

Semillas sueltas de `saml` (E_V10, regla propio): media 0,685, de 0,682 a 0,688.

## tompei_val_ext (320 masas, 300 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,624 | 0,670 | 0,766 | 0,875 | 0,138 | 0,579 [0,557; 0,602] | 96,4 [88,4; 104,1] |
| campeon | propio | 0,593 | 0,623 | 0,758 | 0,822 | 0,131 | 0,587 [0,565; 0,611] | 95,5 [87,3; 103,6] |
| intermedio | cbis | 0,709 | 0,743 | 0,777 | 0,956 | 0,170 | 0,614 [0,592; 0,636] | 76,2 [69,2; 83,6] |
| intermedio | propio | 0,683 | 0,709 | 0,783 | 0,906 | 0,165 | 0,627 [0,606; 0,648] | 73,0 [66,3; 79,9] |
| candidato | cbis | 0,740 | 0,774 | 0,809 | 0,956 | 0,215 | 0,660 [0,637; 0,684] | 72,8 [65,3; 80,5] |
| candidato | propio | 0,713 | 0,738 | 0,814 | 0,906 | 0,209 | 0,673 [0,651; 0,695] | 69,7 [62,7; 77,0] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,089 [+0,065; +0,113] |
| igual regla (cbis): candidato - campeon | +0,117 [+0,093; +0,141] |
| (i) detector (cbis): intermedio - campeon | +0,085 [+0,063; +0,108] |
| (ii) segmentador (cbis): candidato - intermedio | +0,031 [+0,023; +0,040] |
| igual regla (propio): candidato - campeon | +0,120 [+0,094; +0,147] |
| (i) detector (propio): intermedio - campeon | +0,091 [+0,066; +0,116] |
| (ii) segmentador (propio): candidato - intermedio | +0,029 [+0,022; +0,037] |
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

Semillas sueltas de `saml` (E_V10, regla propio): media 0,710, de 0,708 a 0,716.

## cesm_val_ext (32 masas, 15 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,805 | 0,813 | 0,840 | 0,969 | 0,260 | 0,723 [0,660; 0,773] | 43,8 [34,3; 55,9] |
| campeon | propio | 0,805 | 0,813 | 0,840 | 0,969 | 0,260 | 0,723 [0,660; 0,773] | 43,8 [34,3; 55,9] |
| intermedio | cbis | 0,819 | 0,822 | 0,849 | 0,969 | 0,268 | 0,744 [0,674; 0,795] | 35,0 [29,1; 41,7] |
| intermedio | propio | 0,819 | 0,822 | 0,849 | 0,969 | 0,268 | 0,744 [0,674; 0,795] | 35,0 [29,1; 41,7] |
| candidato | cbis | 0,840 | 0,848 | 0,876 | 0,969 | 0,291 | 0,775 [0,714; 0,822] | 31,9 [27,1; 37,1] |
| candidato | propio | 0,840 | 0,848 | 0,876 | 0,969 | 0,291 | 0,775 [0,714; 0,822] | 31,9 [27,1; 37,1] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,035 [+0,009; +0,070] |
| igual regla (cbis): candidato - campeon | +0,035 [+0,009; +0,070] |
| (i) detector (cbis): intermedio - campeon | +0,015 [-0,006; +0,038] |
| (ii) segmentador (cbis): candidato - intermedio | +0,021 [+0,001; +0,042] |
| igual regla (propio): candidato - campeon | +0,035 [+0,009; +0,070] |
| (i) detector (propio): intermedio - campeon | +0,015 [-0,006; +0,038] |
| (ii) segmentador (propio): candidato - intermedio | +0,021 [+0,001; +0,042] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,015 [-0,006; +0,038] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,875 | 0,938 | 0,969 | 0,969 | 0,969 | 1,000 | 0,875 | 0,938 | 0,969 | 0,969 | 0,969 | 1,000 | 0,844 | 0,938 | 0,938 | 0,969 | 0,969 | 0,969 | 0,905 | 0,905 | 0,890 | 0,843 | 0,426 | 0,81 |
| ev10 | 0,969 | 0,969 | 0,969 | 0,969 | 1,000 | 1,000 | 0,969 | 0,969 | 0,969 | 0,969 | 1,000 | 1,000 | 0,875 | 0,906 | 0,906 | 0,906 | 0,906 | 0,938 | 0,957 | 0,957 | 0,886 | 0,839 | 0,495 | 0,84 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,969 [0,895; 1,000] | 0,969 [0,909; 1,000] | 0,905 [0,819; 0,993] |
| campeon | IoU >= 0,1 | 0,969 [0,895; 1,000] | 0,969 [0,909; 1,000] | 0,905 [0,819; 0,993] |
| campeon | IoU >= 0,5 | 0,938 [0,881; 1,000] | 0,969 [0,909; 1,000] | 0,890 [0,787; 0,993] |
| ev10 | centro | 0,969 [0,909; 1,000] | 0,969 [0,909; 1,000] | 0,957 [0,887; 1,000] |
| ev10 | IoU >= 0,1 | 0,969 [0,909; 1,000] | 0,969 [0,909; 1,000] | 0,957 [0,887; 1,000] |
| ev10 | IoU >= 0,5 | 0,906 [0,762; 1,000] | 0,906 [0,762; 1,000] | 0,886 [0,723; 0,997] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,837, de 0,831 a 0,844.
