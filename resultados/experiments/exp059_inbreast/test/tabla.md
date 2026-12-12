# Prueba unica: tabla (test)

Fecha 2026-11-22T02:21:46 · git 9d04ff42517f152c2ce568daa6aa62610a231815 · 5000 replicas por paciente.
Dice de cascada con la deteccion de mayor puntuacion (masa no hallada = 0). IoU (de mascaras) y HD95 (distancia de Hausdorff al 95 %, en **pixeles de la ventana de evaluacion**: 512 x 512 px = 3 veces el lado de la caja detectada; prediccion vacia = diagonal, 724 px) son medias sobre las masas halladas con la deteccion de mayor puntuacion que acierta. Regla `cbis`: umbral de 1 FP/img de CBIS val trasladado; `propio`: el de la validacion de cada base.

## cbis_test (378 masas, 201 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,693 | 0,699 | 0,816 | 0,857 | 0,212 | 0,696 [0,677; 0,715] | 47,3 [43,4; 51,3] |
| campeon | propio | 0,693 | 0,699 | 0,816 | 0,857 | 0,212 | 0,696 [0,677; 0,715] | 47,3 [43,4; 51,3] |
| intermedio | cbis | 0,681 | 0,689 | 0,819 | 0,841 | 0,207 | 0,697 [0,679; 0,716] | 46,8 [43,2; 50,6] |
| intermedio | propio | 0,681 | 0,689 | 0,819 | 0,841 | 0,207 | 0,697 [0,679; 0,716] | 46,8 [43,2; 50,6] |
| candidato | cbis | 0,686 | 0,692 | 0,823 | 0,841 | 0,187 | 0,701 [0,684; 0,718] | 46,8 [43,4; 50,3] |
| candidato | propio | 0,686 | 0,692 | 0,823 | 0,841 | 0,187 | 0,701 [0,684; 0,718] | 46,8 [43,4; 50,3] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | -0,008 [-0,025; +0,010] |
| igual regla (cbis): candidato - campeon | -0,008 [-0,025; +0,010] |
| (i) detector (cbis): intermedio - campeon | -0,012 [-0,028; +0,004] |
| (ii) segmentador (cbis): candidato - intermedio | +0,004 [-0,001; +0,010] |
| igual regla (propio): candidato - campeon | -0,008 [-0,025; +0,010] |
| (i) detector (propio): intermedio - campeon | -0,012 [-0,028; +0,004] |
| (ii) segmentador (propio): candidato - intermedio | +0,004 [-0,001; +0,010] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | -0,012 [-0,028; +0,004] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,683 | 0,778 | 0,825 | 0,857 | 0,918 | 0,950 | 0,688 | 0,791 | 0,831 | 0,862 | 0,923 | 0,950 | 0,590 | 0,696 | 0,749 | 0,775 | 0,831 | 0,884 | 0,730 | 0,736 | 0,651 | 0,677 | 0,308 | 1,05 |
| ev10 | 0,669 | 0,788 | 0,817 | 0,847 | 0,907 | 0,937 | 0,672 | 0,794 | 0,823 | 0,852 | 0,910 | 0,947 | 0,598 | 0,701 | 0,728 | 0,751 | 0,833 | 0,868 | 0,724 | 0,729 | 0,640 | 0,666 | 0,300 | 0,94 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,825 [0,784; 0,865] | 0,857 [0,818; 0,892] | 0,730 [0,688; 0,773] |
| campeon | IoU >= 0,1 | 0,831 [0,790; 0,871] | 0,862 [0,823; 0,898] | 0,736 [0,695; 0,780] |
| campeon | IoU >= 0,5 | 0,749 [0,697; 0,794] | 0,775 [0,722; 0,816] | 0,651 [0,600; 0,701] |
| ev10 | centro | 0,817 [0,777; 0,856] | 0,847 [0,809; 0,885] | 0,724 [0,682; 0,767] |
| ev10 | IoU >= 0,1 | 0,823 [0,783; 0,863] | 0,852 [0,816; 0,892] | 0,729 [0,687; 0,771] |
| ev10 | IoU >= 0,5 | 0,728 [0,681; 0,783] | 0,751 [0,707; 0,801] | 0,640 [0,588; 0,692] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,682, de 0,680 a 0,684.

## tompei_test_ext (745 masas, 700 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,620 | 0,673 | 0,758 | 0,889 | 0,134 | 0,562 [0,547; 0,578] | 100,1 [94,7; 105,4] |
| campeon | propio | 0,594 | 0,631 | 0,747 | 0,844 | 0,129 | 0,569 [0,553; 0,585] | 99,0 [93,6; 104,5] |
| intermedio | cbis | 0,704 | 0,741 | 0,785 | 0,945 | 0,167 | 0,616 [0,602; 0,629] | 76,4 [71,7; 81,3] |
| intermedio | propio | 0,687 | 0,711 | 0,779 | 0,913 | 0,164 | 0,624 [0,610; 0,637] | 74,4 [69,8; 79,3] |
| candidato | cbis | 0,732 | 0,768 | 0,813 | 0,945 | 0,195 | 0,655 [0,640; 0,668] | 73,6 [68,7; 78,6] |
| candidato | propio | 0,713 | 0,736 | 0,807 | 0,913 | 0,192 | 0,662 [0,648; 0,676] | 71,8 [67,1; 76,8] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,093 [+0,078; +0,108] |
| igual regla (cbis): candidato - campeon | +0,112 [+0,097; +0,127] |
| (i) detector (cbis): intermedio - campeon | +0,084 [+0,071; +0,098] |
| (ii) segmentador (cbis): candidato - intermedio | +0,028 [+0,023; +0,033] |
| igual regla (propio): candidato - campeon | +0,119 [+0,102; +0,136] |
| (i) detector (propio): intermedio - campeon | +0,093 [+0,077; +0,109] |
| (ii) segmentador (propio): candidato - intermedio | +0,026 [+0,021; +0,031] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,067 [+0,053; +0,081] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,507 | 0,681 | 0,795 | 0,854 | 0,928 | 0,972 | 0,485 | 0,647 | 0,756 | 0,817 | 0,906 | 0,953 | 0,305 | 0,404 | 0,494 | 0,572 | 0,719 | 0,812 | 0,632 | 0,599 | 0,390 | 0,316 | 0,144 | 1,36 |
| ev10 | 0,750 | 0,848 | 0,898 | 0,919 | 0,954 | 0,980 | 0,736 | 0,826 | 0,887 | 0,911 | 0,953 | 0,980 | 0,564 | 0,668 | 0,732 | 0,773 | 0,826 | 0,890 | 0,791 | 0,778 | 0,625 | 0,549 | 0,253 | 1,81 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,795 [0,761; 0,834] | 0,854 [0,828; 0,881] | 0,632 [0,602; 0,663] |
| campeon | IoU >= 0,1 | 0,756 [0,717; 0,790] | 0,817 [0,787; 0,845] | 0,599 [0,566; 0,630] |
| campeon | IoU >= 0,5 | 0,494 [0,452; 0,534] | 0,572 [0,530; 0,611] | 0,390 [0,355; 0,423] |
| ev10 | centro | 0,898 [0,875; 0,921] | 0,919 [0,900; 0,941] | 0,791 [0,767; 0,815] |
| ev10 | IoU >= 0,1 | 0,887 [0,859; 0,909] | 0,911 [0,890; 0,932] | 0,778 [0,752; 0,802] |
| ev10 | IoU >= 0,5 | 0,732 [0,698; 0,764] | 0,773 [0,744; 0,804] | 0,625 [0,591; 0,657] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,709, de 0,706 a 0,714.

## cesm_test_ext (83 masas, 35 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,805 | 0,824 | 0,824 | 1,000 | 0,231 | 0,698 [0,655; 0,738] | 59,7 [44,4; 77,3] |
| campeon | propio | 0,805 | 0,832 | 0,832 | 1,000 | 0,231 | 0,698 [0,655; 0,738] | 59,7 [44,4; 77,3] |
| intermedio | cbis | 0,847 | 0,855 | 0,855 | 1,000 | 0,277 | 0,747 [0,719; 0,776] | 44,0 [33,7; 57,7] |
| intermedio | propio | 0,847 | 0,856 | 0,856 | 1,000 | 0,277 | 0,747 [0,719; 0,776] | 44,0 [33,7; 57,7] |
| candidato | cbis | 0,878 | 0,889 | 0,889 | 1,000 | 0,346 | 0,794 [0,763; 0,824] | 41,4 [29,2; 56,6] |
| candidato | propio | 0,878 | 0,889 | 0,889 | 1,000 | 0,346 | 0,794 [0,763; 0,824] | 41,4 [29,2; 56,6] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,073 [+0,042; +0,112] |
| igual regla (cbis): candidato - campeon | +0,073 [+0,042; +0,112] |
| (i) detector (cbis): intermedio - campeon | +0,042 [+0,016; +0,076] |
| (ii) segmentador (cbis): candidato - intermedio | +0,030 [+0,016; +0,045] |
| igual regla (propio): candidato - campeon | +0,073 [+0,042; +0,112] |
| (i) detector (propio): intermedio - campeon | +0,042 [+0,016; +0,076] |
| (ii) segmentador (propio): candidato - intermedio | +0,030 [+0,016; +0,045] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,042 [+0,016; +0,076] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,916 | 0,952 | 1,000 | 1,000 | 1,000 | 1,000 | 0,904 | 0,940 | 0,988 | 0,988 | 1,000 | 1,000 | 0,783 | 0,867 | 0,904 | 0,904 | 0,928 | 0,964 | 0,916 | 0,902 | 0,825 | 0,733 | 0,379 | 0,92 |
| ev10 | 0,904 | 0,964 | 1,000 | 1,000 | 1,000 | 1,000 | 0,892 | 0,964 | 1,000 | 1,000 | 1,000 | 1,000 | 0,855 | 0,916 | 0,928 | 0,940 | 0,952 | 0,976 | 0,933 | 0,933 | 0,877 | 0,811 | 0,459 | 0,87 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 1,000 [0,968; 1,000] | 1,000 [1,000; 1,000] | 0,916 [0,879; 0,950] |
| campeon | IoU >= 0,1 | 0,988 [0,945; 1,000] | 0,988 [0,964; 1,000] | 0,902 [0,853; 0,946] |
| campeon | IoU >= 0,5 | 0,904 [0,823; 0,976] | 0,904 [0,826; 0,977] | 0,825 [0,741; 0,910] |
| ev10 | centro | 1,000 [0,962; 1,000] | 1,000 [1,000; 1,000] | 0,933 [0,897; 0,967] |
| ev10 | IoU >= 0,1 | 1,000 [0,959; 1,000] | 1,000 [1,000; 1,000] | 0,933 [0,896; 0,967] |
| ev10 | IoU >= 0,5 | 0,928 [0,855; 0,988] | 0,940 [0,873; 0,989] | 0,877 [0,802; 0,946] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,874, de 0,867 a 0,880.
