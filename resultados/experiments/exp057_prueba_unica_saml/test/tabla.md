# Prueba unica: tabla (test)

Fecha 2026-11-22T00:19:50 · git 9d04ff42517f152c2ce568daa6aa62610a231815 · 5000 replicas por paciente.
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

## cesm_test_ext (176 masas, 50 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,495 | 0,520 | 0,714 | 0,727 | 0,072 | 0,540 [0,488; 0,588] | 111,6 [91,9; 131,6] |
| campeon | propio | 0,522 | 0,548 | 0,715 | 0,767 | 0,075 | 0,539 [0,491; 0,585] | 111,9 [92,7; 131,2] |
| intermedio | cbis | 0,564 | 0,583 | 0,733 | 0,795 | 0,096 | 0,573 [0,527; 0,619] | 104,2 [85,4; 121,8] |
| intermedio | propio | 0,569 | 0,590 | 0,736 | 0,801 | 0,097 | 0,574 [0,528; 0,620] | 103,7 [84,7; 121,4] |
| candidato | cbis | 0,577 | 0,596 | 0,749 | 0,795 | 0,091 | 0,594 [0,548; 0,644] | 101,7 [81,3; 120,3] |
| candidato | propio | 0,581 | 0,601 | 0,750 | 0,801 | 0,091 | 0,595 [0,548; 0,645] | 101,3 [81,0; 120,1] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,086 [+0,057; +0,118] |
| igual regla (cbis): candidato - campeon | +0,081 [+0,049; +0,116] |
| (i) detector (cbis): intermedio - campeon | +0,069 [+0,036; +0,102] |
| (ii) segmentador (cbis): candidato - intermedio | +0,012 [+0,002; +0,025] |
| igual regla (propio): candidato - campeon | +0,059 [+0,040; +0,081] |
| (i) detector (propio): intermedio - campeon | +0,047 [+0,030; +0,066] |
| (ii) segmentador (propio): candidato - intermedio | +0,012 [+0,002; +0,025] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,074 [+0,045; +0,104] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,585 | 0,670 | 0,716 | 0,739 | 0,830 | 0,869 | 0,523 | 0,631 | 0,670 | 0,705 | 0,801 | 0,847 | 0,398 | 0,489 | 0,523 | 0,574 | 0,648 | 0,722 | 0,624 | 0,587 | 0,446 | 0,385 | 0,164 | 0,94 |
| ev10 | 0,614 | 0,722 | 0,756 | 0,790 | 0,835 | 0,858 | 0,568 | 0,682 | 0,727 | 0,773 | 0,812 | 0,847 | 0,472 | 0,528 | 0,614 | 0,648 | 0,710 | 0,744 | 0,672 | 0,642 | 0,523 | 0,484 | 0,234 | 1,29 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,716 [0,639; 0,790] | 0,739 [0,669; 0,813] | 0,624 [0,552; 0,706] |
| campeon | IoU >= 0,1 | 0,670 [0,595; 0,756] | 0,705 [0,636; 0,787] | 0,587 [0,514; 0,670] |
| campeon | IoU >= 0,5 | 0,523 [0,426; 0,643] | 0,574 [0,477; 0,680] | 0,446 [0,349; 0,563] |
| ev10 | centro | 0,756 [0,687; 0,835] | 0,790 [0,727; 0,858] | 0,672 [0,607; 0,755] |
| ev10 | IoU >= 0,1 | 0,727 [0,653; 0,817] | 0,773 [0,693; 0,852] | 0,642 [0,569; 0,727] |
| ev10 | IoU >= 0,5 | 0,614 [0,520; 0,716] | 0,648 [0,566; 0,743] | 0,523 [0,435; 0,631] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,579, de 0,571 a 0,585.
