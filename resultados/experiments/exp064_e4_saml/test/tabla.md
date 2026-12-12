# Prueba unica: tabla (test)

Fecha 2026-11-22T01:04:23 · git 9d04ff42517f152c2ce568daa6aa62610a231815 · 5000 replicas por paciente.
Dice de cascada con la deteccion de mayor puntuacion (masa no hallada = 0). IoU (de mascaras) y HD95 (distancia de Hausdorff al 95 %, en **pixeles de la ventana de evaluacion**: 512 x 512 px = 3 veces el lado de la caja detectada; prediccion vacia = diagonal, 724 px) son medias sobre las masas halladas con la deteccion de mayor puntuacion que acierta. Regla `cbis`: umbral de 1 FP/img de CBIS val trasladado; `propio`: el de la validacion de cada base.

## cbis_test (378 masas, 201 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,693 | 0,699 | 0,816 | 0,857 | 0,212 | 0,696 [0,677; 0,715] | 47,3 [43,4; 51,3] |
| campeon | propio | 0,693 | 0,699 | 0,816 | 0,857 | 0,212 | 0,696 [0,677; 0,715] | 47,3 [43,4; 51,3] |
| intermedio | cbis | 0,682 | 0,688 | 0,821 | 0,839 | 0,209 | 0,701 [0,682; 0,719] | 46,1 [42,6; 49,8] |
| intermedio | propio | 0,682 | 0,688 | 0,821 | 0,839 | 0,209 | 0,701 [0,682; 0,719] | 46,1 [42,6; 49,8] |
| candidato | cbis | 0,684 | 0,689 | 0,822 | 0,839 | 0,187 | 0,702 [0,685; 0,719] | 46,5 [43,3; 50,0] |
| candidato | propio | 0,684 | 0,689 | 0,822 | 0,839 | 0,187 | 0,702 [0,685; 0,719] | 46,5 [43,3; 50,0] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | -0,009 [-0,027; +0,009] |
| igual regla (cbis): candidato - campeon | -0,009 [-0,027; +0,009] |
| (i) detector (cbis): intermedio - campeon | -0,012 [-0,028; +0,005] |
| (ii) segmentador (cbis): candidato - intermedio | +0,002 [-0,003; +0,008] |
| igual regla (propio): candidato - campeon | -0,009 [-0,027; +0,009] |
| (i) detector (propio): intermedio - campeon | -0,012 [-0,028; +0,005] |
| (ii) segmentador (propio): candidato - intermedio | +0,002 [-0,003; +0,008] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | -0,012 [-0,028; +0,005] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,683 | 0,778 | 0,825 | 0,857 | 0,918 | 0,950 | 0,688 | 0,791 | 0,831 | 0,862 | 0,923 | 0,950 | 0,590 | 0,696 | 0,749 | 0,775 | 0,831 | 0,884 | 0,730 | 0,736 | 0,651 | 0,677 | 0,308 | 1,05 |
| ev10 | 0,664 | 0,783 | 0,815 | 0,847 | 0,899 | 0,937 | 0,675 | 0,799 | 0,823 | 0,852 | 0,902 | 0,942 | 0,606 | 0,698 | 0,735 | 0,759 | 0,817 | 0,865 | 0,720 | 0,726 | 0,642 | 0,661 | 0,300 | 0,89 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,825 [0,784; 0,865] | 0,857 [0,818; 0,892] | 0,730 [0,688; 0,773] |
| campeon | IoU >= 0,1 | 0,831 [0,790; 0,871] | 0,862 [0,823; 0,898] | 0,736 [0,695; 0,780] |
| campeon | IoU >= 0,5 | 0,749 [0,697; 0,794] | 0,775 [0,722; 0,816] | 0,651 [0,600; 0,701] |
| ev10 | centro | 0,815 [0,771; 0,858] | 0,847 [0,811; 0,884] | 0,720 [0,678; 0,764] |
| ev10 | IoU >= 0,1 | 0,823 [0,779; 0,864] | 0,852 [0,814; 0,888] | 0,726 [0,684; 0,769] |
| ev10 | IoU >= 0,5 | 0,735 [0,689; 0,786] | 0,759 [0,711; 0,809] | 0,642 [0,593; 0,694] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,680, de 0,678 a 0,682.

## tompei_test_ext (745 masas, 700 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,620 | 0,673 | 0,758 | 0,889 | 0,134 | 0,562 [0,547; 0,578] | 100,1 [94,7; 105,4] |
| campeon | propio | 0,594 | 0,631 | 0,747 | 0,844 | 0,129 | 0,569 [0,553; 0,585] | 99,0 [93,6; 104,5] |
| intermedio | cbis | 0,701 | 0,739 | 0,776 | 0,952 | 0,160 | 0,606 [0,591; 0,620] | 81,7 [77,0; 86,7] |
| intermedio | propio | 0,679 | 0,706 | 0,774 | 0,913 | 0,157 | 0,615 [0,600; 0,628] | 80,1 [75,4; 85,3] |
| candidato | cbis | 0,731 | 0,768 | 0,807 | 0,952 | 0,188 | 0,649 [0,634; 0,663] | 77,4 [72,5; 82,5] |
| candidato | propio | 0,707 | 0,733 | 0,804 | 0,913 | 0,182 | 0,656 [0,641; 0,670] | 76,0 [71,1; 81,1] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,087 [+0,072; +0,102] |
| igual regla (cbis): candidato - campeon | +0,112 [+0,097; +0,127] |
| (i) detector (cbis): intermedio - campeon | +0,081 [+0,068; +0,095] |
| (ii) segmentador (cbis): candidato - intermedio | +0,031 [+0,026; +0,036] |
| igual regla (propio): candidato - campeon | +0,113 [+0,097; +0,130] |
| (i) detector (propio): intermedio - campeon | +0,086 [+0,071; +0,101] |
| (ii) segmentador (propio): candidato - intermedio | +0,028 [+0,023; +0,033] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,059 [+0,046; +0,073] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,507 | 0,681 | 0,795 | 0,854 | 0,928 | 0,972 | 0,485 | 0,647 | 0,756 | 0,817 | 0,906 | 0,953 | 0,305 | 0,404 | 0,494 | 0,572 | 0,719 | 0,812 | 0,632 | 0,599 | 0,390 | 0,316 | 0,144 | 1,36 |
| ev10 | 0,745 | 0,850 | 0,899 | 0,925 | 0,961 | 0,980 | 0,722 | 0,832 | 0,874 | 0,905 | 0,953 | 0,981 | 0,545 | 0,652 | 0,710 | 0,760 | 0,821 | 0,871 | 0,787 | 0,770 | 0,608 | 0,537 | 0,241 | 1,68 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,795 [0,761; 0,834] | 0,854 [0,828; 0,881] | 0,632 [0,602; 0,663] |
| campeon | IoU >= 0,1 | 0,756 [0,717; 0,790] | 0,817 [0,787; 0,845] | 0,599 [0,566; 0,630] |
| campeon | IoU >= 0,5 | 0,494 [0,452; 0,534] | 0,572 [0,530; 0,611] | 0,390 [0,355; 0,423] |
| ev10 | centro | 0,899 [0,872; 0,920] | 0,925 [0,905; 0,945] | 0,787 [0,762; 0,811] |
| ev10 | IoU >= 0,1 | 0,874 [0,849; 0,900] | 0,905 [0,883; 0,927] | 0,770 [0,744; 0,795] |
| ev10 | IoU >= 0,5 | 0,710 [0,676; 0,746] | 0,760 [0,728; 0,791] | 0,608 [0,575; 0,642] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,704, de 0,700 a 0,710.

## cesm_test_ext (176 masas, 50 pacientes)

| Sistema | Regla | Dice (mayor punt.) | Dice (mejor det.) | Dice halladas | Sens. al umbral | F1 de borde | IoU halladas [IC 95 %] | HD95 halladas, px [IC 95 %] |
|---|---|---|---|---|---|---|---|---|
| campeon | cbis | 0,495 | 0,520 | 0,714 | 0,727 | 0,072 | 0,540 [0,488; 0,588] | 111,6 [91,9; 131,6] |
| campeon | propio | 0,522 | 0,548 | 0,715 | 0,767 | 0,075 | 0,539 [0,491; 0,585] | 111,9 [92,7; 131,2] |
| intermedio | cbis | 0,557 | 0,572 | 0,729 | 0,784 | 0,091 | 0,573 [0,528; 0,619] | 105,1 [86,3; 122,6] |
| intermedio | propio | 0,568 | 0,587 | 0,733 | 0,801 | 0,093 | 0,571 [0,526; 0,617] | 105,4 [86,5; 123,0] |
| candidato | cbis | 0,568 | 0,585 | 0,746 | 0,784 | 0,087 | 0,594 [0,548; 0,644] | 102,2 [82,0; 120,8] |
| candidato | propio | 0,578 | 0,600 | 0,749 | 0,801 | 0,090 | 0,591 [0,545; 0,642] | 103,2 [82,8; 121,8] |

| Diferencia (Dice de mayor puntuacion) | Valor [IC 95 %] |
|---|---|
| registrada: candidato(propio) - campeon(cbis) | +0,083 [+0,050; +0,118] |
| igual regla (cbis): candidato - campeon | +0,072 [+0,034; +0,111] |
| (i) detector (cbis): intermedio - campeon | +0,061 [+0,024; +0,099] |
| (ii) segmentador (cbis): candidato - intermedio | +0,011 [-0,000; +0,024] |
| igual regla (propio): candidato - campeon | +0,056 [+0,027; +0,086] |
| (i) detector (propio): intermedio - campeon | +0,046 [+0,020; +0,071] |
| (ii) segmentador (propio): candidato - intermedio | +0,010 [-0,001; +0,024] |
| (i) detector (registrada): intermedio(propio) - campeon(cbis) | +0,073 [+0,040; +0,105] |

| Detector | centro 0.25 | centro 0.5 | centro 0.75 | centro 1.0 | centro 2.0 | centro 4.0 | IoU10 0.25 | IoU10 0.5 | IoU10 0.75 | IoU10 1.0 | IoU10 2.0 | IoU10 4.0 | IoU50 0.25 | IoU50 0.5 | IoU50 0.75 | IoU50 1.0 | IoU50 2.0 | IoU50 4.0 | AUC centro | AUC IoU10 | AUC IoU50 | mAP50 | mAP50-95 | FP/img con regla cbis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| campeon | 0,585 | 0,670 | 0,716 | 0,739 | 0,830 | 0,869 | 0,523 | 0,631 | 0,670 | 0,705 | 0,801 | 0,847 | 0,398 | 0,489 | 0,523 | 0,574 | 0,648 | 0,722 | 0,624 | 0,587 | 0,446 | 0,385 | 0,164 | 0,94 |
| ev10 | 0,614 | 0,722 | 0,767 | 0,784 | 0,824 | 0,869 | 0,585 | 0,676 | 0,750 | 0,767 | 0,801 | 0,881 | 0,477 | 0,540 | 0,642 | 0,676 | 0,716 | 0,750 | 0,679 | 0,649 | 0,536 | 0,481 | 0,226 | 1,02 |

| Detector | Acierto | Sens. 0,75 FP/img [IC 95 %] | Sens. 1,0 FP/img [IC 95 %] | AUC FROC en [0, 1] FP/img [IC 95 %] |
|---|---|---|---|---|
| campeon | centro | 0,716 [0,639; 0,790] | 0,739 [0,669; 0,813] | 0,624 [0,552; 0,706] |
| campeon | IoU >= 0,1 | 0,670 [0,595; 0,756] | 0,705 [0,636; 0,787] | 0,587 [0,514; 0,670] |
| campeon | IoU >= 0,5 | 0,523 [0,426; 0,643] | 0,574 [0,477; 0,680] | 0,446 [0,349; 0,563] |
| ev10 | centro | 0,767 [0,709; 0,839] | 0,784 [0,722; 0,858] | 0,679 [0,615; 0,760] |
| ev10 | IoU >= 0,1 | 0,750 [0,676; 0,823] | 0,767 [0,693; 0,848] | 0,649 [0,576; 0,733] |
| ev10 | IoU >= 0,5 | 0,642 [0,534; 0,744] | 0,676 [0,594; 0,766] | 0,536 [0,448; 0,639] |

IC 95 % por bootstrap de pacientes (2000 replicas). AUC: area bajo sensibilidad frente a FP/img entre 0 y 1 (exacta, escalera).

Semillas sueltas de `saml` (E_V10, regla propio): media 0,577, de 0,568 a 0,583.
