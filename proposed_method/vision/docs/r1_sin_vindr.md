# R1.4: linea base pareada sin VinDr, a nivel de deteccion (FROC)

Respuesta a las objeciones M5 y M7 de `docs/revision_capitulo.md` (§5, punto 4). **Solo validacion** (CBIS val, TOMPEI `val_ext`, CDD-CESM `val_ext`); no se toca ninguna prueba ni se elige nada. Codigo: `scripts/r1_sin_vindr.py`; cifras: `exp062_r1_sin_vindr/r1.json` (`r1_metricas.json`, `entradas/`).

**Detectores.** 13 Faster R-CNN EfficientNet-B5 Mammo-CLIP sin VinDr (`exp041_factores_digital/tabla.csv`: `arch = effb5_mc`, `vindr = 0`): `exp012_det_effb5_mammoclip`, `exp017_g0_06_da8da5a6`, `exp017_g0_07_b2dd3846`, `exp017_g1_06_c4a0cbf4`, `exp017_g1_07_7e1f7a22`, `exp017_g2_07_281b934c`, `exp017_g3_03_5d0fe7e5`, `exp017_g3_04_2a2206b5`, `exp017_g3_06_ea9d24e1`, `exp022_top1_s2`, `exp022_top1_s3`, `exp022_top2_s2`, `exp022_top2_s3`.

**Conjuntos.** 30 subconjuntos distintos de 10 de esos 13 (`numpy.default_rng(20261117)`), con la misma fusion que E_V10 (`factores_digital.fundir_conjunto`: Platt por miembro ajustado en CBIS val, pesos uniformes, WBF con IoU 0,55). E_V10 = los 10 EfficientNet-B5 Mammo-CLIP **con** VinDr de `prueba_unica.E_V10`. Metricas con `detection.detector` (`froc_table`, `froc_auc`): sensibilidad a FP/img fijos (acierto por centro), TPR a 0,75 FP/img con IoU de cajas >= 0,1 y AUC de la FROC en [0, 1] FP/img. IC 95 % de la diferencia: bootstrap de pacientes (2000 replicas; los mismos pacientes remuestreados en ambos sistemas, todos los de la base). El "conjunto sin VinDr mediano" es, en cada base, el que ocupa el puesto central por AUC (centro) entre los 30.

## CBIS val (202 masas, 104 pacientes con masa, 104 pacientes remuestreados, 188 imagenes)

Fusion sin reajuste por mascara (igual para E_V10 y los conjuntos sin VinDr).

| Metrica | E_V10 | Sin VinDr: media | min.-max. | p2,5-p97,5 | Mediano (s15) | E_V10 - mediano [IC 95 %] | E_V10 gana (de 30) | Los 13 juntos |
|---|---|---|---|---|---|---|---|---|
| Sens. 0,25 FP/img | 0,748 | 0,702 | 0,673-0,728 | 0,680-0,728 | 0,693 | +0,054 [-0,021; +0,085] | 30 | 0,698 |
| Sens. 0,5 FP/img | 0,812 | 0,790 | 0,782-0,797 | 0,782-0,797 | 0,792 | +0,020 [-0,016; +0,055] | 30 | 0,787 |
| Sens. 1 FP/img | 0,871 | 0,860 | 0,851-0,866 | 0,851-0,866 | 0,856 | +0,015 [-0,016; +0,038] | 30 | 0,861 |
| Sens. 2 FP/img | 0,926 | 0,900 | 0,891-0,906 | 0,891-0,906 | 0,896 | +0,030 [+0,005; +0,049] | 30 | 0,896 |
| Sens. 4 FP/img | 0,936 | 0,936 | 0,931-0,941 | 0,931-0,941 | 0,936 | +0,000 [-0,015; +0,015] | 4 (+22 empates) | 0,941 |
| TPR 0,75 FP/img (IoU >= 0,1) | 0,842 | 0,842 | 0,832-0,856 | 0,832-0,856 | 0,837 | +0,005 [-0,023; +0,039] | 10 (+11 empates) | 0,837 |
| AUC FROC [0, 1] (centro) | 0,760 | 0,747 | 0,741-0,754 | 0,742-0,753 | 0,748 | +0,013 [-0,003; +0,029] | 30 | 0,747 |
| AUC FROC [0, 1] (IoU >= 0,1) | 0,761 | 0,754 | 0,746-0,761 | 0,746-0,760 | 0,754 | +0,007 [-0,011; +0,025] | 30 | 0,754 |

Con reajuste de cajas por mascara (`cascada_val.reajustar`, segmentador del campeon; CPU, fp32), solo E_V10 y el mediano:

| Metrica | E_V10 reajustado | Mediano reajustado | E_V10 - mediano [IC 95 %] |
|---|---|---|---|
| Sens. 1 FP/img | 0,871 | 0,851 | +0,020 [-0,010; +0,041] |
| TPR 0,75 FP/img (IoU >= 0,1) | 0,847 | 0,837 | +0,010 [-0,020; +0,039] |
| AUC FROC [0, 1] (centro) | 0,762 | 0,748 | +0,014 [-0,002; +0,031] |
| AUC FROC [0, 1] (IoU >= 0,1) | 0,763 | 0,749 | +0,015 [-0,002; +0,032] |

## TOMPEI val_ext (320 masas, 300 pacientes con masa, 409 pacientes remuestreados, 614 imagenes)

Fusion sin reajuste por mascara (igual para E_V10 y los conjuntos sin VinDr).

| Metrica | E_V10 | Sin VinDr: media | min.-max. | p2,5-p97,5 | Mediano (s06) | E_V10 - mediano [IC 95 %] | E_V10 gana (de 30) | Los 13 juntos |
|---|---|---|---|---|---|---|---|---|
| Sens. 0,25 FP/img | 0,766 | 0,516 | 0,481-0,544 | 0,488-0,539 | 0,509 | +0,256 [+0,190; +0,308] | 30 | 0,512 |
| Sens. 0,5 FP/img | 0,838 | 0,631 | 0,603-0,662 | 0,603-0,658 | 0,628 | +0,209 [+0,157; +0,260] | 30 | 0,625 |
| Sens. 1 FP/img | 0,912 | 0,770 | 0,731-0,800 | 0,734-0,795 | 0,772 | +0,141 [+0,098; +0,188] | 30 | 0,769 |
| Sens. 2 FP/img | 0,959 | 0,894 | 0,869-0,906 | 0,876-0,906 | 0,906 | +0,053 [+0,028; +0,085] | 30 | 0,891 |
| Sens. 4 FP/img | 0,972 | 0,946 | 0,938-0,956 | 0,938-0,956 | 0,947 | +0,025 [+0,009; +0,044] | 30 | 0,947 |
| TPR 0,75 FP/img (IoU >= 0,1) | 0,872 | 0,684 | 0,650-0,703 | 0,657-0,703 | 0,684 | +0,188 [+0,138; +0,234] | 30 | 0,678 |
| AUC FROC [0, 1] (centro) | 0,786 | 0,590 | 0,568-0,609 | 0,568-0,608 | 0,591 | +0,195 [+0,159; +0,231] | 30 | 0,586 |
| AUC FROC [0, 1] (IoU >= 0,1) | 0,781 | 0,572 | 0,550-0,593 | 0,551-0,591 | 0,572 | +0,210 [+0,173; +0,247] | 30 | 0,567 |

Con reajuste de cajas por mascara (`cascada_val.reajustar`, segmentador del campeon; CPU, fp32), solo E_V10 y el mediano:

| Metrica | E_V10 reajustado | Mediano reajustado | E_V10 - mediano [IC 95 %] |
|---|---|---|---|
| Sens. 1 FP/img | 0,906 | 0,766 | +0,141 [+0,099; +0,188] |
| TPR 0,75 FP/img (IoU >= 0,1) | 0,859 | 0,669 | +0,191 [+0,140; +0,236] |
| AUC FROC [0, 1] (centro) | 0,779 | 0,582 | +0,197 [+0,160; +0,233] |
| AUC FROC [0, 1] (IoU >= 0,1) | 0,772 | 0,564 | +0,208 [+0,171; +0,245] |

## CDD-CESM val_ext (42 masas, 22 pacientes con masa, 59 pacientes remuestreados, 121 imagenes)

Fusion sin reajuste por mascara (igual para E_V10 y los conjuntos sin VinDr).

| Metrica | E_V10 | Sin VinDr: media | min.-max. | p2,5-p97,5 | Mediano (s20) | E_V10 - mediano [IC 95 %] | E_V10 gana (de 30) | Los 13 juntos |
|---|---|---|---|---|---|---|---|---|
| Sens. 0,25 FP/img | 0,905 | 0,867 | 0,810-0,905 | 0,827-0,887 | 0,833 | +0,071 [-0,043; +0,167] | 29 (+1 empates) | 0,881 |
| Sens. 0,5 FP/img | 0,929 | 0,914 | 0,881-0,929 | 0,898-0,929 | 0,905 | +0,024 [-0,022; +0,080] | 17 (+13 empates) | 0,905 |
| Sens. 1 FP/img | 0,952 | 0,929 | 0,929-0,929 | 0,929-0,929 | 0,929 | +0,024 [+0,000; +0,073] | 30 | 0,929 |
| Sens. 2 FP/img | 0,976 | 0,952 | 0,929-0,952 | 0,946-0,952 | 0,952 | +0,024 [-0,026; +0,073] | 30 | 0,952 |
| Sens. 4 FP/img | 0,976 | 0,976 | 0,976-0,976 | 0,976-0,976 | 0,976 | +0,000 [+0,000; +0,000] | 0 (+30 empates) | 0,976 |
| TPR 0,75 FP/img (IoU >= 0,1) | 0,833 | 0,726 | 0,690-0,786 | 0,690-0,768 | 0,714 | +0,119 [+0,000; +0,222] | 30 | 0,690 |
| AUC FROC [0, 1] (centro) | 0,902 | 0,867 | 0,853-0,885 | 0,855-0,881 | 0,867 | +0,035 [+0,002; +0,075] | 30 | 0,861 |
| AUC FROC [0, 1] (IoU >= 0,1) | 0,745 | 0,629 | 0,603-0,663 | 0,606-0,659 | 0,630 | +0,115 [+0,030; +0,202] | 30 | 0,616 |

Con reajuste de cajas por mascara (`cascada_val.reajustar`, segmentador del campeon; CPU, fp32), solo E_V10 y el mediano:

| Metrica | E_V10 reajustado | Mediano reajustado | E_V10 - mediano [IC 95 %] |
|---|---|---|---|
| Sens. 1 FP/img | 0,952 | 0,929 | +0,024 [+0,000; +0,074] |
| TPR 0,75 FP/img (IoU >= 0,1) | 0,857 | 0,714 | +0,143 [+0,000; +0,250] |
| AUC FROC [0, 1] (centro) | 0,901 | 0,860 | +0,041 [+0,006; +0,083] |
| AUC FROC [0, 1] (IoU >= 0,1) | 0,750 | 0,624 | +0,126 [+0,033; +0,217] |

## Reproduccion de `exp057_prueba_unica_saml/val/tabla.json` (E_V10, detector)

| Base | Sin reajuste: dif. max. | a 3 decimales | Con reajuste (CPU): dif. max. | a 3 decimales |
|---|---|---|---|---|
| CBIS val | 0,005 | no | 0,000 | si |
| TOMPEI val_ext | 0,012 | no | 0,006 | no |
| CDD-CESM val_ext | 0,024 | no | 0,000 | no |

La referencia (`tabla.json`) incluye el reajuste por mascara; la columna sin reajuste solo comprueba la fusion y las metricas.

## Lectura

1. **TOMPEI `val_ext` (digital): el efecto es del conjunto con VinDr y no del azar del muestreo.** E_V10 supera a los 30 conjuntos sin VinDr en todas las metricas; frente al mediano, +0,141 [+0,098; +0,188] de sensibilidad a 1 FP/img y +0,195 [+0,159; +0,231] de AUC (centro). El AUC de la banda va de 0,568 a 0,609 y E_V10 tiene 0,786: ni el mejor conjunto sin VinDr se acerca.
2. **CBIS val (pelicula): la diferencia es pequena y no distinguible de cero; no es negativa.** E_V10 queda por encima de los 30 conjuntos en sensibilidad a 1 FP/img (30/30) y AUC (30/30), pero frente al mediano la diferencia es +0,015 [-0,016; +0,038] y +0,013 [-0,003; +0,029]; en TPR a 0,75 FP/img (IoU >= 0,1) gana 10, empata 11 y pierde 9 de los 30. VinDr no se paga en pelicula, aunque tampoco se demuestra que ayude.
3. **CDD-CESM `val_ext`: mismo signo que TOMPEI, pero con 42 masas y 22 pacientes los IC llegan a cero** (sens. a 1 FP/img +0,024 [0,000; +0,073]); la banda sin VinDr es un solo valor (0,929) porque la FROC avanza a saltos de una masa.
4. **Alcance.** Los 30 conjuntos salen de solo 13 detectores y comparten al menos 7 miembros entre cualquier par: la banda subestima la variabilidad entre entrenamientos y el IC por paciente no la recoge. Los 13 no comparten receta con E_V10 (mismas arquitectura, preentrenamiento y fusion, distinta tasa de aprendizaje/EMA/semillas). La comparacion principal es sin reajuste por mascara; con reajuste (CPU, fp32) solo se hizo para E_V10 y el mediano y da lo mismo en TOMPEI (+0,141 [+0,099; +0,188]) y en CBIS (+0,020 [-0,010; +0,041]).
5. **Limites tecnicos.** E_V10 con reajuste reproduce `tabla.json` a 3 decimales en CBIS, pero no en TOMPEI (sens. a 0,5 FP/img -0,006, AUC -0,0013) ni del todo en CDD-CESM (<= 0,0002), por la inferencia de segmentacion en CPU fp32 frente a GPU bf16. Las predicciones en CDD-CESM de los 13 detectores sin VinDr tambien son CPU fp32 (en un miembro de E_V10 cambia una masa a 1 FP/img y ~0,003-0,005 de AUC frente a GPU). Es nivel de deteccion: el Dice de cascada de un conjunto sin VinDr sigue pendiente (G).

Nivel de sistema (Dice de cascada de estos mismos 30 conjuntos): ver `docs/n7_sin_vindr_cascada.md` (N7, `exp070_n7_sin_vindr_cascada`); cierra el pendiente (G) de arriba.
