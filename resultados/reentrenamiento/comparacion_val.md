# Sistema reentrenado desde cero frente a la tesis, en validacion

Generado por `scripts/documento/reunir_resultados.py --reentrenamiento` con `pseudomass.evaluacion.prueba_reentrenada.comparar`. Sensibilidad con IoU >= 0,1 a 1 FP/img; Dice de extremo a extremo con el umbral de cada base. La linea base conserva sus detectores originales; la U-Net que reajusta sus cajas se reentreno (su sha256, en origen.csv).

| Base | Medida | tesis | reentrenado | Diferencia |
|---|---|---|---|---|
| CBIS-DDSM | Sensibilidad a 1 FP/img, linea base (IoU >= 0,1) | 0,871 | 0,871 | 0,000 |
| CBIS-DDSM | Sensibilidad a 1 FP/img, sistema propuesto (IoU >= 0,1) | 0,876 | 0,876 | 0,000 |
| CBIS-DDSM | Dice de extremo a extremo, linea base | 0,690 | 0,690 | 0,000 |
| CBIS-DDSM | Dice de extremo a extremo, sistema propuesto | 0,696 | 0,689 | -0,007 |
| CBIS-DDSM | Mejora del Dice (umbral de cada base) | 0,006 | -0,002 | -0,007 |
| CBIS-DDSM | Mejora del Dice (linea base con el umbral de CBIS-DDSM, regla registrada) | 0,006 | -0,002 | -0,007 |
| CBIS-DDSM | IC 95 % de la mejora, reentrenado | | [-0,021; 0,018] | |
| TOMPEI-CMMD | Sensibilidad a 1 FP/img, linea base (IoU >= 0,1) | 0,794 | 0,794 | 0,000 |
| TOMPEI-CMMD | Sensibilidad a 1 FP/img, sistema propuesto (IoU >= 0,1) | 0,887 | 0,891 | 0,003 |
| TOMPEI-CMMD | Dice de extremo a extremo, linea base | 0,593 | 0,593 | 0,000 |
| TOMPEI-CMMD | Dice de extremo a extremo, sistema propuesto | 0,707 | 0,710 | 0,003 |
| TOMPEI-CMMD | Mejora del Dice (umbral de cada base) | 0,115 | 0,118 | 0,003 |
| TOMPEI-CMMD | Mejora del Dice (linea base con el umbral de CBIS-DDSM, regla registrada) | 0,083 | 0,086 | 0,003 |
| TOMPEI-CMMD | IC 95 % de la mejora, reentrenado | | [0,095; 0,142] | |
| CDD-CESM | Sensibilidad a 1 FP/img, linea base (IoU >= 0,1) | 0,833 | 0,833 | 0,000 |
| CDD-CESM | Sensibilidad a 1 FP/img, sistema propuesto (IoU >= 0,1) | 0,881 | 0,905 | 0,024 |
| CDD-CESM | Dice de extremo a extremo, linea base | 0,556 | 0,556 | 0,000 |
| CDD-CESM | Dice de extremo a extremo, sistema propuesto | 0,623 | 0,624 | 0,002 |
| CDD-CESM | Mejora del Dice (umbral de cada base) | 0,067 | 0,068 | 0,002 |
| CDD-CESM | Mejora del Dice (linea base con el umbral de CBIS-DDSM, regla registrada) | 0,067 | 0,068 | 0,002 |
| CDD-CESM | IC 95 % de la mejora, reentrenado | | [0,036; 0,110] | |
| INbreast | Sensibilidad a 1 FP/img, linea base (IoU >= 0,1) | 0,969 | 0,969 | 0,000 |
| INbreast | Sensibilidad a 1 FP/img, sistema propuesto (IoU >= 0,1) | 0,969 | 0,969 | 0,000 |
| INbreast | Dice de extremo a extremo, linea base | 0,805 | 0,805 | 0,000 |
| INbreast | Dice de extremo a extremo, sistema propuesto | 0,839 | 0,844 | 0,005 |
| INbreast | Mejora del Dice (umbral de cada base) | 0,034 | 0,040 | 0,005 |
| INbreast | Mejora del Dice (linea base con el umbral de CBIS-DDSM, regla registrada) | 0,034 | 0,040 | 0,005 |
| INbreast | IC 95 % de la mejora, reentrenado | | [0,014; 0,075] | |
