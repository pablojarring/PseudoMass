# N2: dos calculos menores (solo validacion)

Script `scripts/n2_calculos_menores.py`; salidas en `/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp066_n2_calculos_menores/` (`n2.json`, `n2.md`). Solo `val` / `val_ext`: del indice de TOMPEI se filtra `role == "val_ext"` al leerlo y nada de `test` ni `test_ext` se calcula ni se lee de las predicciones.

## 1. Imagenes sin masa de TOMPEI val_ext y otros hallazgos

Origen: `/home/pdjarrin/Datasets/derived/tompei_cmmd_1536/index.csv`, columna `other_findings` (etiquetas de los JSON de TOMPEI-CMMD, ver `src/massfeat/autonomo/externas/tompei_cmmd.py`) y `neg_kind`.

- `val_ext`: 614 imagenes MLO de 409 pacientes; 304 imagenes (300 pacientes) con masa.
- Pacientes sin ninguna masa anotada: **159 imagenes de 109 pacientes** (comprobado).
- De esas 159: **110 imagenes (109 pacientes) llevan otro hallazgo anotado**; 49 son mamas `Normal` de la hoja clinica, sin hallazgo.
- Tipos en las 110 (etiqueta; una imagen puede llevar dos): calcificacion 84 (83 solo calc + 1 FA,calc), FAD 12 (11 + 1 FAD,dist), distorsion 11 (10 + 1), FA 4 (3 + 1), lipoma 1. FA y FAD son las abreviaturas de los JSON; el repositorio no trae su leyenda (la leyenda no se ha verificado en los metadatos originales aqui).
- La hoja clinica clasifica esas 159 imagenes asi: 82 Malignant, 28 Benign, 49 Normal. Es decir, 82 imagenes sin masa son de mamas con diagnostico maligno (en su mayoria calcificaciones).

Lectura: el 69 % de las imagenes sin masa de `val_ext` (110/159) tienen un hallazgo anotado que no es masa, y 82 son de mama con diagnostico maligno; un FP del detector sobre una de ellas puede ser una lesion real no anotada como masa (p. ej. distorsion o asimetria focal, o una calcificacion rodeada de densidad). Con estos datos no se puede decir cuantos FP caen realmente sobre el hallazgo: haria falta cruzar las cajas FP con los poligonos de otros hallazgos (no hecho; los poligonos estan en los JSON).

## 2. Estabilidad del bootstrap

Dato de partida: el IC 95 % de la diferencia por masa candidato - campeon en Dice de mayor puntuacion de la Tabla de exp057 (`exp057_prueba_unica_saml/val/tabla.json`) usa **5.000 replicas** de pacientes (`prueba_unica.REPLICAS`, semilla 0), no 2.000; 2.000 son las replicas de la FROC (`REPLICAS_FROC`). Se calculo con 2.000, 5.000 y 10.000 replicas, semillas 0 a 4, con `diagnostico_digital.ic_pareado` sobre las series de `scripts/r1_contrastes.py`. Con semilla 0 y 5.000 se reproduce `tabla.json` exactamente (diferencia 0). Contraste registrado (candidato con su regla - campeon con la suya); en CBIS y CDD-CESM las tres variantes (registrada, igual regla a y b) dan cifras identicas; las de TOMPEI estan en `n2.md`.

Rango (min a max) de cada extremo entre las 5 semillas:

| Base | Dif | 2.000: inf / sup | 5.000: inf / sup | 10.000: inf / sup |
|---|---|---|---|---|
| CBIS val | -0,0019 | -0,0199 a -0,0191 / 0,0153 a 0,0168 | -0,0202 a -0,0197 / 0,0155 a 0,0168 | -0,0200 a -0,0192 / 0,0156 a 0,0166 |
| TOMPEI val_ext | 0,0887 | 0,0642 a 0,0656 / 0,1122 a 0,1140 | 0,0640 a 0,0655 / 0,1128 a 0,1140 | 0,0644 a 0,0654 / 0,1129 a 0,1138 |
| CDD-CESM val_ext | 0,0593 | 0,0282 a 0,0302 / 0,0941 a 0,0959 | 0,0282 a 0,0299 / 0,0939 a 0,0951 | 0,0285 a 0,0300 / 0,0938 a 0,0947 |

Conclusion: **si cambia la tercera cifra decimal** de los extremos, en las tres bases, con cualquier numero de replicas (las semillas mueven cada extremo 0,001 a 0,002; con 10.000 replicas el rango es 0,0009 a 0,0015, apenas menor que con 2.000). Pasar de 2.000 a 10.000 no la estabiliza; el error de Monte Carlo es del orden de 0,001. Con dos decimales casi todo es estable (CBIS -0,02 y 0,02; CDD-CESM inferior 0,03; TOMPEI superior 0,11), salvo el extremo inferior de TOMPEI (0,064 a 0,066, cruza 0,065) y el superior de CDD-CESM (0,094 a 0,096, cruza 0,095). Ninguna conclusion cualitativa cambia (CBIS incluye 0; TOMPEI y CDD-CESM excluyen 0 con holgura). Si se quiere citar a tres decimales, conviene decir que la tercera cifra es ruido de remuestreo, o usar 2 decimales.
