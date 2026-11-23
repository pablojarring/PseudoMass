# N8: Dice por imagen en el que las falsas alarmas cuentan (solo validacion)

Script `scripts/n8_dice_imagen.py` (reutiliza de `scripts/n6_recorte_gt.py` la geometria de pegado, las cuatro bases y el bootstrap); prueba `tests/test_n8_dice_imagen.py`; salidas en `/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp071_n8_dice_imagen/` (`n8.json`, `n8_tablas.md`). Solo `role == "val"` (CBIS) y `val_ext` (TOMPEI, CDD-CESM, INbreast [permiso en tramite]); nada de `test`, `test_ext` ni VinDr `test`. Informa la decision de Pablo del marcador de `docs/capitulo_metodos.md` §4.2 y la objecion M8 de `docs/revision_metodos.md` (el Dice de mayor puntuacion empareja con la anotacion y las falsas alarmas no lo bajan). No elige nada ni cambia el sistema congelado.

## 1. Definicion (fijada antes de mirar ninguna cifra)

- **Prediccion de una imagen** = union de las mascaras pegadas en la imagen original de TODAS las detecciones con puntuacion >= umbral. Cada una se segmenta en su cuadro de 512 px (2 veces el lado mayor de la caja; ventana de 3 veces el lado, como el sistema) con el segmentador del sistema, componente central de `prob > 0,5`, y se pega con la geometria de `n6_recorte_gt.pegar`.
- **Verdad terreno** = union de todas las mascaras anotadas de la imagen, a la resolucion original y sin recortar.
- **Dice por imagen**, solo en imagenes con masa: 2 |P n G| / (|P| + |G|); sin ninguna deteccion que pase el umbral vale 0. Media por imagen e IC 95 % por bootstrap de pacientes (10.000 replicas, semilla 0, el mismo calculo que `r1_contrastes.contraste` a traves de `n6_recorte_gt.ic_boot`).
- **Imagenes sin masa**: fraccion con al menos una deteccion que pasa el umbral (una deteccion cuenta aunque su mascara salga vacia), numero medio de detecciones por imagen y area predicha media como % del area de la imagen (la imagen completa, no solo la mama). En TOMPEI se separan las imagenes de `neg_kind == otros_hallazgos` y `normal` del indice (`index.csv`); son imagenes sin masa, no pacientes sin masa (el recuento por pacientes de `docs/n2_calculos_menores.md` §1 es otro).
- **Variante "solo la de mayor puntuacion de la imagen"**: lo mismo con una sola deteccion por imagen, la de mayor puntuacion entre las que pasan el umbral.
- **Diagnostico "sin falsas alarmas"** (usa la anotacion, no es un sistema desplegable): solo las detecciones que aciertan una masa (centro dentro de una caja anotada). Separa lo que cuestan las falsas alarmas de lo que cuesta el contorno y la sensibilidad.
- **Referencia**: el Dice de mayor puntuacion oficial de cada sistema, por masa, de `exp057_prueba_unica_saml/val/tabla.json` y `exp059_inbreast/val/tabla.json` (la clave `cesm_val_ext` de este ultimo es INbreast). No es comparable cifra a cifra: la oficial promedia masas, esta imagenes (y una imagen con varias masas pesa una vez), y la oficial se calcula recortada al cuadro de 512 px (N6).
- **Reglas y sistemas**: (a) = umbral de 1 FP/img de CBIS `val` trasladado; (b) = 1 FP/img en el `val_ext` de cada base (en CBIS son la misma). Campeon con (a) (la registrada) y con (b); intermedio = E_V10 + segmentador del campeon con (b); candidato = E_V10 + `c_saml` con (b). Diferencias candidato (b) - campeon (a) (la registrada), intermedio (b) - campeon (a) y candidato (b) - campeon (b), pareadas imagen a imagen, IC por pacientes.

No se ajusta nada: umbrales y Platt salen de la validacion como en `evaluar_seg`.

## 2. Resultados (todo validacion; tablas completas, con los subconjuntos de TOMPEI y las otras reglas, en `n8_tablas.md`)

### Imagenes con masa
| Base (imagenes con masa) | Sistema | Dice oficial (mayor puntuacion, por masa) | Por imagen, todas las que pasan [IC 95 %] | Por imagen, solo la mayor [IC 95 %] | Por imagen, sin falsas alarmas (diagnostico) [IC 95 %] |
|---|---|---|---|---|---|
| CBIS val (188) | campeon (a) | 0,690 | 0,520 [0,477; 0,562] | 0,602 [0,544; 0,655] | 0,680 [0,637; 0,721] |
| CBIS val (188) | campeon (b) | 0,690 | 0,520 [0,477; 0,562] | 0,602 [0,544; 0,655] | 0,680 [0,637; 0,721] |
| CBIS val (188) | intermedio (b) | 0,685 | 0,530 [0,487; 0,571] | 0,600 [0,542; 0,654] | 0,674 [0,628; 0,716] |
| CBIS val (188) | candidato (b) | 0,688 | 0,546 [0,502; 0,587] | 0,603 [0,545; 0,657] | 0,690 [0,645; 0,732] |
| TOMPEI val_ext (304) | campeon (a) | 0,624 | 0,573 [0,542; 0,604] | 0,487 [0,446; 0,529] | 0,652 [0,620; 0,683] |
| TOMPEI val_ext (304) | campeon (b) | 0,593 | 0,555 [0,520; 0,588] | 0,477 [0,436; 0,519] | 0,618 [0,583; 0,653] |
| TOMPEI val_ext (304) | intermedio (b) | 0,683 | 0,595 [0,565; 0,624] | 0,650 [0,615; 0,683] | 0,671 [0,642; 0,699] |
| TOMPEI val_ext (304) | candidato (b) | 0,713 | 0,649 [0,618; 0,679] | 0,677 [0,641; 0,712] | 0,731 [0,700; 0,759] |
| CDD-CESM val_ext (35) | campeon (a) | 0,556 | 0,569 [0,460; 0,661] | 0,466 [0,341; 0,584] | 0,609 [0,493; 0,706] |
| CDD-CESM val_ext (35) | campeon (b) | 0,556 | 0,589 [0,480; 0,682] | 0,466 [0,341; 0,584] | 0,638 [0,523; 0,734] |
| CDD-CESM val_ext (35) | intermedio (b) | 0,591 | 0,642 [0,532; 0,734] | 0,523 [0,392; 0,643] | 0,678 [0,567; 0,770] |
| CDD-CESM val_ext (35) | candidato (b) | 0,615 | 0,656 [0,538; 0,757] | 0,551 [0,413; 0,680] | 0,689 [0,571; 0,791] |
| INbreast val_ext [permiso en tramite] (32) | campeon (a) | 0,805 | 0,685 [0,587; 0,779] | 0,755 [0,634; 0,864] | 0,735 [0,642; 0,824] |
| INbreast val_ext [permiso en tramite] (32) | campeon (b) | 0,805 | 0,659 [0,553; 0,764] | 0,755 [0,634; 0,864] | 0,709 [0,601; 0,811] |
| INbreast val_ext [permiso en tramite] (32) | intermedio (b) | 0,819 | 0,649 [0,545; 0,753] | 0,820 [0,750; 0,882] | 0,692 [0,593; 0,790] |
| INbreast val_ext [permiso en tramite] (32) | candidato (b) | 0,840 | 0,765 [0,668; 0,855] | 0,841 [0,773; 0,899] | 0,826 [0,744; 0,897] |


El Dice oficial es por masa y recortado al cuadro (N6); las demas columnas son por imagen y contra la verdad terreno completa. IC 95 % por pacientes.

### Imagenes sin masa (TOMPEI separada en normales y otros hallazgos; en CDD-CESM e INbreast todas las imagenes sin masa son `normal` del indice)
| Base | Subconjunto (imagenes) | Sistema | Imagenes con al menos una deteccion [IC 95 %] | Detecciones por imagen [IC 95 %] | Area predicha, todas (% de la imagen) | Area predicha, solo la mayor (% de la imagen) |
|---|---|---|---|---|---|---|
| TOMPEI val_ext | todas (310) | campeon (a) | 83,2 % [79.0; 87.3] | 1,703 [1,554; 1,853] | 0,5298 | 0,2336 |
| TOMPEI val_ext | normal (197) | campeon (a) | 80,7 % [75.1; 85.8] | 1,538 [1,371; 1,716] | 0,4289 | 0,2171 |
| TOMPEI val_ext | otros_hallazgos (113) | campeon (a) | 87,6 % [81.4; 93.0] | 1,991 [1,726; 2,268] | 0,7056 | 0,2623 |
| TOMPEI val_ext | todas (310) | campeon (b) | 69,4 % [64.0; 74.6] | 1,203 [1,069; 1,338] | 0,3503 | 0,1940 |
| TOMPEI val_ext | normal (197) | campeon (b) | 63,5 % [56.9; 70.1] | 1,071 [0,924; 1,228] | 0,2819 | 0,1641 |
| TOMPEI val_ext | otros_hallazgos (113) | campeon (b) | 79,6 % [71.9; 86.7] | 1,434 [1,209; 1,673] | 0,4696 | 0,2460 |
| TOMPEI val_ext | todas (310) | intermedio (b) | 70,0 % [64.9; 74.8] | 1,274 [1,139; 1,411] | 0,8801 | 0,5458 |
| TOMPEI val_ext | normal (197) | intermedio (b) | 65,0 % [58.4; 71.6] | 1,061 [0,914; 1,218] | 0,5879 | 0,3416 |
| TOMPEI val_ext | otros_hallazgos (113) | intermedio (b) | 78,8 % [71.1; 85.8] | 1,646 [1,407; 1,885] | 1,3894 | 0,9017 |
| TOMPEI val_ext | todas (310) | candidato (b) | 70,0 % [64.9; 74.8] | 1,274 [1,139; 1,411] | 0,7579 | 0,5034 |
| TOMPEI val_ext | normal (197) | candidato (b) | 65,0 % [58.4; 71.6] | 1,061 [0,914; 1,218] | 0,5006 | 0,3169 |
| TOMPEI val_ext | otros_hallazgos (113) | candidato (b) | 78,8 % [71.1; 85.8] | 1,646 [1,407; 1,885] | 1,2065 | 0,8285 |
| CDD-CESM val_ext | todas (86) | campeon (a) | 50,0 % [38.9; 61.3] | 0,895 [0,639; 1,183] | 0,3216 | 0,2226 |
| CDD-CESM val_ext | todas (86) | campeon (b) | 61,6 % [50.0; 73.2] | 1,186 [0,891; 1,500] | 0,4393 | 0,2854 |
| CDD-CESM val_ext | todas (86) | intermedio (b) | 60,5 % [48.3; 72.4] | 1,244 [0,910; 1,618] | 0,6214 | 0,3123 |
| CDD-CESM val_ext | todas (86) | candidato (b) | 60,5 % [48.3; 72.4] | 1,244 [0,910; 1,618] | 0,4689 | 0,2617 |
| INbreast val_ext [permiso en tramite] | todas (90) | campeon (a) | 55,6 % [45.7; 65.1] | 0,933 [0,716; 1,156] | 0,2973 | 0,1967 |
| INbreast val_ext [permiso en tramite] | todas (90) | campeon (b) | 63,3 % [53.4; 72.8] | 1,167 [0,889; 1,450] | 0,3773 | 0,2175 |
| INbreast val_ext [permiso en tramite] | todas (90) | intermedio (b) | 57,8 % [44.6; 69.4] | 1,156 [0,803; 1,489] | 0,8250 | 0,5021 |
| INbreast val_ext [permiso en tramite] | todas (90) | candidato (b) | 57,8 % [44.6; 69.4] | 1,156 [0,803; 1,489] | 0,6000 | 0,3593 |

### Diferencias entre sistemas
| Base | Contraste | Dice por imagen, todas | Dice por imagen, solo la mayor | Dice por imagen, sin falsas alarmas | Sin masa: dif. de fraccion con deteccion | Sin masa: dif. de detecciones por imagen |
|---|---|---|---|---|---|---|
| CBIS val | candidato (b) - campeon (a) [registrada] | +0,026 [+0,000; +0,051] | +0,001 [-0,023; +0,026] | +0,010 [-0,010; +0,030] | sin imagenes sin masa | - |
| CBIS val | intermedio (b) - campeon (a) | +0,010 [-0,016; +0,036] | -0,002 [-0,026; +0,022] | -0,006 [-0,026; +0,014] | sin imagenes sin masa | - |
| CBIS val | candidato (b) - campeon (b) [igual regla] | +0,026 [+0,000; +0,051] | +0,001 [-0,023; +0,026] | +0,010 [-0,010; +0,030] | sin imagenes sin masa | - |
| TOMPEI val_ext | candidato (b) - campeon (a) [registrada] | +0,076 [+0,051; +0,100] | +0,190 [+0,154; +0,227] | +0,078 [+0,057; +0,101] | -0,132 [-0,186; -0,082] | -0,429 [-0,549; -0,311] |
| TOMPEI val_ext | intermedio (b) - campeon (a) | +0,022 [-0,003; +0,046] | +0,163 [+0,128; +0,198] | +0,019 [-0,002; +0,042] | -0,132 [-0,186; -0,082] | -0,429 [-0,549; -0,311] |
| TOMPEI val_ext | candidato (b) - campeon (b) [igual regla] | +0,094 [+0,067; +0,123] | +0,201 [+0,164; +0,238] | +0,112 [+0,086; +0,138] | +0,006 [-0,046; +0,058] | +0,071 [-0,044; +0,183] |
| CDD-CESM val_ext | candidato (b) - campeon (a) [registrada] | +0,087 [+0,047; +0,132] | +0,085 [+0,038; +0,147] | +0,080 [+0,043; +0,126] | +0,105 [-0,011; +0,222] | +0,349 [+0,134; +0,579] |
| CDD-CESM val_ext | intermedio (b) - campeon (a) | +0,074 [+0,030; +0,119] | +0,057 [+0,024; +0,103] | +0,069 [+0,032; +0,112] | +0,105 [-0,011; +0,222] | +0,349 [+0,134; +0,579] |
| CDD-CESM val_ext | candidato (b) - campeon (b) [igual regla] | +0,066 [+0,023; +0,113] | +0,085 [+0,038; +0,147] | +0,051 [+0,026; +0,075] | -0,012 [-0,115; +0,091] | +0,058 [-0,167; +0,294] |
| INbreast val_ext [permiso en tramite] | candidato (b) - campeon (a) [registrada] | +0,081 [+0,043; +0,124] | +0,086 [+0,014; +0,181] | +0,091 [+0,057; +0,125] | +0,022 [-0,100; +0,143] | +0,222 [-0,057; +0,509] |
| INbreast val_ext [permiso en tramite] | intermedio (b) - campeon (a) | -0,035 [-0,060; -0,009] | +0,065 [-0,001; +0,153] | -0,043 [-0,074; -0,013] | +0,022 [-0,100; +0,143] | +0,222 [-0,057; +0,509] |
| INbreast val_ext [permiso en tramite] | candidato (b) - campeon (b) [igual regla] | +0,106 [+0,058; +0,157] | +0,086 [+0,014; +0,181] | +0,117 [+0,069; +0,166] | -0,056 [-0,156; +0,050] | -0,011 [-0,233; +0,245] |


### Controles
| Base | Dif. max. de umbral | Dif. max. de sensibilidad | Ventanas comunes con N6 / ventanas | Identicas (campeon; c_saml) |
|---|---|---|---|---|
| CBIS val | 0.00e+00 | 0.00e+00 | 352 / 854 | 351; 347 |
| TOMPEI val_ext | 0.00e+00 | 0.00e+00 | 586 / 3186 | 576; 577 |
| CDD-CESM val_ext | 0.00e+00 | 0.00e+00 | 74 / 470 | 64; 64 |
| INbreast val_ext [permiso en tramite] | 0.00e+00 | 0.00e+00 | 62 / 359 | 56; 60 |

Los umbrales y la sensibilidad por masa reproducen `evaluar_seg.json` y `tabla.json` exactamente. Las ventanas que coinciden con las de N6 (misma imagen y caja) dan la misma prediccion salvo en 53 de 2.148 predicciones (6, 19, 20 y 8 por base y los dos segmentadores), por el no determinismo de la GPU en lotes distintos; el Dice entre ambas es >= 0,9998 en todas.

## 3. Lectura

1. **Las falsas alarmas pesan mucho en el Dice por imagen.** En CBIS val el candidato pasa de 0,688 (oficial, por masa) a 0,546 por imagen con todas las detecciones, y a 0,690 si se quitan las falsas alarmas (diagnostico): la diferencia entre 0,546 y 0,690 es el coste de las falsas alarmas a 1 FP/img (mismas masas halladas, mismos contornos). Con solo la detección de mayor puntuacion queda en 0,603: la mayor puntuacion de una imagen no siempre acierta la masa.
2. **El orden entre sistemas se mantiene o se refuerza con las falsas alarmas dentro.** Candidato (b) - campeon (a), Dice por imagen con todas las detecciones: CBIS +0,026 [+0,000; +0,051] (el oficial da -0,002), TOMPEI +0,076 [+0,051; +0,100], CDD-CESM +0,087 [+0,047; +0,132], INbreast +0,081 [+0,043; +0,124]. Las diferencias oficiales por masa (medias de la tabla del capitulo) son -0,002, +0,089, +0,059 y +0,035. Con solo la de mayor puntuacion: CBIS +0,001, TOMPEI +0,190, CDD-CESM +0,085, INbreast +0,086. En TOMPEI, CDD-CESM e INbreast el signo es el del oficial; en CBIS pasa de -0,002 a +0,026, con el IC rozando 0.
3. **Excepcion: intermedio - campeon (a) en INbreast** da -0,035 [-0,060; -0,009] con todas las detecciones (y -0,043 sin falsas alarmas), frente a +0,065 [-0,001; +0,153] con solo la de mayor puntuacion y +0,014 en el oficial (0,819 - 0,805); es el unico contraste con el signo cambiado, con 32 imagenes con masa. En CDD-CESM y TOMPEI el intermedio mejora o no se distingue.
4. **Imagenes sin masa.** A 1 FP/img entre el 50 % y el 83 % de las imagenes sin masa llevan al menos una deteccion (TOMPEI, regla (a) del campeon: 83,2 %; regla (b): 69,4 %; candidato y intermedio con (b): 70,0 %, que coinciden porque comparten detecciones; CDD-CESM 50-62 %; INbreast 56-63 %) y en media 0,9 a 1,7 detecciones por imagen. Candidato (b) - campeon (a) en TOMPEI: -0,132 [-0,186; -0,082] de fraccion con deteccion (efecto de la regla: con la misma regla (b), +0,006 [-0,046; +0,058]); en las demas bases la diferencia de fraccion no se distingue de 0. Las imagenes de `otros_hallazgos` tienen mas falsas alarmas que las normales (TOMPEI, campeon (b): 79,6 % frente a 63,5 %); este analisis no dice si esas detecciones caen sobre el hallazgo anotado.
5. **Area predicha.** Los sistemas con E_V10 predicen mas area en las imagenes sin masa que el campeon (TOMPEI, todas, candidato 0,76 % de la imagen frente a 0,53 % del campeon (a); en otros hallazgos +0,50 puntos porcentuales [+0,28; +0,73]); el candidato predice algo menos que el intermedio (0,76 % frente a 0,88 %).
6. **Campeon en TOMPEI con la mayor puntuacion:** 0,487 frente a 0,573 con todas; sus detecciones de mayor puntuacion por imagen aciertan la masa menos a menudo que las del intermedio/candidato (0,650 / 0,677); por eso la diferencia candidato - campeon con solo la de mayor puntuacion (+0,190) es mayor que con todas. No se ha investigado la causa (hipotesis: el orden de puntuaciones del campeon sin Platt en TOMPEI).

## 4. Limites

- Con CDD-CESM (35 imagenes con masa, 86 sin masa) e INbreast (32 y 90) los IC son anchos; INbreast: permiso en tramite.
- El Dice por imagen solo se calcula en imagenes con masa; las falsas alarmas en imagenes sin masa se informan aparte (fraccion, detecciones, area): no hay un escalar que combine ambas y no se propone uno. El area se expresa respecto a la imagen completa, no a la mama.
- Con 1 FP/img casi todas las imagenes con masa llevan alguna falsa alarma y el Dice por imagen depende de la regla de umbral: una falsa alarma del tamano de la masa baja el Dice de 1 a 2/3; el valor absoluto es un resultado de este punto de operacion, no una propiedad del segmentador. El "sin falsas alarmas" usa la anotacion.
- Las diferencias entre sistemas siguen sin incluir la variacion entre entrenamientos (una realizacion de cada sistema), como en los demas contrastes.
- Una imagen con varias masas pesa una vez; las predicciones solapadas se unen. Se usa la componente central de cada segmentacion, como el sistema.
- Candidato e intermedio comparten detecciones; las diferencias entre ellos vienen solo del segmentador.
