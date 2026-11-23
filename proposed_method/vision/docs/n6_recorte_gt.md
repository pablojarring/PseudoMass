# N6: efecto del recorte de la verdad terreno en el Dice (solo validación)

Resuelve el `[CÁLCULO PENDIENTE]` de `docs/capitulo_metodos.md` §3.3. Script `scripts/n6_recorte_gt.py`, prueba `tests/test_n6_recorte_gt.py`, salidas en
`outputs/experiments/exp069_n6_recorte_gt/` (`n6.json`, `n6_tablas.md` con todas las filas, predicciones binarias en `ventanas_*.npz`, medidas por ventana en `medidas_*.npz`).
Solo CBIS `val` y `val_ext` de TOMPEI, CDD-CESM e INbreast [permiso en trámite]. No se tocó el sistema congelado ni ninguna partición de prueba.

## Qué se mide

La cascada recorta una ventana de 3 veces el lado mayor de la caja, la lleva a 768 px y la red ve los 512 px centrales (2 veces el lado de la caja). El Dice oficial se
calcula dentro de ese cuadro, con la verdad terreno = unión de las máscaras de la imagen **recortada al cuadro**. Para la masa emparejada con la detección de mayor puntuación
(la de `evaluar_seg.dice_top`) se toma la predicción oficial (componente central de `prob > 0,5`), se **pega de vuelta en coordenadas de la imagen original** (vecino más cercano, misma
geometría que `cortar_ventanas`; fuera del cuadro vale 0) y se compara con: (a) la máscara anotada **completa de esa masa**, (b) la **unión** de máscaras de la imagen sin recortar. Como
control, las mismas máscaras recortadas al cuadro en el mismo pegado. «Masa» = una máscara de lesión en CBIS, una componente conexa de la unión en las otras bases (como se definieron sus cajas;
la caja reconstruida coincide con la del índice en las 1.074 ventanas distintas). Masa no hallada = 0 en todas las variantes. IC 95 % por bootstrap de pacientes (10.000 réplicas, mismo cálculo que
`r1_contrastes.contraste`).

Se pega en la resolución original y no en la caché de 1.536 px porque la ventana se recortó de la imagen original (en la caché la ventana se submuestrearía 2-3 veces). El pegado en sí
introduce ruido de remuestreo pequeño: el Dice «unión recortada» pegado difiere del oficial en 0,000 a +0,001 de media (valor absoluto medio 0,002 en halladas; tabla de control en `n6_tablas.md`).
Por eso el efecto del recorte se mide también como **recorte puro** = Dice con la masa completa menos Dice con la misma masa recortada, ambos en el mismo pegado (sin ruido de remuestreo
ni mezcla con otras lesiones).

## Reproducción de la cifra oficial

Los 24 Dice de mayor puntuación (3 sistemas × 2 reglas × 4 bases) coinciden con `tabla.json` (exp057 y exp059) con diferencia máxima de la media **4,5·10⁻⁶**; por masa, máx. 1,5·10⁻⁴;
los umbrales son idénticos (diferencia 0). Campeón = detecciones y segmentador del campeón; intermedio = E_V10 + segmentador del campeón; candidato = E_V10 + `c_saml`.

## Resultado (cada sistema con su regla registrada: campeón `cbis`, intermedio y candidato `propio`)

| Base | Sistema | Oficial (recortado) | Sin recortar, masa | Sin recortar, unión | Dif. masa − oficial [IC 95 %] | Dif. unión − oficial [IC 95 %] | Recorte puro [IC 95 %] | Halladas con > 5 % fuera |
|---|---|---|---|---|---|---|---|---|
| CBIS val | campeón | 0,690 | 0,693 | 0,653 | +0,002 [−0,002; +0,009] | −0,038 [−0,067; −0,012] | −0,001 [−0,003; −0,000] | 1/176 (0,6 %) |
| CBIS val | intermedio | 0,685 | 0,687 | 0,648 | +0,002 [−0,003; +0,009] | −0,037 [−0,066; −0,012] | −0,002 [−0,004; −0,000] | 4/176 (2,3 %) |
| CBIS val | candidato | 0,688 | 0,690 | 0,652 | +0,002 [−0,003; +0,009] | −0,037 [−0,065; −0,012] | −0,002 [−0,004; −0,000] | 4/176 (2,3 %) |
| TOMPEI val_ext | campeón | 0,624 | 0,601 | 0,582 | −0,023 [−0,032; −0,013] | −0,041 [−0,055; −0,028] | −0,027 [−0,036; −0,020] | 56/280 (20,0 %) |
| TOMPEI val_ext | intermedio | 0,683 | 0,677 | 0,656 | −0,007 [−0,015; +0,001] | −0,027 [−0,039; −0,015] | −0,013 [−0,019; −0,007] | 26/290 (9,0 %) |
| TOMPEI val_ext | candidato | 0,713 | 0,706 | 0,684 | −0,007 [−0,016; +0,002] | −0,028 [−0,041; −0,017] | −0,013 [−0,020; −0,008] | 26/290 (9,0 %) |
| CDD-CESM val_ext | campeón | 0,556 | 0,466 | 0,415 | −0,090 [−0,144; −0,034] | −0,141 [−0,228; −0,059] | −0,065 [−0,113; −0,021] | 14/37 (37,8 %) |
| CDD-CESM val_ext | intermedio | 0,591 | 0,518 | 0,463 | −0,073 [−0,126; −0,026] | −0,128 [−0,217; −0,050] | −0,049 [−0,088; −0,017] | 12/37 (32,4 %) |
| CDD-CESM val_ext | candidato | 0,615 | 0,539 | 0,484 | −0,076 [−0,128; −0,029] | −0,131 [−0,224; −0,051] | −0,055 [−0,097; −0,019] | 12/37 (32,4 %) |
| INbreast val_ext [permiso en trámite] | campeón | 0,805 | 0,804 | 0,804 | −0,000 [−0,003; +0,001] | −0,000 [−0,003; +0,001] | −0,001 [−0,003; +0,000] | 1/31 (3,2 %) |
| INbreast val_ext [permiso en trámite] | intermedio | 0,819 | 0,820 | 0,820 | +0,001 [+0,001; +0,002] | +0,001 [+0,001; +0,002] | +0,000 | 0/31 (0,0 %) |
| INbreast val_ext [permiso en trámite] | candidato | 0,840 | 0,841 | 0,841 | +0,001 [+0,001; +0,002] | +0,001 [+0,001; +0,002] | +0,000 | 0/31 (0,0 %) |

«Halladas con > 5 % fuera»: masas halladas cuya máscara tiene más del 5 % de sus píxeles fuera del cuadro de 512 px (denominador = masas halladas con la regla del sistema).

**Lectura.** (1) El recorte favorece el Dice oficial de forma apreciable solo en las bases externas con cajas pequeñas respecto a la masa: −0,013 a −0,027 en TOMPEI (las detecciones del campeón quedan más recortadas y pierde el doble
que E_V10) y −0,05 a −0,065 en CDD-CESM; es casi nulo en CBIS (−0,001 a −0,002) e INbreast (≈ 0). (2) La columna «masa − oficial» no es el recorte puro: el oficial usa la
unión recortada, que incluye otras lesiones dentro del cuadro (quitarlas sube el Dice en CBIS y TOMPEI, +0,003 a +0,009, y lo baja en CDD-CESM, −0,02, donde la predicción abarca componentes vecinas); el recorte puro es la columna
siguiente. (3) La columna «unión sin recortar» penaliza además las lesiones lejanas del cuadro que la red no puede segmentar; es una cota inferior extrema, no una medida del recorte, y por eso baja también en CBIS.
(4) Entre las masas halladas con > 5 % fuera, el Dice oficial es ≈ 0,5 y sin recortar ≈ 0,34-0,36 (TOMPEI), 0,18-0,24 (CDD-CESM) y 0,24-0,30 (CBIS, 1-4 masas).

## ¿Cambia la diferencia candidato − campeón?

| Base | Contraste | Oficial [IC 95 %] | Sin recortar, masa [IC 95 %] | Sin recortar, unión [IC 95 %] | Cambio por el recorte puro [IC 95 %] |
|---|---|---|---|---|---|
| CBIS val | candidato(propio) − campeón(cbis) | −0,002 [−0,020; +0,016] | −0,003 [−0,021; +0,015] | −0,001 [−0,018; +0,016] | −0,001 [−0,002; −0,000] |
| TOMPEI val_ext | idem | +0,089 [+0,065; +0,113] | +0,105 [+0,079; +0,130] | +0,102 [+0,077; +0,126] | +0,014 [+0,008; +0,021] |
| CDD-CESM val_ext | idem | +0,059 [+0,029; +0,095] | +0,073 [+0,035; +0,115] | +0,069 [+0,034; +0,109] | +0,010 [−0,008; +0,035] |
| INbreast val_ext [permiso en trámite] | idem | +0,035 [+0,009; +0,069] | +0,037 [+0,009; +0,073] | +0,037 [+0,009; +0,073] | +0,001 [+0,000; +0,003] |

El recorte **no infla la mejora del candidato: la reduce**. Sin recortar, la ventaja del candidato sobre el campeón crece (TOMPEI +0,089 → +0,105; CDD-CESM +0,059 → +0,073; el signo y la significación
no cambian en ninguna base) porque las detecciones del campeón quedan más recortadas (20 % de las halladas con > 5 % fuera frente a 9 % en TOMPEI) y el recorte las favorece más. En CBIS el contraste sigue siendo nulo (−0,002 → −0,003).
Con la misma regla en ambos sistemas el resultado es el mismo (TOMPEI `propio`: +0,120 → +0,133; `cbis`: +0,117 → +0,133; todas las filas en `n6_tablas.md`). La parte del segmentador (candidato − intermedio) casi no cambia
(TOMPEI +0,029 → +0,029); lo que cambia es la parte del detector (intermedio − campeón, TOMPEI +0,059 → +0,075).

## Límites

- Pegado en resolución original por vecino más cercano: ruido de ±0,002 por masa y sesgo medio de hasta +0,001 (INbreast); por eso se da el recorte puro en el mismo pegado.
- «Masa» en las bases externas es la componente conexa de la unión (como las cajas); dos lesiones tocándose cuentan como una.
- Solo la detección de mayor puntuación de cada masa y solo masas halladas con el umbral de cada regla; no se re-evaluó el Dice «mejor detección» ni el Dice de las halladas.
- CDD-CESM (42 masas, 22 pacientes) e INbreast (32 masas, 15 pacientes) son pequeñas: los IC son anchos. INbreast con permiso en trámite.
- Es un análisis de robustez: no cambia el sistema, el umbral ni la cifra oficial de la tabla, que sigue siendo la recortada.
