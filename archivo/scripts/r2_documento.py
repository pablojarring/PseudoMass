"""R2: genera `docs/r2_dice_iou_tabla2.md` a partir de `r2.json`, `r2_calculo.json` y `tabla2.md` de exp063 (tras `r2_dice_iou resumir` y `r2_tabla2.py`).

    PYTHONPATH=src python scripts/r2_documento.py
"""
import json
from massfeat.autonomo import r2_dice_iou as R
E = "/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp063_r2_dice_iou"
calc = {s: {r: json.load(open(f"{E}/{s}_{r}/r2_calculo.json")) for r in ("cbis", "propio")} for s in ("campeon", "ev10")}
rows = []
for base, key in (("cbis", "cbis_val"), ("tompei", "tompei_val_ext"), ("cesm", "cesm_val_ext")):
    for sis, nom in (("campeon", "campeón"), ("ev10", "candidato")):
        for regla in ("cbis", "propio"):
            c = calc[sis][regla][key]
            rows.append(f"| {R.ETQ[base]} | {nom} | ({'a' if regla == 'cbis' else 'b'}) | {c['n_masas']} | {c['n_golpes']} | {R.fmt(c['media_centro'])} | {c['max_abs_dif_vs_exp057_centro']:.1e} |")
repro = "\n".join(rows)
res = json.load(open(f"{E}/r2.json"))
t2 = open(f"{E}/tabla2.md").read().strip()
bb = R.tabla_principal(res, "igual_b")
cota = R.tabla_principal(res, "igual_b", modos=("entre_0.1", "entre_0.5"))
tom_a = R.tabla_principal(res, "igual_a", bases=["tompei"])
tom_reg = R.tabla_principal(res, "registrada", bases=["tompei"])
doc = f"""# R2: Dice de cascada con acierto por IoU ≥ 0,1 y ≥ 0,5, y Tabla 2 con IC por paciente en todas las celdas (solo validación)

Cierra dos marcadores de `docs/capitulo_resultados.md`: (A) §2.3, «Dice de cascada con acierto por IoU ≥ 0,1 y por IoU ≥ 0,5», y (B) Tabla 2 (§3.2), «IC por paciente en todas las celdas… y un símbolo para el tipo de IC».
**Descriptivo: no elige nada** ni cambia el candidato (E_V10 + `c_saml`) ni el protocolo. Solo `role == "val"` de CBIS y `val_ext` de las externas (`roles.activar("val")`); no se calcula nada sobre la prueba ni sobre VinDr `test`.

Código: `src/massfeat/autonomo/r2_dice_iou.py` (A; prueba `tests/test_r2_dice_iou.py`), `scripts/r2_dice_iou.sh` (orden de ejecución en GPU) y `scripts/r2_tabla2.py` (B); este documento lo genera `scripts/r2_documento.py` a partir de `r2.json`, `r2_calculo.json` y `tabla2.md`.
Salidas (todas en `/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp063_r2_dice_iou/`): `r2.json` y `r2_tablas.md` (todas las cifras de A, con las tres combinaciones de regla), `<sistema>_<regla>/r2_golpes_<base>.npz` (por detección: masa, puntuación, IoU de caja y Dice) y `<sistema>_<regla>/r2_calculo.json` (comprobación), `inbreast/` (misma estructura, solo INbreast), `tabla2.md` y `tabla2.json` (B).

## A. Dice de cascada con acierto por IoU

### A.1 Definición

El Dice de cascada vigente segmenta, por masa, la detección de mayor puntuación entre las que aciertan **por centro** (`evaluar_seg.dice_top`) y cuenta 0 si ninguna acierta. Aquí se **mantiene esa misma detección**
(no se mira la anotación para elegirla) y se añade el castigo geométrico: si su IoU de caja con la caja anotada es menor que t, **la masa cuenta 0**. Se calcula con t = 0,1 (convención de Garrucho) y t = 0,5.
Es la lectura desplegable: la caja que el sistema entrega a SAM/segmentador es la de mayor puntuación y se exige que esté bien localizada. Umbral de 1 FP/img, regla (b) (el de cada base) salvo que se indique; segmentador del campeón para el campeón y `c_saml` para el candidato; ventana de 3 veces la caja detectada; las falsas alarmas no se penalizan (igual que antes).

**Cota (aparte).** «Mayor puntuación entre las detecciones de centro que además tienen IoU ≥ t»: es la lectura «acierto por IoU» de la FROC, pero **elige la detección mirando la anotación**, igual que el criterio de centro actual elige entre las que aciertan; se da solo como cota superior del estricto. Solo se consideran detecciones de centro (las que el sistema ya segmenta); una detección con IoU ≥ t cuyo centro cae fuera de la caja anotada no se segmenta.

IC 95 % por **bootstrap de pacientes** (10.000 réplicas, semilla 0, percentil 2,5–97,5; se remuestrean pacientes con todas sus masas). La diferencia candidato − campeón es **pareada por masa** y por paciente (media de las medias por paciente), con el mismo remuestreo. Las series van en el mismo orden de masas que `exp057_prueba_unica_saml/val/*/dice_por_masa_*.npz`.

### A.2 ¿Bastaba lo que había en disco?

No del todo. Los `.npz` guardan el Dice por masa de la detección de mayor puntuación (`cascada_top__*`), pero **no** la caja ni el IoU de esa detección; hacía falta rehacer las detecciones (el reajuste de cajas de E_V10 usa el segmentador del campeón) y segmentarlas. Se reejecutó la cascada (CBIS, TOMPEI, CDD-CESM, INbreast; campeón y E_V10 + `c_saml`; reglas (a) y (b)) **en GPU**, con las mismas detecciones y umbrales: unos 10 minutos, sesión tmux `r2a`, GPU 1 (campeón) y GPU 0 (E_V10).
No se entrena ni se ajusta nada. El código comprueba, para cada base, regla y sistema, que su Dice con el criterio de centro es **idéntico** (diferencia absoluta máxima 0) al `cascada_top__*` de `exp057_prueba_unica_saml/val` (INbreast: `exp059_inbreast/val`).

### A.3 Reproducción de las cifras por criterio de centro (comprobación de plausibilidad)

Dice con criterio de centro, recalculado aquí frente al `cascada_top` guardado de exp057 (INbreast, regla (a) y (b): 0,805 y 0,840, diferencia 0 también).

| Base | Sistema | Regla | Masas | Detecciones segmentadas | Dice (centro) | Máx. dif. abs. frente a exp057 |
|---|---|---|---|---|---|---|
{repro}

Coinciden con las cifras conocidas: CBIS 0,690 / 0,688; TOMPEI 0,624 (campeón, regla (a)) / 0,713 (candidato, regla (b)), 0,593 con la regla (b) del campeón; CDD-CESM 0,556 / 0,615. La diferencia por masa con el criterio de centro reproduce también `docs/r1_contrastes.md` §1 (−0,002 [−0,020; +0,016]; +0,120 [+0,094; +0,147]; +0,059 [+0,029; +0,095]).

### A.4 Resultado principal (regla (b) en ambos sistemas)

{bb}

(La última columna es la fracción de masas cuya detección de mayor puntuación de centro cumple el criterio; con el criterio de centro es la sensibilidad de la cascada al umbral. INbreast: [INbreast: permiso en trámite].)

Lectura descriptiva:

- **Con acierto por IoU el Dice baja en todas las bases, y más en las externas**, porque la detección de mayor puntuación dentro de la caja anotada a menudo la cubre poco. Campeón → candidato por masa, TOMPEI: centro 0,593 → 0,713; IoU ≥ 0,1 0,579 → 0,704; IoU ≥ 0,5 0,423 → 0,587. CDD-CESM: 0,556 → 0,615; 0,460 → 0,531; 0,342 → 0,405. CBIS: 0,690 → 0,688; 0,690 → 0,688; 0,615 → 0,613 (sin pérdida ni ganancia; en CBIS, con IoU ≥ 0,1, todas las masas halladas por centro ya lo cumplen).
- **La ventaja del candidato sobre el campeón se mantiene o crece al endurecer el criterio** en TOMPEI (+0,120 → +0,125 → +0,164) y en CDD-CESM (+0,059 → +0,071 → +0,063), con IC por encima de 0; en CBIS sigue sin diferencia (−0,002; −0,002; −0,001), IC que incluye 0. INbreast: +0,035 [+0,009; +0,069] con centro e IoU ≥ 0,1 (igual: todas las masas halladas por centro cumplen IoU ≥ 0,1) y +0,013 [−0,090; +0,106] con IoU ≥ 0,5 (32 masas; no concluyente).
- La ventaja no depende de que la caja se elija con la anotación: con la cota (A.5) la diferencia es parecida (TOMPEI +0,121 con IoU ≥ 0,1 y +0,170 con IoU ≥ 0,5; CDD-CESM +0,073 y +0,106). En TOMPEI, con IoU ≥ 0,5, la detección de mayor puntuación del candidato cumple el criterio en el 69,1 % de las masas frente al 51,6 % del campeón (regla (b)).
- CDD-CESM tiene solo 42 masas y 22 pacientes con masa: los IC son anchos y las cifras con IoU ≥ 0,1 y 0,5 se apoyan en pocas masas.

### A.5 Cota: elegir con la anotación entre las de IoU ≥ t (regla (b))

{cota}

### A.6 TOMPEI con las otras combinaciones de regla

En TOMPEI el campeón con la regla (a) (umbral de CBIS val trasladado) trabaja a 1,38 FP/img y E_V10 a 1,85 (Tabla 1 y PP §8); el registrado antes de ver nada compara el campeón con (a) frente al candidato con (b). CBIS y CDD-CESM no cambian (las reglas (a) y (b) dan el mismo Dice en CBIS y en CDD-CESM).

Registrada (campeón (a), candidato (b)):

{tom_reg}

Regla (a) en ambos:

{tom_a}

## B. Tabla 2 con IC 95 % por paciente en todas las celdas

Origen de cada celda: `exp057_prueba_unica_saml/val/tabla.json`, `bases.<base>.detector.<sistema>.froc_ic` (valor e IC 95 % por bootstrap de pacientes, 2.000 réplicas; son las cifras de `docs/resultados_tesis.md` §2c). Se **comprobó** (`scripts/r2_tabla2.py`) que los valores puntuales de las 6 filas × 8 columnas coinciden con la Tabla 2 vigente del capítulo. El mAP50-95 es una media sobre umbrales de IoU y no tiene IC en `tabla.json`: va sin IC (no se calculó). No hay cifras nuevas: solo se añaden los IC que faltaban.

**Tabla 2 (propuesta, sustituye a la actual).** Sensibilidad por criterio de centro a 0,25 / 1 / 4 FP/img; con IoU ≥ 0,5 a 1 / 4 FP/img; TPR a 0,75 FP/img con IoU ≥ 0,1 (convención de Garrucho) y área bajo la FROC en [0, 1] con IoU ≥ 0,1; mAP50-95. Validación. Cada celda: valor [IC 95 % †]. Se conserva el formato en negrita del capítulo en la fila TOMPEI E_V10.

{t2}

**† IC 95 % por paciente** (bootstrap percentil que remuestrea pacientes, con todas sus imágenes y masas; 2.000 réplicas en esta tabla).

### B.1 Nota de rotulado de los tipos de IC (propuesta para todas las tablas)

Tres tipos de IC conviven en el capítulo; para que no se confundan, un símbolo junto al título de columna o a la celda y una frase en el pie de cada tabla:

| Símbolo | Tipo de IC 95 % | Qué recoge | Dónde aparece |
|---|---|---|---|
| † | por paciente | bootstrap percentil 2,5–97,5 que remuestrea pacientes (pacientes con todas sus masas/imágenes) con el detector o segmentador ya entrenado; **no** incluye la variación entre entrenamientos | Tabla 1, Tabla 2, Tabla 5, segundo bloque de la Tabla 3 (Dice de cascada), tablas de §3.5, contrastes pareados (R1/R2) |
| ‡ | por paciente × semilla | remuestrea pacientes **y** semillas/entrenamientos: incluye la varianza entre semillas | Tabla 4 (efectos de entrenamiento del segmentador) |
| § | t de Student | IC t sobre la media de n unidades independientes (detectores, semillas o pacientes), n − 1 grados de libertad | IC t por paciente de `docs/r1_contrastes.md` §1 y t de semillas de `incertidumbre_semillas.py`; la fila «Otra familia» de la Tabla 3 (IC sobre los 4 detectores) debe llevar el símbolo del tipo que sea (no verificado aquí) |

Pie sugerido: «† IC 95 % por paciente (bootstrap de pacientes, B réplicas); no incluye la varianza entre entrenamientos. ‡ IC 95 % por paciente × semilla (incluye la varianza entre semillas). § IC 95 % t de Student sobre n unidades.»
Las tablas con varios tipos (Tabla 3: sobre detectores, por paciente y «otra familia») deben marcar cada bloque con su símbolo; el IC «por bootstrap sobre detectores» del primer bloque de la Tabla 3 es un cuarto tipo (remuestrea detectores ya entrenados): si se quiere mantener, `‖` con su definición, o rotularlo § si se sustituye por el t sobre detectores. B (número de réplicas) debe ir en el pie: 2.000 en el FROC de las tablas de detección, 5.000 en las diferencias de §3.1/§3.4 y 10.000 en R1 y R2.

## C. Qué falta o no se hizo

- El mAP50-95 de la Tabla 2 sigue sin IC.
- A.4 usa solo detecciones de centro; no se segmentan detecciones con IoU ≥ t y centro fuera de la caja anotada (el sistema actual no las segmenta).
- Las cifras de A.4 son de validación; no se ha tocado `test` ni `test_ext`.
"""
open("/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo/docs/r2_dice_iou_tabla2.md", "w").write(doc)
