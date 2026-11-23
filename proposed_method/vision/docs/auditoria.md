# Auditoría adversarial de las cifras de la cascada

Fecha: 12/11/2026. Código: `src/massfeat/autonomo/auditoria.py`. Salidas: `outputs/experiments/exp030_auditoria/`.
Todo en validación (CBIS `val`: 188 imágenes, 202 masas, 104 pacientes; TOMPEI-CMMD `val_ext`: 614 imágenes,
320 masas, 300 pacientes con masa). IC 95 % remuestreando pacientes. La prueba no se leyó.

## 1. Qué ayudas tiene la métrica oficial y cuánto valen

La métrica oficial (`cascada_val`) da a cada masa el Dice de la **mejor** de las detecciones que la aciertan, y
cuenta como acierto que el **centro** de la caja caiga dentro de la masa.

| Variante | CBIS val: Dice todas | TOMPEI val_ext: Dice todas |
|---|---|---|
| Oficial (centro dentro, mejor detección) | 0,703 [0,660; 0,741] | 0,670 [0,636; 0,704] |
| Detección de **mayor puntuación** en vez de la mejor | 0,690 (−0,013 [−0,021; −0,005]) | 0,624 (−0,046 [−0,059; −0,034]) |
| Acierto con IoU ≥ 0,5, mismo umbral | 0,652 | 0,556 |
| Acierto con IoU ≥ 0,5, umbral re-fijado a 1 FP/img | 0,628 | 0,482 |
| Umbral a 1 FP/img contando **todas** las imágenes de TOMPEI | — | 0,623 (mayor puntuación: 0,593) |
| Dice por imagen, unión de todas las máscaras aceptadas (con falsas alarmas), imágenes con masa | 0,520 [0,478; 0,563] | 0,573 [0,540; 0,605] |
| Caja anotada (solo segmentador) | 0,841 [0,825; 0,856] | 0,780 [0,763; 0,797] |

Sensibilidad: CBIS 87,1 % (centro) → 78,7 % (IoU ≥ 0,5); TOMPEI 87,5 % → 67,8 %.

**Conclusiones.**
1. "Mejor detección" elige mirando la máscara anotada: es un oráculo parcial. No es desplegable. Vale 0,013 en
   CBIS y 0,046 en TOMPEI (147 de 320 masas tienen más de una detección aceptada). **La tesis debe reportar la
   variante de mayor puntuación como cifra principal** y la oficial como cota, o fusionar los duplicados.
2. En TOMPEI el umbral de CBIS da 1,38 FP/img, no 1,0. A 1 FP/img real la sensibilidad baja a 82,2 % y el Dice a 0,623.
3. El criterio "centro dentro" es laxo: en TOMPEI un tercio de los aciertos tiene IoU < 0,5. Las cajas que
   aciertan son **pequeñas** en digital: cociente de áreas caja/masa mediana 0,68 y p10 0,19 (CBIS: 0,92 y 0,56).
   Es un error del detector con efecto directo en el segmentador, cuya ventana depende del tamaño de la caja.
4. La cifra comparable con trabajos que reportan Dice por imagen sobre la máscara completa (con falsas alarmas)
   es bastante menor: 0,52 en CBIS. Hay que decir siempre qué Dice se compara con qué.

## 2. Comprobaciones que salieron bien

- Regla del umbral: 189 falsas alarmas aceptadas para 188 permitidas (un empate); sin efecto en la sensibilidad.
- Ninguna detección acierta dos masas a la vez.
- Fugas por paciente (`fugas`): 0 pacientes en más de un rol en el índice de detección de CBIS (1.043 train / 188
  val / 361 test), 0 en la partición de parches del segmentador (1.116 / 202 / 378), 0 pacientes con rol distinto
  entre ambas particiones, y 0 entre `val_ext` (614 imágenes) y `test_ext` (1.452) de TOMPEI.
- Platt y cajas del campeón se reproducen desde los miembros (diferencia máxima 0,66 px).

## 3. Optimismo por ajustar y medir en las mismas 188 imágenes (validación cruzada anidada)

`auditoria anidada` (5 repeticiones × 5 pliegues por paciente): lo que se ajusta en validación se ajusta en 4 pliegues
y el Dice se mide en el reservado. "Optimismo" = en muestra − reservado (positivo = la cifra oficial estaba inflada).

| Qué se ajusta fuera del pliegue | Dice todas (reservado) | Optimismo [IC 95 %] | Sensibilidad | FP/img en el reservado (mín-máx) |
|---|---|---|---|---|
| `en_muestra` | 0,7029 | +0,0000 [+0,0000; +0,0000] | 0,871 | 1,01 (0,59-1,37) |
| `platt_umbral` | 0,7037 | -0,0008 [-0,0017; -0,0001] | 0,871 | 1,01 (0,54-1,54) |
| `solo_umbral` | 0,7033 | -0,0004 [-0,0010; +0,0000] | 0,871 | 1,02 (0,55-1,54) |

**Conclusión.** Ajustar Platt y el umbral en las mismas 188 imágenes en que se mide no infla el Dice (diferencia
menor de 0,001). Lo que sí varía es el punto de operación: con el umbral fijado fuera, los FP/img del pliegue
reservado van de 0,5 a 1,5, es decir, "1 FP/img" es una media, no una garantía. No se repitió aquí la selección de
miembros y pesos de WBF (`--seleccion`); T1 ya midió ese optimismo en 0,032 de sensibilidad (exp025).

## 4. Pendiente

- Emparejamiento DICOM-polígono de TOMPEI: revisión visual de superposiciones (`tompei_cmmd.superposiciones`).
