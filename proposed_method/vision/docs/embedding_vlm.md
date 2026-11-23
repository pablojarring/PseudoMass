# Qué debería recibir el modelo de lenguaje

Propuesta de trabajo (20/10/2026). Cada afirmación de este documento es una
**hipótesis con su experimento asociado**; las que ya tienen resultado lo dicen
y las que no, no se citan en la tesis hasta tenerlo.

## El problema, con los números que ya tenemos

En un VLM tipo LLaVA o BLIP-2, la imagen llega al modelo de lenguaje como un
vector (o unos pocos tokens) a través de una proyección. **Lo que ese vector no
conserve, el informe no lo puede decir**, por bien escrito que esté.

Las sondas lineales de exp001 y exp002 miden justo eso, y el resultado de
partida es malo:

| Representación (máscara anotada) | Forma (azar 0,25) | Margen (azar 0,20) |
|---|---|---|
| Descriptores explícitos, 40-d | 0,31-0,32 | 0,33 |
| ResNet-50 ImageNet, 2048-d | 0,33 | 0,32 |
| Embedding del segmentador, 768-d | 0,39-0,42 | 0,37-0,42 |

Un informe BI-RADS que diga la forma y el margen con un 30-40 % de exactitud
balanceada no es un informe útil. La cifra de segmentación (Dice 0,83) no es el
cuello de botella: el embedding sí.

## Resultado de exp006 (20/10/2026): las cuatro familias

Validación cruzada 5×5 agrupada por paciente, máscara anotada, sonda lineal
idéntica; exactitud balanceada media (percentiles 2,5-97,5 de los 25 pliegues):

| Representación | Dim. | Forma (0,25) | Margen (0,20) | Malignidad (0,50) |
|---|---|---|---|---|
| **DINOv2 ViT-B/14, promedio en máscara** | 768 | **0,436** [0,39-0,49] | **0,467** [0,41-0,52] | **0,766** |
| Explícitos + DINOv2 | 808 | 0,434 | 0,467 | 0,768 |
| DINOv2, token CLS | 768 | 0,395 | 0,439 | 0,741 |
| Mammo-CLIP B5, ventana entera | 2048 | 0,381 | 0,371 | 0,697 |
| Mammo-CLIP B5, promedio en máscara | 2048 | 0,378 | 0,394 | 0,699 |
| Mammo-CLIP B2, promedio en máscara | 1408 | 0,354 | 0,386 | 0,707 |
| ResNet-50 ImageNet | 2048 | 0,330 | 0,316 | 0,632 |
| Explícitos | 40 | 0,322 | 0,331 | 0,631 |

Lectura:

- **DINOv2 con promedio dentro de la máscara es la mejor representación
  congelada** en los tres objetivos, con intervalos de la diferencia por encima
  de cero frente a todas las demás (salvo su combinación con explícitos).
- **Promedio en la máscara > token CLS** (forma +0,041, intervalo [0,002 ;
  0,106]): decisión de agrupamiento fijada para DINOv2.
- **Mammo-CLIP no gana**, contra lo esperado. Hipótesis sin comprobar: se
  preentrenó con mamografías completas a 1520×912 y aquí recibe recortes de
  448 px de una masa, que es otra escala; no vio CBIS-DDSM.
- Los descriptores explícitos no añaden nada a DINOv2 (0,434 frente a 0,436).
- Los p-valores corregidos son todos pequeños porque los 25 pliegues comparten
  datos: se lee el intervalo de la diferencia, no el p.

Aun el mejor (0,44 en forma) está lejos de lo que un informe necesita: el
embedding congelado no basta, y por eso exp007 ataca cómo se agrupa y exp005
prueba entrenar el embedding con cabezas de forma y margen.

## Resultado de exp007 (20/10/2026): cómo agrupar el embedding de DINOv2

Mismo protocolo. Diferencia frente al promedio simple dentro de la máscara
(intervalo de los 25 pliegues):

| Variante | Dim. | Forma | Margen | Malignidad |
|---|---|---|---|---|
| Promedio en máscara (referencia) | 768 | 0,436 | 0,467 | 0,766 |
| Solo banda del contorno | 768 | −0,009 [−0,07 ; +0,03] | +0,002 | +0,004 |
| Máscara + banda | 1536 | −0,004 | −0,005 | −0,003 |
| Máscara + banda + 8 sectores | 7680 | −0,018 | **−0,030** [−0,07 ; +0,01] | −0,009 |
| 4 capas (1/4…final), máscara | 3072 | +0,004 | +0,027 [−0,04 ; +0,07] | +0,015 |
| 4 capas, máscara + banda | 6144 | +0,005 | +0,027 | +0,030 [−0,02 ; +0,08] |
| Resolución 518 | 768 | −0,004 | +0,002 | +0,007 |
| ViT-S / ViT-L | 384 / 1024 | −0,006 / −0,002 | −0,007 / +0,007 | +0,006 / +0,012 |

**Resultado negativo, y es informativo:** con el codificador congelado y una
sonda lineal, ninguna forma de agrupar supera el promedio simple dentro de la
máscara por encima del ruido. La hipótesis de que la banda del contorno y los
sectores conservan más forma **no se confirma** en este régimen. Las capas
intermedias tienen una tendencia positiva en margen y malignidad, sin
significación. El tamaño del modelo no importa.

Dos matices antes de descartar los sectores para el VLM: (1) una sonda lineal
sobre 7.680 dimensiones con ~1.300 masas sobreajusta, y un proyector no lineal
entrenado podría aprovecharlos; (2) las etiquetas de forma y margen de CBIS-DDSM
tienen variabilidad entre lectores, que pone un techo desconocido a cualquier
representación.

**Consecuencia:** el techo del embedding congelado está en torno a 0,44 (forma)
y 0,47-0,49 (margen). Para subirlo hay que **entrenar** la representación con
supervisión de forma y margen (exp008), no rediseñar el agrupamiento.

## Resultado de exp008 (21/10/2026): entrenar la representación

Partición oficial; prueba con la máscara **predicha** por el segmentador (escenario
real); media ± desviación sobre 3 semillas:

| Variante | Forma (0,25) | Margen (0,20) | Malignidad | ECE forma tras calibrar |
|---|---|---|---|---|
| DINOv2 congelado + sonda lineal (base) | 0,433 | 0,472 | 0,743 | — |
| **DINOv2 congelado + cabezas entrenadas** | **0,465 ± 0,004** | **0,506 ± 0,011** | 0,769 | 0,068 |
| Ajuste completo del ViT | 0,470 ± 0,012 | 0,499 ± 0,022 | 0,755 | 0,060 |
| Últimos 4 bloques, sin cabeza de malignidad | 0,472 ± 0,033 | 0,477 ± 0,028 | — | 0,056 |
| Últimos 4 / últimos 8 bloques (1 semilla) | 0,445 / 0,466 | 0,471 / 0,534 | 0,751 / 0,768 | — |

Lectura:

- Entrenar cabezas sobre DINOv2 congelado sube **+0,03 en forma y margen** sobre
  la sonda lineal, de forma estable entre semillas (desviación 0,004-0,011). El
  intervalo de la propia prueba (±0,05) sigue siendo ancho.
- **Ajustar el codificador no añade nada** a las cabezas sobre el congelado y
  aumenta la variabilidad entre semillas. La validación (202 masas) sobrestima la
  prueba en 0,05-0,10 cuando se ajusta el codificador: sobreajuste a la selección.
- **La calibración por temperatura es imprescindible** cuando se ajusta el
  codificador: el ECE de forma pasa de ~0,2 a ~0,05.
- Usar la máscara predicha en lugar de la anotada no cuesta nada (forma 0,433
  frente a 0,436 en la base).
- Explicabilidad (oclusión sobre la clase predicha): la cabeza de margen se apoya
  en la masa (densidad 2,4-3,7 en el interior, 1,7-2,4 en la banda del contorno,
  0,6-0,8 fuera) y **no** se concentra en el contorno más que en el interior. El
  ajuste completo es el que menos mira fuera de la masa.

**Recomendación provisional para la capa 1 (hallazgos estructurados):** DINOv2
ViT-B/14 congelado, promedio de tokens dentro de la máscara predicha, cabezas
lineales de forma, margen y malignidad entrenadas y calibradas por temperatura.
Barato (4 min de entrenamiento), estable y con probabilidades fiables.

## Cómo se calcula hoy el embedding y qué se pierde

1. Se recorta una ventana de 512 px alrededor de la masa.
2. Una red (congelada o la del segmentador) produce mapas de activación.
3. Se promedian las activaciones de las dos últimas etapas **dentro de la
   máscara** (*masked average pooling*).

Tres pérdidas de información conocidas, cada una con su ablación:

- **El promedio borra la geometría.** Un promedio dentro de la máscara es
  invariante a cómo está distribuida la activación: una masa oval y una
  irregular con la misma textura dan el mismo vector. La forma vive en el
  contorno y el promedio la diluye. → ablación: agrupamiento solo en la banda
  del contorno, o tokens por sector angular (abajo).
- **Las etapas profundas tienen poca resolución.** A 1/32 una masa de 150 px
  ocupa 4×4 celdas: las espículas (margen) no sobreviven. → ablación: incluir
  etapas de 1/8 y 1/16.
- **Nadie le pidió a la red que conservara forma y margen.** Un segmentador
  aprende a separar masa de fondo, y una red ImageNet ni eso. → ablación:
  cabezas auxiliares de forma y margen (multitarea, exp005) y preentrenamiento
  en mamografía con informes (Mammo-CLIP, exp005 y exp006).

## Propuesta: una salida en dos capas

### Capa 1 · hallazgos estructurados (lo que el informe debe decir)

Un objeto con los descriptores del léxico BI-RADS, **con probabilidades
calibradas**, no solo la etiqueta:

```json
{
  "hallazgo": "masa",
  "forma":   {"irregular": 0.62, "oval": 0.21, "lobulada": 0.12, "redonda": 0.05},
  "margen":  {"espiculado": 0.48, "indistinto": 0.31, "circunscrito": 0.09, "...": 0.12},
  "tamano_mm": [14.2, 11.0],
  "localizacion": {"lado": "izquierda", "vista": "MLO", "cuadrante": "superoexterno"},
  "densidad_mamaria": "c",
  "confianza_segmentacion": 0.91
}
```

Por qué: el modelo de lenguaje no tiene que **inferir** la forma desde un
vector opaco, solo **redactarla**. Las probabilidades le permiten matizar
("probablemente irregular") y abstenerse cuando la incertidumbre es alta, que es
lo que haría un radiólogo. Es también lo único verificable slot a slot contra la
anotación.

Cómo se obtiene: cabezas de clasificación sobre el embedding de la masa
(multitarea en exp005), calibradas con *temperature scaling* en validación. El
tamaño en milímetros necesita `PixelSpacing`, que CBIS-DDSM no trae y VinDr y
SIME sí.

### Capa 2 · tokens visuales (lo que el texto no captura)

Además de la capa 1, K tokens visuales proyectados al espacio del LLM, para
matices que no están en el léxico cerrado:

- 1 token de interior: promedio dentro de la máscara (lo de hoy).
- 1 token de contorno: promedio en una banda de ±8 px alrededor del borde.
- 8 tokens de sector: el contorno partido en 8 sectores angulares, cada uno
  agrupado por separado. Conserva **dónde** hay espículas o lobulaciones.
- 1 token de contexto: la ventana entera (densidad del tejido alrededor).

Todos desde varias etapas (1/8, 1/16, 1/32), proyectados con un MLP o un
Q-Former pequeño. Son 11 tokens: barato frente a los 576 de un LLaVA genérico.

## Cómo se mide si funciona

1. **Sonda lineal por representación** (exp006): exactitud balanceada de forma,
   margen y malignidad en validación cruzada agrupada por paciente.
2. **Exactitud y calibración de las cabezas** (exp005, multitarea): exactitud
   balanceada y ECE en la prueba oficial, con máscara **predicha**.
3. **Fidelidad slot a slot del informe** (OE4, pendiente): con los hallazgos
   estructurados se genera un informe con plantilla fija y con el LLM; se extrae
   de cada texto forma, margen y BI-RADS y se compara con la anotación. Si el LLM
   empeora lo que dice la plantilla, el problema está en la redacción; si la
   plantilla ya falla, está en la representación.

## Estado de cada hipótesis

| Hipótesis | Experimento | Estado |
|---|---|---|
| El preentrenamiento en mamografía conserva más forma y margen que ImageNet | exp006 (congelado), exp005 r1b (ajustado) | Congelado: sí frente a ResNet-50 (+0,05 forma), pero DINOv2 natural gana a Mammo-CLIP. Ajustado: en curso |
| DINOv2: promedio en máscara > token CLS | exp006 | **Sí** (forma +0,041) |
| Las cabezas multitarea suben la sonda sin bajar el Dice | exp005 r1_multitask | En curso |
| Agrupar por banda de contorno y sectores conserva más forma que el promedio | exp007 | **No** con sonda lineal (sectores −0,03 en margen) |
| Capas intermedias conservan más margen | exp007 (DINOv2 multicapa) | Tendencia +0,027, no significativa |
| Ajustar el codificador con supervisión de forma y margen supera el techo congelado | exp008 | Cabezas: +0,03 estable. Ajustar el ViT: nada más |
| Hallazgos estructurados calibrados > embedding opaco para el informe | OE4 | Pendiente |
