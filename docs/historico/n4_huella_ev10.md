# Huella de computo del sistema candidato real (E_V10 + c_saml + reajuste de caja)

Medida el 19/11/2026 con `scripts/n4_huella_ev10.py` (copia adaptada de `scripts/e3_huella.py`, que no se toca). Solo tiempo y memoria, ninguna metrica; solo las
mismas 30 imagenes `val_ext` de TOMPEI-CMMD que uso e3. Salida: `outputs/experiments/exp067_n4_huella_ev10/` (`huella.json`, `huella.log`, `huella.err`).

**GPU usada:** NVIDIA H200, GPU 1 (130,2 GB libres al lanzar; el servidor es compartido). CPU: 8 hilos, fp32, solo 5 imagenes y sin calentamiento.

## Que se mide

- Fase 1: 10 Faster R-CNN EfficientNet-B5 x 2 vistas (original y espejo, bf16) + Platt por miembro + WBF. Con la imagen ya en GPU.
- Reajuste: `cascada_val.reajustar` como lo llama `evaluar_seg.py` (top-10 cajas fundidas, ventana de 768 px del DICOM con contexto 3x, U-Net ConvNeXt-T del campeon con TTA de 3 vistas, caja de mascara). Incluye leer el DICOM y cortar ventanas (hasta 16 procesos).
- Fase 2: por masa aceptada, 4 U-Net `saml` x 3 vistas (ventana 512 sintetica, como en e3).
- Total por mamografia = fase 1 + reajuste + k x fase 2, con k = cajas reajustadas con puntuacion >= umbral CBIS de E_V10 (media 2,1; mediana 2; maximo 5 en las 30 imagenes).
- Calentamiento de 3 imagenes (con la cache de ventanas vaciada despues); mediana y P90 sobre 30.

## Resultados (GPU H200, bf16)

| | E_4 (18/11, exp064) | E_V10 + reajuste (hoy, exp067) |
|---|---|---|
| Detectores / U-Net saml | 4 / 4 | 10 / 4 (+ U-Net del campeon para el reajuste) |
| Fase 1, s por mamografia (mediana; P90) | 0,189 (un solo dato) | 0,527; 0,546 |
| Reajuste de caja, s por mamografia (mediana; P90) | no medido | 0,984; 1,108 (de ellos, segmentador en GPU: 0,048) |
| Fase 2, s por masa (mediana; P90) | 0,136 (un solo dato) | 0,128; 0,151 |
| Total por mamografia con 1 masa (mediana; P90) | no medido | 1,63; 1,81 |
| Total por mamografia con k masas aceptadas (mediana; P90) | no medido | 1,76; 2,06 |
| Pico de memoria de GPU (allocated) | 2,82 GB | 4,79 GB (fase 1 + reajuste); 3,76 GB (fase 2); reservada 5,64 GB |
| Parametros (millones) | 44,8 por detector (179 en 4); 31,2 por U-Net saml (125 en 4) | 448,0 en 10 detectores; 124,9 en 4 saml; 31,9 U-Net del campeon; 604,8 en total |
| CPU 8 hilos fp32, fase 1 (s por mamografia) | 26,9 (4 det, 2 imagenes) | 41,5 mediana, 58,5 P90 (10 det, 5 imagenes) |
| CPU, reajuste (s por mamografia) | no medido | 8,2 mediana, 9,0 P90 |
| CPU, fase 2 (s por masa) | 2,29 (2 imagenes) | 1,80 mediana, 2,08 P90 |

## Lectura y cautelas

- El reajuste cuesta casi tanto como la fase 1 en GPU, pero casi todo es lectura del DICOM y corte de ventanas en CPU (0,05 s de los 0,98 s son red). Aqui se mide con un solo DICOM por llamada, incluido el arranque del grupo de procesos; evaluando lotes de imagenes ese coste por imagen baja. Es la cifra pesimista del flujo imagen a imagen.
- E_4 se midio sin Platt ni WBF ni copia a CPU, y la fase 1 de E_V10 si los incluye; la comparacion de fase 1 no es del todo equivalente. Con e3 el 10-detectores estimado era 0,465 s (10 x un detector); lo medido es 0,527 s con ese sobrecoste.
- La fase 2 de E_4 y de E_V10 es el mismo conjunto saml (cuatro U-Net); la diferencia 0,136 frente a 0,128 s es ruido de medida y de carga del servidor (GPU compartida).
- Los datos de CPU de E_4 (2 imagenes) y de E_V10 (5 imagenes, sin calentamiento) son orientativos; el servidor tenia carga alta.
- La fase 2 usa ventanas aleatorias de 512 px (como e3): el tiempo no depende del contenido. El tiempo real depende de k, que aqui sale de las 30 imagenes de validacion de TOMPEI.
