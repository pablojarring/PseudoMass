# Configuraciones de entrenamiento

Un YAML por modelo entrenado, se haya elegido o no. Están también los que se descartaron, para que se vea cómo se llegó al
sistema final. Qué pregunta respondía cada uno, qué se eligió y dónde está su resultado: [`docs/experimentos.md`](../../docs/experimentos.md).

- `exp042_det_digital/`: los seis detectores con cajas de película y digitales; los cuatro del sistema final (E_4) salen de aquí.
- `exp017_busqueda/`, `exp022_final/`: búsqueda evolutiva de la receta del detector y sus ganadores.
- `exp005_lab_segmentacion.yaml`: laboratorio de segmentación; su corrida `r1_enc_convnext_t` es el segmentador de la cascada de referencia.
- `exp001`, `exp006`, `exp007`, `exp008`: embeddings para un modelo de lenguaje, fuera del alcance final.

El código de los métodos que se probaron y no se adoptaron está en `src/pseudomass/descartados/`.

Los detectores de Ultralytics y las U-Net del sistema final no tienen YAML: sus opciones están en el código
(`src/pseudomass/deteccion/ultra_entrenar.py`, `src/pseudomass/segmentacion/entrenar_seg.py`) y en
`scripts/sistema/entrenar.sh` y `scripts/estudios/ablaciones.sh`.
