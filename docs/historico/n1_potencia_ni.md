# N1: precisión esperada y potencia de la no inferioridad en la prueba de CBIS (solo validación)

Encargo N1 para la decisión 1a de `docs/sesion_apertura_prueba.md` §0 (margen δ y análisis primario). **No elige δ ni cambia el protocolo.** Solo datos de validación. De la prueba solo se cuentan filas del índice; no se lee ninguna predicción, imagen, máscara ni métrica de `role == "test"`, y no existe `estado/PRUEBA_DESBLOQUEADA`.

Código: `scripts/n1_potencia_ni.py` (prueba: `tests/test_n1_potencia_ni.py`). Resultados: `/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp065_n1_potencia_ni/` (`n1.json`, `n1_tablas.md`). Figura: `/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/diario/2026-11-19/n1_potencia_ni.png`.

## 1. Método

- **Diferencia.** Dice de cascada de la detección de mayor puntuación, regla (b), candidato − campeón, pareada masa a masa. Son las mismas series de `docs/r1_contrastes.md` (CBIS val: −0,002 por masa; −0,008 por paciente).
- **Tamaños.** CBIS val: 202 masas en 104 pacientes (índice y npz coinciden). CBIS prueba: 378 masas en 201 pacientes con masa, contadas del índice `cbis_detection_1536/index.csv` (filas `role == "test"`, columnas `role`, `study_id`, `n_masses`).
- **Simulación de la prueba.** Se remuestrean 201 pacientes de validación con reemplazo (4000 veces; unas 390 masas por simulación, P10–P90 373–408). En cada una se calcula el IC 95 % bootstrap por paciente con el mismo procedimiento que `r1_contrastes.contraste` (10⁴ réplicas, percentiles 2,5 y 97,5), por masa (razón de sumas) y por paciente (media de medias). El script comprueba que reproduce el IC de val de R1 (diferencia máxima 0).
- **Diferencia real supuesta.** Se desplaza la serie (cada masa en el análisis por masa; cada media de paciente en el análisis por paciente) hasta que la media poblacional valga el valor supuesto. El bootstrap es equivariante a la traslación, así que el IC desplazado es el IC simulado más una constante.
- **Desenlaces.** Confirmada: extremo inferior > −δ. Refutada: extremo superior < −δ (IC completo bajo −δ). No concluyente: el resto. Error Monte Carlo máximo de cada probabilidad: ±0,8 puntos.
- **Referencia metodológica.** Piaggio G, Elbourne DR, Pocock SJ, Evans SJW, Altman DG; CONSORT Group. Reporting of noninferiority and equivalence randomized trials: extension of the CONSORT 2010 statement. *JAMA* 2012;308(24):2594-2604. DOI 10.1001/jama.2012.87802 (metadatos verificados en Crossref; resumen leído en PubMed, PMID 23268518). [fuente no admitida de inicio: por presentar a Noel]. Es una guía de reporte de ensayos de no inferioridad y equivalencia. Se cita aquí solo para ese fin: declarar de antemano el margen y el criterio. Los detalles sobre cómo justificar el margen no se han leído en el texto completo.

## 2. Semiancho esperado del IC 95 % en la prueba

Semiancho = (extremo superior − inferior) / 2, en Dice.

| Análisis | Val observado (104 pac.) | Extrapolación √(n_val/n_test) | Simulado: mediana [P10; P90] |
|---|---|---|---|
| Por masa | 0,018 | 0,013 | 0,013 [0,010; 0,015] |
| Por paciente | 0,021 | 0,015 | 0,015 [0,011; 0,019] |

La extrapolación coincide con la mediana simulada. La cifra de 0,015 de la sesión de apertura (M8) es correcta para el análisis por paciente y algo alta (0,013) para el análisis por masa. Hay una dispersión de ±0,002 a ±0,004 entre pruebas posibles: no es una cifra fija. La desviación típica de la diferencia estimada en prueba es 0,0065 (masa) y 0,0077 (paciente).

## 3. Probabilidad de cada desenlace

Cada celda: confirmada / refutada / no concluyente. "Dif. real" es el valor poblacional supuesto del análisis correspondiente (0; −0,002 = val por masa; −0,008 = val por paciente; −0,015).

### Por masa

| Dif. real | δ = 0,01 | δ = 0,02 | δ = 0,03 |
|---|---|---|---|
| 0,000 | 35,9 % / 0,0 % / 64,1 % | 86,8 % / 0,0 % / 13,2 % | 99,5 % / 0,0 % / 0,5 % |
| −0,002 | 25,4 % / 0,1 % / 74,6 % | 79,3 % / 0,0 % / 20,7 % | 98,6 % / 0,0 % / 1,4 % |
| −0,008 | 5,3 % / 1,7 % / 93,1 % | 47,7 % / 0,0 % / 52,3 % | 92,0 % / 0,0 % / 8,0 % |
| −0,015 | 0,3 % / 13,0 % / 86,7 % | 13,4 % / 0,4 % / 86,1 % | 64,3 % / 0,0 % / 35,7 % |

### Por paciente

| Dif. real | δ = 0,01 | δ = 0,02 | δ = 0,03 |
|---|---|---|---|
| 0,000 | 29,9 % / 0,1 % / 70,0 % | 67,8 % / 0,0 % / 32,1 % | 92,1 % / 0,0 % / 7,9 % |
| −0,002 | 23,2 % / 0,1 % / 76,7 % | 60,2 % / 0,0 % / 39,8 % | 89,0 % / 0,0 % / 11,0 % |
| −0,008 | 9,0 % / 0,9 % / 90,1 % | 36,8 % / 0,0 % / 63,2 % | 74,7 % / 0,0 % / 25,3 % |
| −0,015 | 1,1 % / 8,1 % / 90,8 % | 15,0 % / 0,4 % / 84,6 % | 49,0 % / 0,0 % / 51,0 % |

La figura `n1_potencia_ni.png` muestra la probabilidad de confirmar frente a la diferencia real (una curva por δ, paneles por masa y por paciente).

## 4. Conclusión para la decisión 1a

- Con 201 pacientes (378 masas) el semiancho esperado es ±0,013 por masa y ±0,015 por paciente, con ±0,002 a ±0,004 de dispersión entre pruebas posibles.
- Con δ = 0,01 la confirmación es improbable aun si la diferencia real es 0 (36 % por masa, 30 % por paciente); con δ = 0,02 es probable solo si el efecto real es cercano a 0 (79 % por masa y 60 % por paciente con −0,002; 48 % y 37 % con −0,008); con δ = 0,03 es probable salvo que el efecto real sea ≤ −0,015 (64 % por masa, 49 % por paciente).
- El análisis por masa tiene más potencia que el análisis por paciente (menor semiancho), pero cuenta como independientes masas del mismo paciente; por eso el IC se calcula con remuestreo de pacientes en ambos. En cualquier caso "no concluyente" es un desenlace frecuente y debe aceptarse de antemano.
- Estas cifras son una descripción de la potencia; el margen debe fijarse por criterio clínico o de coste, antes de abrir la prueba y sin mirarla.

## 5. Límites

- Se supone que los pacientes de prueba se parecen a los de validación (misma varianza de la diferencia). La varianza se estima con 104 pacientes, así que tiene su propia incertidumbre (el semiancho de val, 0,018 y 0,021, es una estimación).
- Las diferencias reales supuestas (−0,002 y −0,008) son estimaciones de val con IC de ±0,02; la diferencia real puede estar fuera del rango de la tabla.
- La regla (b) usa el umbral de cada base; en prueba el umbral se congela desde val, lo que añade variación no simulada aquí.
- Se simula un único criterio (IC 95 % bilateral por percentiles de pacientes). Un IC t por paciente da un semiancho casi igual en val (R1).
