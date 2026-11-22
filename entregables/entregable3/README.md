> **Esta es la `version 3`, la vigente: DOCUMENTO FINAL de la tesis** (22/11/2026). Es la `version 2` más los resultados de la prueba única.

# Entregable 3 / documento final — Proyecto Integrador (version 3)

**Autor:** Pablo Jarrín · **Tutor:** Noel Pérez Pérez · **USFQ, 2026**

Pablo confirmó el 21/11 que la USFQ acepta este formato (artículo IEEE) como documento final y que Noel está al tanto.

## Qué hay aquí

| Archivo | Qué es |
|---|---|
| `latex/main.pdf` (`main.tex`, `biblio.bib`) | Artículo IEEE, 16 págs., 7 figuras, 6 tablas, 77 referencias. **Resultados principales de PRUEBA**, cada uno argumentado en el texto (por qué ocurre, no solo la cifra) |
| `Entregable3_Resumen_Actividades_Pablo_Jarrin.docx` | Resumen de actividades para la firma de Noel (sin firmar), fecha 22/11/2026 |
| `fuentes.md` | Las 77 fuentes citadas (DOI, editorial, si están fuera de la lista) y las que no se citan, con el motivo |
| `scripts/` | Word (`build_entregable_docx.py`) y compilación en Docker (`compilar_latex_docker.sh`) |

## La prueba única (21-22/11/2026)

- **Antes de abrir** se registró la enmienda 4 del protocolo: `TESIS/AUTONOMO/repo/docs/protocolo_prueba.md` §9, commit `c318f10`. Contiene:
  - el sistema de la tesis (E_4 + `c_saml`);
  - E_V10 como análisis secundario;
  - el análisis primario: regla (b) en los dos sistemas;
  - el margen de no inferioridad δ = 0,02 en CBIS;
  - INbreast como cuarta base;
  - los resultados esperados por base.
- **Guion:** `scripts/apertura_prueba.sh` (commit `d3d1a6a`). Antes de leer la prueba se verificaron los cuatro congelados (`estado/congelado*.json`).
- **Incidencia de ejecución** (protocolo §9.12; commits `f03c442` y `9d04ff4`): faltaba `ultralytics` para los miembros YOLO del campeón. La ejecución se paró dos veces antes de calcular ninguna métrica y se reanudó con `.venv-yolo`, sin cambiar nada más.
- **Resultado del sistema de la tesis**, Dice de extremo a extremo, campeón → E_4, diferencia [IC 95 %]:

| Base | Dice | Diferencia | Registrado | Veredicto |
|---|---|---|---|---|
| CBIS test (378) | 0,693 → 0,684 | −0,009 [−0,027; +0,009] | no inferior con δ = 0,02 | **no concluyente** |
| TOMPEI test_ext (745) | 0,594 → 0,707 | +0,113 [+0,097; +0,130] | +0,05 a +0,13 | **confirmado** |
| CDD-CESM test_ext (176) | 0,522 → 0,578 | +0,056 [+0,027; +0,086] | +0,02 a +0,10 | **confirmado** |
| INbreast test_ext (83) | 0,805 → 0,861 | +0,056 [+0,035; +0,078] | 0 a +0,07 | **confirmado** |

- **E_V10, secundario:** −0,008 / +0,119 / +0,059 / +0,073. Sus predicciones registradas el 16/11 para TOMPEI y CDD-CESM también se cumplen.
- **Fase 2 sola con las mismas cajas:**
  - CBIS +0,003; TOMPEI +0,030; CDD-CESM +0,013 (no significativo); INbreast +0,029.
  - Con la caja anotada: −0,011 / +0,026 / −0,031 / +0,021.
- **Reparto (Fase 1 / Fase 2)**, en el mismo orden de bases:
  - Fase 1: −0,012 / +0,086 / +0,046 / +0,026.
  - Fase 2: +0,002 / +0,028 / +0,010 / +0,029.

## Procedencia de las cifras

| Dónde | Fuente (en `BreastMassFeatureExtraction/outputs/experiments/`) |
|---|---|
| Tablas I y VI, Fig. 1 (abajo) y 4, texto de detección y del sistema | `exp064_e4_saml/test/tabla.md` e `inbreast/test/tabla.md` |
| Tabla III, Fig. 5c-d, Fase 2 | `exp064_e4_saml/dice_condicionado_test.json` (`scripts/e3_dice_condicionado.py --rol test`) |
| Tabla IV (reparto) | filas "(i) detector" y "(ii) segmentador" de las mismas `tabla.md` |
| Tabla II (10 frente a 4) | `exp057_prueba_unica_saml/{val,test}/tabla.md`, `exp059_inbreast/{val,test}/tabla.md`, `exp064_e4_saml/{val,test}` |
| Tabla V (huella) | `exp064_e4_saml/huella.json` |
| Integridad de los datos | `exp064_e4_saml/auditoria_fuga.json`, `auditoria_duplicados_test.json`, `auditoria_par_cbis*.png` |
| Justificación del diseño, Fig. 5a-b, 6 y 7 | validación; procedencia en el README de la `version 2` |
| Figuras de prueba | `TESIS/AUTONOMO/repo/scripts/e3_figuras_test.py` → `froc_test.png`, `crossdataset_test.png`, `baselines_test.png` |

## Cambios de texto frente a la version 2

- Abstract, protocolo de prueba, integridad de los datos (con los casi-duplicados de prueba), toda la sección de resultados, limitaciones y conclusiones reescritos con la prueba.
- Fuera la mención a SIME, a pedido de Pablo: se retomará en un futuro artículo.
- INbreast sin la marca "permiso en trámite": Pablo indica que para la tesis, como investigación, no hace falta. Si se publica, se tramita.

## Pendiente

- Firma de Noel en el Word.
- Push a GitHub, rama `entregable3`. El servidor no tiene credenciales: `git push origin entregable3` desde la laptop.

## Ajustes finales del 22/11 (a pedido de Pablo)

- **HD95 del sistema completo**, en la Tabla VI, el texto, el abstract y las conclusiones. Sobre las masas halladas por los dos sistemas:
  - TOMPEI baja de 98,7 a 74,7 px (−24,0 [−27,8; −20,1]);
  - CDD-CESM baja 12,6 px e INbreast 13,1 px;
  - CBIS no cambia.

  Fuente: `exp064_e4_saml/dice_condicionado_test.json`, bloque `sistema_ambos`. Con las mismas cajas, la Fase 2 sola baja 4,2 px en TOMPEI, así que la mayor parte de la mejora viene de las cajas mejor colocadas.
- **Argumentación de cada resultado**:
  - **Por qué la ganancia de detección es mayor con pocas falsas alarmas:** el detector de película da puntuaciones más bajas a las masas digitales. Con el umbral de CBIS, en la prueba de TOMPEI se trabaja a 1,36 y 1,68 FP/img.
  - **Por qué hay una pequeña pérdida en película:** la mitad del entrenamiento es digital, y la línea base se eligió por su rendimiento en CBIS.
  - **Por qué la ganancia cambia entre bases:**
    - TOMPEI: la línea base pierde 18,3 % de las masas y el propuesto 9,5 %.
    - CDD-CESM: baja energía de CESM en equipos GE y Hologic, contornos redondeados y 50 pacientes.
    - INbreast: detección casi saturada, equipo Siemens como la mayoría de VinDr y contornos de especialistas.
