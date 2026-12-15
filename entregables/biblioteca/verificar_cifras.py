"""Compara las cifras de la version en espanol (latex/) con las del documento final en ingles.

    python3 entregables/biblioteca/verificar_cifras.py

El documento en ingles es entregables/final/latex/main.tex (en el repositorio) o ../latex/main.tex (carpeta de entrega).

Por cada seccion (resumen/abstract, introduccion, ..., anexo) extrae los numeros de ambos textos, los lleva a una forma
comun (coma decimal -> punto, sin separador de miles, signo menos unificado) y compara:
  - como multiconjunto, los numeros "con contenido" (con decimales, de tres o mas cifras o con porcentaje);
  - como conjunto, los enteros pequenos (que tambien aparecen en "Fase 1", "Tabla 3", etc.).
Imprime lo que falta o sobra en cada seccion y termina con 0 si no hay diferencias en los numeros con contenido.
Las versiones de programas (Python 3.12, SAM 2.1...) y las etiquetas de LaTeX no se cuentan.
"""
import re
import sys
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EN = next(p for p in (AQUI.parent / "final" / "latex" / "main.tex", AQUI.parent / "latex" / "main.tex") if p.exists()).read_text()
ES_DIR = AQUI / "latex"


def limpiar(t: str) -> str:
    t = re.sub(r"(?<!\\)%.*", "", t)                                   # comentarios
    t = re.sub(r"\\(parencite|textcite|nptextcite|cite|label|ref|secref|nameref|includegraphics|url|addbibresource|input|hyphenation)\*?(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\begin\{tabular\}\{[^\n]*", " ", t)                   # especificacion de columnas
    t = re.sub(r"\\(setlength|tabcolsep|multicolumn)\{[^}]*\}(\{[^}]*\})?", " ", t)
    t = re.sub(r"\\caption\[[^\]]*\]", r"\\caption", t)                 # titulo corto del indice (repite el largo)
    t = re.sub(r"\[(!?[htbp]+)\]", " ", t)
    t = re.sub(r"(Python|PyTorch|SAM~?|SAM 2|v|ISO/IEC( TS)?|YOLOv|EfficientNet-B|ResNet-|ConvNeXt-T|ViT-L|mAP|AP|HD|H|TS|COCO|Fig\.~?|Table~?|Section~?|Tabla~?|Figura~?|Anexo~?|Annex~?|Phase~?|Fase~?|\\#)\s?[\d.:]+", " ", t)
    t = re.sub(r"\b(I{1,3}|IV|V)\b", " ", t)
    return t


def numeros(t: str, idioma: str) -> list[str]:
    t = limpiar(t)
    t = t.replace("$-$", "-").replace("\\menos", "-").replace("−", "-").replace("{,}", ",")
    if idioma == "en":
        t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)                       # 1,116 -> 1116
    else:
        t = re.sub(r"(?<=\d)\\,(?=\d{3}\b)", "", t)                     # 694\,000 -> 694000
        t = re.sub(r"(?<=\d),(?=\d)", ".", t)                           # 0,874 -> 0.874
    return [m.group(0).lstrip("+") for m in re.finditer(r"[+-]?\d+(\.\d+)?", t)]


def con_contenido(n: str) -> bool:
    return "." in n or len(n.lstrip("-")) >= 3


def secciones_en() -> dict[str, str]:
    cuerpo = EN.split("\\begin{document}", 1)[1]
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", cuerpo, re.S).group(1)
    partes = re.split(r"\\section\*?\{([^}]*)\}", cuerpo)
    d = {"resumen": abstract}
    nombres = {"Introduction": "introduccion", "Related Work": "trabajos_relacionados", "Materials and Methods": "metodos",
               "Results and Discussion": "resultados", "Conclusions and Future Work": "conclusiones",
               "Code and Data Availability": "anexo"}
    for i in range(1, len(partes), 2):
        if partes[i] in nombres:
            d[nombres[partes[i]]] = partes[i + 1].split("\\begin{small}")[0].split("\\balance")[0]
    return d


def secciones_es() -> dict[str, str]:
    main = (ES_DIR / "main.tex").read_text()
    resumen = re.search(r"\\section\*\{Resumen\}(.*?)\\noindent", main, re.S).group(1)
    abstract = re.search(r"\\section\*\{Abstract\}(.*?)\\noindent", main, re.S).group(1)
    d = {"resumen": resumen, "abstract_es": abstract}
    for f in ("introduccion", "trabajos_relacionados", "metodos", "resultados", "conclusiones", "anexo"):
        d[f] = (ES_DIR / "capitulos" / f"{f}.tex").read_text()
    return d


# Cifras que la traduccion agrega a proposito al explicar terminos (todas salen del propio documento original):
# Las del 15/12/2026 (pedido de Pablo: explicar los 74 detectores, por que cuatro detectores y cuatro U-Net, y que el codigo
# reentrena) salen de archivos del repositorio o de los datos, no del documento en ingles:
#   VinDr-Mammo: breast-level_annotations.csv de PhysioNet 1.0.0 (5000 study_id, 20000 image_id, 4000 training / 1000 test).
#   Subconjuntos de detectores: resultados/experiments/exp048_ultra_digital/p4_subconjuntos.json
#     (`python -m pseudomass.estudios.cuantos_detectores resumen`): medias 0,666 / 0,672 / 0,680 / 0,684 / 0,683 en TOMPEI-CMMD,
#     perdida de dos frente a diez 0,011, desviacion estandar 0,012 (dos) y 0,005 (cuatro).
#   Cuatro U-Net: resultados/experiments/exp064_e4_saml/val/tabla.md ("Semillas sueltas": media 0,704, de 0,702 a 0,711),
#     dispersion 0,711 - 0,702 = 0,009; ganancia de la supervision digital 0,710 - 0,700 = 0,010 (Tabla 2); 0,14 s por masa (Tabla 9).
#   Curva de aprendizaje: 25, 50, 75 y 100 % de las pacientes (docs/experimentos.md, exp011).
#   Reentrenamiento desde cero (12/12/2026): REPRODUCCION/outputs/experiments/exp064_e4_saml/{val,inbreast/val}/tabla.md y
#     docs/reproducir.md, seccion 5: 0,689 / 0,710 / 0,624 / 0,844 frente a 0,696 / 0,707 / 0,623 / 0,839; maximo 0,007.
AGREGADAS = {
    "introduccion": {"5000": 1},                      # VinDr-Mammo tiene 5000 examenes (seccion de bases de datos)
    "trabajos_relacionados": {"0.5": 1},              # AP50 = precision media con umbral de IoU de 0,5
    "metodos": {"0.5": 2, "0.95": 1, "-0.02": 1,      # definicion de mAP50 y mAP50-95; criterio de no inferioridad
                "20000": 1, "4000": 1, "1000": 1,     # VinDr-Mammo
                "0.666": 1, "0.672": 1, "0.680": 1, "0.684": 1, "0.683": 1, "0.011": 1, "0.012": 1, "0.005": 1,  # cuantos detectores
                "100": 1,                             # curva de aprendizaje (25, 50, 75 y 100 %)
                "0.009": 1, "0.010": 1, "0.704": 1, "0.14": 1,   # cuatro U-Net
                "2048": 1},                           # dos detectores a 2048 px, fuera de los 74 (exp010_d3, exp010_d4)
    "resumen": {"0.007": 1},                          # reentrenamiento desde cero
    "abstract (ingles del documento de biblioteca frente al original)": {"0.007": 1},
    "anexo": {"0.689": 1, "0.710": 1, "0.624": 1, "0.844": 1, "0.696": 1, "0.707": 1, "0.623": 1, "0.839": 1},
}


def comparar(nombre: str, a: str, la: str, b: str, lb: str) -> int:
    na, nb = numeros(a, la), numeros(b, lb)
    ca, cb = Counter(x for x in na if con_contenido(x)), Counter(x for x in nb if con_contenido(x))
    cb = cb - Counter(AGREGADAS.get(nombre, {}))
    falta, sobra = ca - cb, cb - ca
    pa, pb = {x for x in na if not con_contenido(x)}, {x for x in nb if not con_contenido(x)}
    print(f"== {nombre}: {sum(ca.values())} cifras con contenido en el original, {sum(cb.values())} en la traduccion")
    if falta:
        print("   FALTAN en la traduccion:", dict(falta))
    if sobra:
        print("   SOBRAN en la traduccion:", dict(sobra))
    if pa - pb:
        print("   enteros pequenos solo en el original:", sorted(pa - pb, key=float))
    if pb - pa:
        print("   enteros pequenos solo en la traduccion:", sorted(pb - pa, key=float))
    return len(falta) + len(sobra)


def main() -> int:
    en, es = secciones_en(), secciones_es()
    mal = 0
    for k in ("resumen", "introduccion", "trabajos_relacionados", "metodos", "resultados", "conclusiones", "anexo"):
        mal += comparar(k, en[k], "en", es[k], "es")
    mal += comparar("abstract (ingles del documento de biblioteca frente al original)", en["resumen"], "en", es["abstract_es"], "en")
    print("SIN DIFERENCIAS EN CIFRAS CON CONTENIDO" if mal == 0 else f"{mal} DIFERENCIAS: revisar")
    return 0 if mal == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
