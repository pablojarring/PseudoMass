"""
Genera el Documento 1 del Entregable 3 a partir de plantilla_entregables.docx.

Entregable 3, version 2 (21/11/2026): actividades del 25/10 al 21/11 y secciones
del articulo de la version 2.

Rellena la plantilla oficial conservando sus estilos y su bloque de firma.
NO inserta ninguna firma: el documento sale sin firmar para que el tutor lo
revise y lo firme.

Uso (python-docx no esta en el venv del repositorio; vale cualquier venv con
python-docx, p. ej. uno temporal):
    python build_entregable_docx.py
"""

import copy
import os

import docx

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
TEMPLATE = os.path.join(BASE, "plantilla_entregables.docx")
OUTPUT = os.path.join(BASE, "Entregable3_Resumen_Actividades_Pablo_Jarrin.docx")

TITULO = "Interpretación de lesiones mamarias visuales para informes radiológicos"

INTRO_ACTIVIDADES = (
    "Durante el período comprendido entre la entrega del segundo entregable, el 25 de "
    "octubre de 2026, y la fecha del presente entregable se realizaron las actividades que "
    "se detallan a continuación. Corresponden a la actividad A4 del cronograma aprobado, "
    "detección y segmentación de lesiones tipo masa, y a la ampliación de la base de datos "
    "de la actividad A3 con colecciones digitales externas."
)

ACTIVIDADES = [
    "Consolidación de la línea base (A4): se fijó como sistema de referencia una cascada de "
    "doce detectores de varias familias, calibrados y fusionados, seguida de una U-Net con "
    "codificador ConvNeXt-T, entrenada solo con mamografía de película digitalizada "
    "(CBIS-DDSM). Es la línea base contra la que se compara el método propuesto.",

    "Delimitación del alcance: se acotó el trabajo a la detección y la segmentación de masas, "
    "con un aporte propio frente al estado del arte. La descripción BI-RADS de la masa y la "
    "generación del informe con un modelo de lenguaje pasan a trabajo futuro, lo que se pone "
    "a consideración del tutor.",

    "Ampliación de la base de datos con colecciones digitales externas (A3): se descargaron, "
    "verificaron y prepararon TOMPEI-CMMD (contornos sobre CMMD, China), CDD-CESM (imágenes "
    "de baja energía, Egipto) e INbreast (Portugal). Cada una se "
    "dividió por paciente en una parte de validación (30 %) y una de prueba (70 %) que "
    "permanece cerrada.",

    "Diagnóstico del cambio de dominio (A4): se midió que la cascada entrenada en película "
    "pierde calidad en mamografía digital y que la mayor parte de esa pérdida está en el "
    "detector, no en el segmentador.",

    "Detector con cajas digitales (A4): se añadieron al entrenamiento del detector las cajas "
    "de masa de VinDr-Mammo, que no tiene contornos. En TOMPEI-CMMD la sensibilidad a un falso "
    "positivo por imagen pasó de 0,683 a 0,874 en promedio. El efecto se replicó con seis "
    "detectores nuevos, con otras familias de detectores y en una segunda base digital, y un "
    "control mostró que se debe al aspecto digital de las imágenes y no a tener más lesiones.",

    "Alternativas de adaptación de dominio (A4): se probaron y documentaron, con resultado "
    "negativo o no concluyente, la reestimación de la normalización por lotes, curvas tonales, "
    "la adaptación de Fourier, umbrales por imagen, el segmentador como detector y el "
    "trasplante de masas de película a tejido digital.",

    "Segmentación con pseudo-máscaras de SAM (A4): se comprobó que SAM delinea bien las masas "
    "digitales con la caja exacta pero no con la caja del detector, y se usó como maestro: "
    "convierte las cajas de VinDr-Mammo en 945 pseudo-máscaras con las que se entrena la U-Net, "
    "cuyo codificador se inicializa con el del detector. Se midieron controles con la elipse "
    "inscrita en la caja, con otros maestros y con distintas cantidades de cajas.",

    "Comparación de detectores y elección del conjunto (A4): se compararon 74 detectores "
    "(Faster R-CNN con tres columnas, YOLOv11 y RT-DETR). Un conjunto de diez Faster R-CNN se "
    "redujo a cuatro con la misma precisión y menos de la mitad del tiempo de detección; los "
    "cuatro se eligieron con una regla fija en validación entre detectores que nunca vieron "
    "la partición de prueba.",

    "Protocolo de evaluación (A4): se definió una validación cruzada entre bases (entrenamiento "
    "en CBIS-DDSM y VinDr-Mammo; validación en tres bases digitales externas), la evaluación de "
    "la detección y de la segmentación como entes independientes (curva FROC; Dice condicionado "
    "a la detección y HD95 con las mismas cajas para ambos segmentadores) y del sistema completo "
    "con un Dice de extremo a extremo, con intervalos de confianza por paciente. La prueba única "
    "se dejó preparada y congelada para abrirse una sola vez.",

    "Auditoría de fuga de datos y huella computacional (A4): se verificó con scripts que no se "
    "comparten pacientes entre particiones, que ningún modelo leyó la partición de prueba y que "
    "no hay imágenes casi duplicadas entre bases, y se declararon las fuentes de optimismo que "
    "quedan. Se midieron los parámetros, las operaciones, el tiempo por mamografía en GPU y CPU "
    "y la memoria del sistema.",

    "Evaluación final en las particiones de prueba (A4): con el sistema congelado y el análisis "
    "registrado de antemano (sistema, umbrales, margen de no inferioridad y resultados esperados), "
    "se abrieron una sola vez las particiones de prueba de CBIS-DDSM, TOMPEI-CMMD, CDD-CESM e "
    "INbreast. En las tres bases digitales externas el Dice de extremo a extremo mejoró en 0,113, "
    "0,056 y 0,056, con intervalos por encima de cero y dentro de lo previsto; en película la "
    "diferencia fue de −0,009 [−0,027; +0,009], por lo que la no inferioridad quedó sin demostrar.",

    "Revisión bibliográfica, reproducibilidad y validación de fuentes: se amplió la revisión "
    "a 77 fuentes citadas sobre detección, segmentación, generalización entre bases, "
    "supervisión con cajas y modelos fundacionales; todas se verificaron contra Crossref, "
    "DataCite o la editorial, y se documentó paso a paso cómo reproducir el sistema.",

    "Redacción del documento: se actualizó el artículo con el método por fases, una figura "
    "general con el formato de referencia indicado por el tutor, la justificación empírica de "
    "cada decisión de diseño, los resultados de validación de cada fase y del sistema completo, "
    "la comparación con los casos base, las limitaciones, el resumen y las conclusiones.",
]

INTRO_SECCIONES = (
    "Las secciones del documento final que se han desarrollado o actualizado durante este "
    "período de trabajo son las que se enumeran a continuación. Los resultados principales son "
    "de las particiones de prueba, abiertas una sola vez con el sistema congelado y el análisis "
    "registrado de antemano; la validación se usa para justificar las decisiones de diseño."
)

SECCIONES = [
    "Resumen e introducción: actualizados al nuevo alcance de detección y segmentación, con "
    "las contribuciones del trabajo.",

    "Trabajos relacionados: detección con generalización entre bases y cascadas de detección "
    "y segmentación, incluido MassSeg-Framework.",

    "Materiales y métodos, base de datos: un párrafo por cada colección (CBIS-DDSM, "
    "VinDr-Mammo, TOMPEI-CMMD, CDD-CESM e INbreast) y una figura del protocolo de validación "
    "cruzada entre bases.",

    "Materiales y métodos, métodos de referencia y método propuesto: Fase 1 de detección y "
    "Fase 2 de segmentación, con la figura general en el formato de referencia del tutor, la "
    "figura detallada de cada fase y la justificación de cada decisión de diseño.",

    "Materiales y métodos, configuración experimental: procesamiento, conjuntos de "
    "entrenamiento y validación, integridad de los datos, configuración de los modelos y "
    "métricas de cada fase y del sistema completo.",

    "Resultados y discusión, con las particiones de prueba: detección, comparación con los "
    "detectores de referencia y tamaño del conjunto, segmentación evaluada por separado, "
    "contribución de cada fase, sistema completo frente a los resultados registrados, resultados "
    "cualitativos, huella computacional, comparación con trabajos previos y limitaciones.",

    "Conclusiones y trabajo futuro.",
]

TUTOR = "Noel Pérez Pérez"
FECHA_DIA = "22"
FECHA_MES = "noviembre"
FECHA_ANIO = "2026"


def set_text(par, text):
    """Escribe el texto en el primer run y vacia el resto, conservando el formato."""
    if not par.runs:
        par.add_run(text)
        return
    par.runs[0].text = text
    for r in par.runs[1:]:
        r.text = ""


def clone_after(par, text):
    """Duplica el parrafo (estilo y numeracion incluidos) y lo inserta despues."""
    new = copy.deepcopy(par._p)
    par._p.addnext(new)
    np = docx.text.paragraph.Paragraph(new, par._parent)
    set_text(np, text)
    return np


def fill_list(doc, first_idx, items):
    """Rellena una lista que empieza en first_idx, clonando o vaciando segun haga falta."""
    par = doc.paragraphs[first_idx]
    set_text(par, items[0])
    anchor = par
    for it in items[1:]:
        anchor = clone_after(anchor, it)
    return anchor


def drop(par):
    par._p.getparent().remove(par._p)


# Ejemplos de la plantilla que sobran una vez insertado el contenido real.
LEFTOVERS = (
    "Análisis de datasets: se realizó una búsqueda de datasets de red",
    "Estado del arte.",
    "Propuesta.",
    "…",
)


def drop_leftovers(doc):
    for p in list(doc.paragraphs):
        t = p.text.strip()
        if any(t == s or t.startswith(s) for s in LEFTOVERS):
            drop(p)


def main():
    doc = docx.Document(TEMPLATE)
    P = doc.paragraphs

    # --- portada ---
    set_text(P[5], "Entregable 3 del Proyecto Integrador")
    set_text(P[6], "Autor: Pablo Jarrín")
    set_text(P[7], f"Tutor: {TUTOR}")
    set_text(P[9], FECHA_ANIO)

    # --- titulo del proyecto ---
    set_text(P[11], TITULO)

    # --- resumen de actividades ---
    set_text(P[13], INTRO_ACTIVIDADES)

    # --- secciones desarrolladas (se rellena ANTES para no mover indices) ---
    set_text(P[18], INTRO_SECCIONES)
    fill_list(doc, 19, SECCIONES)

    # --- lista de actividades (14, 15, 16 en la plantilla) ---
    fill_list(doc, 14, ACTIVIDADES)

    # --- se eliminan los ejemplos que trae la plantilla ---
    drop_leftovers(doc)

    # La plantilla viene con la autoria de su creador en las propiedades del
    # fichero; se reemplaza para que el documento no quede atribuido a otra persona.
    props = doc.core_properties
    props.author = "Pablo Jarrín"
    props.last_modified_by = "Pablo Jarrín"
    props.title = "Entregable 3 del Proyecto Integrador"
    props.subject = TITULO
    props.comments = ""

    # --- bloque de revision y firma ---
    for p in doc.paragraphs:
        if p.text.startswith("Yo, Ricardo Flores Moyano"):
            set_text(
                p,
                f"Yo, {TUTOR}, profesor de la carrera de Ingeniería en Ciencias de la "
                "Computación, hago constar que he revisado y, por lo tanto, apruebo las "
                "actividades realizadas durante este período de trabajo. Por otra parte, "
                "considero que el avance del proyecto integrador es adecuado y se corresponde "
                "con el cronograma definido en el documento de planificación.",
            )
        elif p.text.strip().startswith("Fdo:"):
            set_text(p, f"Fdo: {TUTOR}")
        elif p.text.strip().startswith("Quito,") and "de 202" in p.text:
            set_text(p, f"Quito, {FECHA_DIA} de {FECHA_MES} de {FECHA_ANIO}")

    doc.save(OUTPUT)
    print("escrito:", OUTPUT)
    print()
    for i, p in enumerate(docx.Document(OUTPUT).paragraphs):
        t = p.text.strip()
        if t:
            print(f"[{i:2d}] {t[:110]}")


if __name__ == "__main__":
    main()
