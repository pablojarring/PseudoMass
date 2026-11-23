"""TOMPEI-CMMD: base externa digital (T2) para evaluar el campeon de CBIS-DDSM sin reentrenar.

TOMPEI-CMMD son las mascaras (poligonos JSON, solo vista MLO) que la comunidad anadio a las
imagenes de CMMD (TOMPEI-CMMD, doi:10.7937/WEZW-BH22, deriva de CMMD, doi:10.7937/tcia.eqde-4b16). Equipo, segun las fuentes
publicadas y no por imagen en los archivos (DICOM y resumen NBIA sin fabricante): la pagina TCIA de CMMD y de TOMPEI-CMMD dice "GE Senographe DS";
el articulo de CMMD (Cui et al. 2023, doi:10.1038/s41597-023-02025-1) dice "a GE Senographe DS mammography system and a Siemens Mammomat
Inspiration mammography system" en dos hospitales (Sun Yat-sen, Guangzhou; Nanhai, Foshan), sin asignar equipo a cada imagen.
Ver docs/r1_equipo_densidad.md. Este modulo deja la base en el mismo formato que
`cbis_detection_1536` (cache .npy uint16 + `index.csv` con cajas en pixeles de la imagen original
y `scale`), de modo que `detector.DetectionDataset` la lee sin cambios.

Decisiones, todas comprobables con las funciones de abajo:

*   **Emparejamiento.** Los DICOM de CMMD no traen `ViewPosition`, pero si `ImageLaterality` y
    `ViewCodeSequence` ("medio-lateral oblique"). Cada JSON `<ID>_MLO_<L|R>` se empareja con el
    DICOM de ese paciente cuya lateralidad y vista coinciden; ademas la hoja clinica debe tener la
    fila (ID, lado), y en el cache se comprueba que el tejido cae del lado que dice la lateralidad.
    Todo lo que no empareja se cuenta con su motivo.
*   **Coordenadas.** Los poligonos estan en la rejilla de pixeles del DICOM, sin voltear
    (`verificar_coordenadas` lo mide: intensidad media dentro del poligono frente a la de la mama,
    en crudo y volteado). El cache aborta si esa comprobacion deja de cumplirse.
*   **Negativas.** Imagenes MLO sin masa: (a) con JSON pero solo otros hallazgos (calc, FAD, dist,
    FA, lipoma) y (b) mamas que la hoja clinica clasifica `Normal` de pacientes de la base. No se
    usan las mamas contralaterales sin fila en la hoja, ni `Invisible`, ni `Exclusion`.
*   **Particion.** Por paciente, 30 % `val_ext` / 70 % `test_ext`, estratificada por tener masa
    (algun MLO con masa), con semilla fija. Los pacientes con pixeles identicos (avisados por TCIA
    y detectados por hash) forman un grupo y caen juntos. Se calcula sobre el universo completo de
    la hoja y los JSON, nunca sobre lo ya descargado: no cambia mientras termina la descarga.
*   **Preprocesado.** Igual que CBIS: `patches._normalise` (percentiles 1-99,5 de la mama), reduccion
    a 1.536 px de lado largo con INTER_AREA y uint16. Las 8 bits de CMMD ya son de presentacion, por
    eso no se aplica LUT de VOI.
*   **Mascaras y cajas.** Solo poligonos `mass`. Se rasterizan en la imagen original, la caja es el
    rectangulo envolvente de cada componente conexa de la union (poligonos solapados = una masa), en
    [x0, y0, x1, y1] de la imagen original como en CBIS. Las mascaras reducidas van en `masks/`.

La particion `test_ext` queda bloqueada: este modulo solo cuenta imagenes y masas.

Uso:  python -m massfeat.autonomo.externas.tompei_cmmd [--out DIR] [--limite N]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DATOS = Path("/home/pdjarrin/Datasets")
IMAGENES = DATOS / "CMMD" / "images"
TOMPEI = DATOS / "TOMPEI-CMMD"
SALIDA = DATOS / "derived" / "tompei_cmmd_1536"
DIARIO = Path("/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/diario/2026-11-11")
HOJA = TOMPEI / "TOMPEI-CMMD_clinical_data_v01_20250121.xlsx"
DIGEST = TOMPEI / "TOMPEI-CMMD_SourceImages_v01-nbia-digest-2.xlsx"
LADO_LARGO = 1536
SEMILLA = 20261111
FRACCION_VAL = 0.30
# Pares con pixeles identicos avisados por TCIA (se anaden los que detecte el hash).
DUPLICADOS_TCIA = (("D1-0202", "D2-0284"), ("D1-0808", "D1-1292"))
NEGATIVAS_VALIDAS = {"Normal"}


# --- hoja clinica y JSON ------------------------------------------------------
def _json_dir(raiz: Path = TOMPEI) -> Path:
    return raiz / "masks_json" / "TOMPEI-CMMD_v01_20250123"


def leer_hoja(ruta: Path = HOJA):
    """Una fila por mama: id, lado (L/R), clasificacion y densidad."""
    import pandas as pd

    bruta = pd.read_excel(ruta, sheet_name="Imaging Diagnosis Details Sheet", header=None).iloc[2:]
    hoja = bruta[[0, 1, 3, 5]].copy()
    hoja.columns = ["id", "lado", "clasificacion", "densidad"]
    hoja = hoja.dropna(subset=["id", "lado"]).reset_index(drop=True)
    hoja["id"], hoja["lado"] = hoja["id"].astype(str).str.strip(), hoja["lado"].astype(str).str.strip()
    if hoja.duplicated(["id", "lado"]).any():
        raise ValueError("La hoja clinica repite (id, lado).")
    return hoja


def leer_json(ruta: Path) -> dict:
    """Poligonos de un JSON; las etiquetas se normalizan (hay 'calc ' con espacio)."""
    partes = Path(ruta).name.split("_")
    if len(partes) < 3 or partes[1] != "MLO" or partes[2] not in ("L", "R"):
        raise ValueError(f"Nombre de JSON inesperado: {ruta}")
    poligonos = []
    for p in json.loads(Path(ruta).read_text()):
        puntos = np.array([[q["x"], q["y"]] for q in p["cgPoints"]], np.float64)
        poligonos.append((str(p["label"]).strip(), puntos))
    return {"id": partes[0], "lado": partes[2], "json": str(ruta), "poligonos": poligonos}


def leer_jsons(directorio: Path | None = None) -> list[dict]:
    directorio = directorio or _json_dir()
    return [leer_json(f) for f in sorted(glob.glob(str(directorio / "*_MLO_*_AnnotationFile.json")))]


# --- poligonos -> mascara y cajas ----------------------------------------------
def rasterizar(poligonos: list[np.ndarray], forma: tuple[int, int]) -> np.ndarray:
    """Union de poligonos (puntos x, y en pixeles) como mascara bool de forma (alto, ancho)."""
    import cv2

    mascara = np.zeros(forma, np.uint8)
    for puntos in poligonos:
        if len(puntos) >= 3:
            cv2.fillPoly(mascara, [np.round(np.asarray(puntos)).astype(np.int32)], 1)
    return mascara.astype(bool)


def cajas_de_mascara(mascara: np.ndarray) -> list[list[float]]:
    """Rectangulo envolvente [x0, y0, x1, y1] (x1, y1 exclusivos, como en CBIS) por componente."""
    import cv2

    n, etiquetas = cv2.connectedComponents(mascara.astype(np.uint8), connectivity=8)
    cajas = []
    for k in range(1, n):
        filas, cols = np.nonzero(etiquetas == k)
        cajas.append([float(cols.min()), float(filas.min()), float(cols.max() + 1), float(filas.max() + 1)])
    return sorted(cajas, key=lambda c: (c[1], c[0]))


# --- emparejamiento JSON <-> DICOM ----------------------------------------------
def _cabecera(ruta: str) -> dict:
    import pydicom

    h = pydicom.dcmread(ruta, stop_before_pixels=True)
    vista = ""
    if "ViewCodeSequence" in h and len(h.ViewCodeSequence):
        vista = str(h.ViewCodeSequence[0].CodeMeaning)
    return {"ruta": ruta, "lado": str(getattr(h, "ImageLaterality", "")), "vista": vista,
            "alto": int(h.Rows), "ancho": int(h.Columns), "fotometria": str(h.PhotometricInterpretation)}


def es_mlo(vista: str) -> bool:
    return "oblique" in vista.lower() and "medio" in vista.lower()


def asignar_lateralidad(mlos: list[dict]) -> None:
    """Fija `lado_ef` y `corregida` en las MLO de un paciente (con `lado` del DICOM y `tejido` medido).

    Si el tejido cae del lado que dice la etiqueta DICOM, se confia en ella. Si las dos MLO del
    paciente tienen la etiqueta cruzada (pasa, p. ej., en D2-0224) se reasigna por el tejido y se
    marca `corregida`. Cualquier otro desacuerdo deja `lado_ef` vacio (incoherente: no se usa).
    """
    for c in mlos:
        c["lado_ef"], c["corregida"] = (c["lado"] if c["lado"] == c["tejido"] else ""), False
    mal = [c for c in mlos if not c["lado_ef"]]
    if mal and len(mal) == len(mlos) == 2 and {c["tejido"] for c in mlos} == {"L", "R"}:
        for c in mlos:
            c["lado_ef"], c["corregida"] = c["tejido"], True


def _cabeceras_paciente(dcm: list[str]) -> list[dict]:
    """Cabeceras de las imagenes de un paciente; para las MLO mide ademas de que lado cae el tejido."""
    cabs = [_cabecera(f) for f in dcm]
    mlos = [c for c in cabs if es_mlo(c["vista"])]
    for c in mlos:
        c["tejido"] = lado_del_tejido(_imagen_cruda(c["ruta"]))
    asignar_lateralidad(mlos)
    return cabs


def serie_completa(paciente: str, esperadas: int | None, raiz: Path = IMAGENES) -> tuple[bool, list[str]]:
    """La serie del paciente esta entera: marca `.done` y tantos .dcm como dice el digest de TCIA."""
    carpetas = sorted(glob.glob(str(raiz / paciente / "*")))
    dcm = [f for c in carpetas for f in sorted(glob.glob(os.path.join(c, "*.dcm")))]
    hecho = bool(carpetas) and all(os.path.exists(os.path.join(c, ".done")) for c in carpetas)
    return hecho and (esperadas is None or len(dcm) == esperadas), dcm


def esperadas_por_paciente(ruta: Path = DIGEST) -> dict[str, int]:
    import pandas as pd

    d = pd.read_excel(ruta)
    return {str(p): int(n) for p, n in zip(d["Patient ID"], d["Image Count"])}


def construir_manifiesto(raiz_imagenes: Path = IMAGENES, limite: int | None = None):
    """Candidatas MLO (con masa, otros hallazgos, normales) emparejadas con su DICOM.

    Devuelve (manifiesto, informe). El manifiesto trae todas las candidatas con `estado`; el informe
    cuenta los motivos de no emparejado. Las que no se pueden usar tienen `ruta_dicom` vacia.
    """
    import pandas as pd

    hoja = leer_hoja().set_index(["id", "lado"])
    jsons = {(j["id"], j["lado"]): j for j in leer_jsons()}
    esperadas = esperadas_por_paciente()
    pacientes = sorted({p for p, _ in jsons} | set(esperadas))
    cand: list[dict] = []
    for (pid, lado), j in jsons.items():
        etiquetas = sorted({e for e, _ in j["poligonos"]})
        cand.append({"id": pid, "lado": lado, "json": j["json"], "etiquetas": etiquetas,
                     "tipo": "masa" if "mass" in etiquetas else "otros_hallazgos"})
    en_json = {(c["id"], c["lado"]) for c in cand}
    con_json = {c["id"] for c in cand}
    for (pid, lado), fila in hoja.iterrows():  # mamas normales de pacientes de la base
        if pid in con_json and (pid, lado) not in en_json and fila["clasificacion"] in NEGATIVAS_VALIDAS:
            cand.append({"id": pid, "lado": lado, "json": "", "etiquetas": [], "tipo": "normal"})
    man = pd.DataFrame(cand).sort_values(["id", "lado"]).reset_index(drop=True)
    if limite:
        man = man[man["id"].isin(sorted(set(man["id"]))[:limite])].reset_index(drop=True)

    cab: dict[str, list[dict]] = {}
    estado, ruta, alto, ancho, clase, dens, corr = [], [], [], [], [], [], []
    for r in man.itertuples():
        clave = (r.id, r.lado)
        fila = hoja.loc[clave] if clave in hoja.index else None
        clase.append(None if fila is None else fila["clasificacion"])
        dens.append(None if fila is None else fila["densidad"])
        ruta.append(""), alto.append(0), ancho.append(0), corr.append(False)
        if fila is None:
            estado.append("sin_fila_en_hoja")
            continue
        if fila["clasificacion"] in ("Exclusion", "Invisible"):
            estado.append(f"excluida_{fila['clasificacion'].lower()}")
            continue
        if r.id not in cab:
            completa, dcm = serie_completa(r.id, esperadas.get(r.id), raiz_imagenes)
            cab[r.id] = _cabeceras_paciente(dcm) if completa else None
        if cab[r.id] is None:
            estado.append("pendiente_descarga")
            continue
        mlos = [c for c in cab[r.id] if es_mlo(c["vista"])]
        hits = [c for c in mlos if c["lado_ef"] == r.lado]
        if len(hits) != 1:
            incoherentes = any(not c["lado_ef"] for c in mlos)
            estado.append("dicom_mlo_multiple" if hits else "lateralidad_incoherente" if incoherentes else "sin_dicom_mlo")
            continue
        estado.append("ok")
        corr[-1] = hits[0]["corregida"]
        ruta[-1], alto[-1], ancho[-1] = hits[0]["ruta"], hits[0]["alto"], hits[0]["ancho"]
    man["clasificacion"], man["densidad"], man["estado"] = clase, dens, estado
    man["ruta_dicom"], man["alto"], man["ancho"], man["lat_corregida"] = ruta, alto, ancho, corr
    man["image_id"] = man["id"] + "_" + man["lado"] + "_MLO"
    informe = {"candidatas": len(man), "por_estado": dict(Counter(estado)),
               "lateralidad_corregida_por_tejido": int(man.lat_corregida.sum()),
               "por_tipo_ok": dict(Counter(man[man.estado == "ok"].tipo)),
               "pacientes_en_base": len(pacientes)}
    return man, informe


def anadir_cajas(man) -> None:
    """Cajas y mascara de cada imagen emparejada (en la imagen original), en columnas del manifiesto."""
    jsons = {(j["id"], j["lado"]): j for j in leer_jsons()}
    cajas, areas = [], []
    for r in man.itertuples():
        if r.estado != "ok" or r.tipo != "masa":
            cajas.append([]), areas.append(0)
            continue
        polis = [p for e, p in jsons[(r.id, r.lado)]["poligonos"] if e == "mass"]
        m = rasterizar(polis, (r.alto, r.ancho))
        cs = cajas_de_mascara(m)
        cajas.append([{"box": c, "lesion_id": f"{r.image_id}_{k + 1}"} for k, c in enumerate(cs)])
        areas.append(int(m.sum()))
    man["masas"], man["area_masa_px"] = cajas, areas


# --- particion por paciente --------------------------------------------------------
def grupos_de_pacientes(pacientes, pares_duplicados) -> dict[str, str]:
    """Union-find: paciente -> representante (el menor id) del grupo de pixeles duplicados."""
    padre = {p: p for p in pacientes}

    def raiz(x):
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x

    for a, b in pares_duplicados:
        if a in padre and b in padre:
            ra, rb = raiz(a), raiz(b)
            if ra != rb:
                padre[max(ra, rb)] = min(ra, rb)
    return {p: raiz(p) for p in pacientes}


def particionar(pacientes_con_masa: dict[str, bool], pares_duplicados=DUPLICADOS_TCIA,
                semilla: int = SEMILLA, fraccion_val: float = FRACCION_VAL) -> dict[str, str]:
    """paciente -> 'val_ext' | 'test_ext'. Estratificada por tener masa; duplicados en el mismo lado.

    Se reparten grupos (un grupo = pacientes con pixeles duplicados) dentro de cada estrato, en orden
    aleatorio de semilla fija, hasta alcanzar la fraccion de pacientes del estrato para val_ext.
    """
    grupo = grupos_de_pacientes(sorted(pacientes_con_masa), pares_duplicados)
    miembros: dict[str, list[str]] = defaultdict(list)
    for p, g in grupo.items():
        miembros[g].append(p)
    estrato = {g: any(pacientes_con_masa[p] for p in m) for g, m in miembros.items()}
    rng = np.random.default_rng(semilla)
    rol: dict[str, str] = {}
    for con_masa in (True, False):
        gs = sorted(g for g, e in estrato.items() if e == con_masa)
        n_pac = sum(len(miembros[g]) for g in gs)
        objetivo = int(round(fraccion_val * n_pac))
        en_val = 0
        for g in [gs[i] for i in rng.permutation(len(gs))]:
            lado = "val_ext" if en_val < objetivo else "test_ext"
            en_val += len(miembros[g]) if lado == "val_ext" else 0
            for p in miembros[g]:
                rol[p] = lado
    return rol


def comprobar_particion(rol: dict[str, str], pares_duplicados=DUPLICADOS_TCIA) -> None:
    """Falla si un duplicado esta partido o hay roles raros (no hay solapes por construccion: dict)."""
    for a, b in pares_duplicados:
        if a in rol and b in rol and rol[a] != rol[b]:
            raise RuntimeError(f"Duplicados {a}/{b} en particiones distintas.")
    if not set(rol.values()) <= {"val_ext", "test_ext"}:
        raise RuntimeError("Rol desconocido en la particion.")


def hash_pixeles(ruta: str) -> str:
    import pydicom

    return hashlib.md5(np.ascontiguousarray(pydicom.dcmread(ruta).pixel_array).tobytes()).hexdigest()


def duplicados_por_hash(man, trabajadores: int = 16) -> list[tuple[str, str]]:
    """Pares de pacientes distintos con una imagen MLO de pixeles identicos."""
    ok = man[man.estado == "ok"]
    with ProcessPoolExecutor(max_workers=trabajadores) as pool:
        hashes = list(pool.map(hash_pixeles, ok.ruta_dicom, chunksize=8))
    por_hash: dict[str, set[str]] = defaultdict(set)
    for h, p in zip(hashes, ok["id"]):
        por_hash[h].add(p)
    pares = []
    for ps in por_hash.values():
        ps = sorted(ps)
        pares += [(ps[0], q) for q in ps[1:]]
    return pares


# --- verificacion de coordenadas --------------------------------------------------
def _imagen_cruda(ruta: str) -> np.ndarray:
    import pydicom

    return pydicom.dcmread(ruta).pixel_array.astype(np.float32)


def lado_del_tejido(imagen: np.ndarray) -> str:
    """'L' si el centro de masa de la mama cae en la mitad izquierda, 'R' si en la derecha."""
    pequena = imagen[::8, ::8]
    mama = pequena > (pequena.min() + 0.1 * (pequena.max() - pequena.min()))
    cols = np.nonzero(mama)[1]
    return "L" if cols.mean() < pequena.shape[1] / 2 else "R"


def verificar_coordenadas(man, n: int = 24, semilla: int = SEMILLA) -> dict:
    """Mide si los poligonos caen en la imagen y sobre tejido, en crudo y volteados en horizontal.

    Por caso: fraccion de vertices fuera de la imagen; intensidad media dentro de la mascara dividida
    por la media de la mama, para la mascara tal cual y volteada. Si el volteo fuera necesario, el
    cociente volteado seria el alto. Equilibra lados L/R.
    """
    jsons = {(j["id"], j["lado"]): j for j in leer_jsons()}
    pos = man[(man.estado == "ok") & (man.tipo == "masa")]
    rng = np.random.default_rng(semilla)
    elegidos = []
    for lado in ("L", "R"):
        sub = pos[pos.lado == lado]
        elegidos += [sub.iloc[i] for i in rng.permutation(len(sub))[: (n + 1) // 2]]
    casos = []
    for r in elegidos:
        img = _imagen_cruda(r.ruta_dicom)
        alto, ancho = img.shape
        polis = [p for e, p in jsons[(r.id, r.lado)]["poligonos"] if e == "mass"]
        puntos = np.concatenate(polis)
        fuera = float(((puntos[:, 0] < 0) | (puntos[:, 0] >= ancho) | (puntos[:, 1] < 0) | (puntos[:, 1] >= alto)).mean())
        m = rasterizar(polis, img.shape)
        media_mama = float(img[img > img.min()].mean())
        casos.append({"image_id": r.image_id, "lado": r.lado, "forma": [alto, ancho], "fuera": fuera,
                      "cociente_crudo": float(img[m].mean() / media_mama) if m.any() else float("nan"),
                      "cociente_volteado": float(img[m[:, ::-1]].mean() / media_mama) if m.any() else float("nan"),
                      "lado_tejido": lado_del_tejido(img)})
    crudo = np.array([c["cociente_crudo"] for c in casos])
    volt = np.array([c["cociente_volteado"] for c in casos])
    res = {
        "n_casos": len(casos), "n_L": sum(c["lado"] == "L" for c in casos), "n_R": sum(c["lado"] == "R" for c in casos),
        "fuera_media": float(np.mean([c["fuera"] for c in casos])),
        "casos_con_vertices_fuera": int(sum(c["fuera"] > 0 for c in casos)),
        "cociente_crudo_mediana": float(np.nanmedian(crudo)), "cociente_volteado_mediana": float(np.nanmedian(volt)),
        "casos_donde_volteado_es_mejor": int((volt > crudo).sum()),
        "lado_tejido_coincide": int(sum(c["lado_tejido"] == c["lado"] for c in casos)),
        "casos": casos,
    }
    res["voltear"] = bool(res["casos_donde_volteado_es_mejor"] > 0.5 * len(casos))
    res["ok_sin_voltear"] = bool(res["cociente_crudo_mediana"] > 1.2 and res["casos_donde_volteado_es_mejor"] <= 0.1 * len(casos)
                                 and res["lado_tejido_coincide"] == len(casos))
    return res


def superposiciones(man, destino: Path, n: int = 6, semilla: int = SEMILLA) -> Path:
    """PNG con n superposiciones (poligonos mass en rojo, caja en amarillo), 3 L y 3 R."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    jsons = {(j["id"], j["lado"]): j for j in leer_jsons()}
    pos = man[(man.estado == "ok") & (man.tipo == "masa")]
    rng = np.random.default_rng(semilla + 1)
    filas = []
    for lado in ("L", "R"):
        sub = pos[pos.lado == lado]
        filas += [sub.iloc[i] for i in rng.permutation(len(sub))[: n // 2]]
    fig, ejes = plt.subplots(2, (len(filas) + 1) // 2, figsize=(4.2 * ((len(filas) + 1) // 2), 10), squeeze=False)
    for eje, r in zip(ejes.ravel(), filas):
        img = _imagen_cruda(r.ruta_dicom)
        eje.imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
        for e, p in jsons[(r.id, r.lado)]["poligonos"]:
            if e == "mass":
                eje.plot(*np.vstack([p, p[:1]]).T, color="red", lw=1.5)
        for m in r.masas:
            x0, y0, x1, y1 = m["box"]
            eje.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="yellow", lw=1)
        eje.set_title(f"{r.image_id}  {img.shape[1]}x{img.shape[0]}", fontsize=9)
        eje.axis("off")
    for eje in ejes.ravel()[len(filas):]:
        eje.axis("off")
    fig.suptitle("TOMPEI-CMMD: poligonos mass (rojo) y cajas (amarillo) sobre el DICOM sin voltear", fontsize=11)
    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=90)
    plt.close(fig)
    return destino


# --- cache --------------------------------------------------------------------------
def _decodificar(trabajo):
    """DICOM -> imagen normalizada reducida (uint16) y mascara reducida (PNG). Devuelve metadatos."""
    import cv2

    from massfeat.detection.patches import _normalise

    ruta, salida, mascara_png, poligonos, lado_largo = trabajo
    try:
        img = _imagen_cruda(ruta)
        alto, ancho = img.shape
        escala = lado_largo / max(alto, ancho)
        tam = (int(round(ancho * escala)), int(round(alto * escala)))
        pequena = cv2.resize(_normalise(img), tam, interpolation=cv2.INTER_AREA)
        np.save(salida, (pequena * 65535).astype(np.uint16))
        if mascara_png:
            m = rasterizar([np.asarray(p) for p in poligonos], img.shape).astype(np.uint8) * 255
            cv2.imwrite(mascara_png, (cv2.resize(m, tam, interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8) * 255)
        return {"image_id": Path(salida).stem, "problema": ""}
    except Exception as exc:  # noqa: BLE001 - se informa en el indice
        return {"image_id": Path(salida).stem, "problema": f"{type(exc).__name__}: {exc}"}


def construir_cache(man, salida: Path, trabajadores: int = 24, lado_largo: int = LADO_LARGO,
                    rehacer: bool = False):
    """Escribe imagenes, mascaras e `index.csv`. Devuelve el indice (DataFrame)."""
    import pandas as pd

    (salida / "masks").mkdir(parents=True, exist_ok=True)
    jsons = {(j["id"], j["lado"]): j for j in leer_jsons()}
    ok = man[man.estado == "ok"]
    trabajos = []
    for r in ok.itertuples():
        polis = [p.tolist() for e, p in jsons[(r.id, r.lado)]["poligonos"] if e == "mass"] if r.tipo == "masa" else []
        npy = salida / f"{r.image_id}.npy"
        if not rehacer and npy.exists() and (r.tipo != "masa" or (salida / "masks" / f"{r.image_id}.png").exists()):
            continue
        trabajos.append((r.ruta_dicom, str(npy), str(salida / "masks" / f"{r.image_id}.png") if polis else "",
                         polis, lado_largo))
    print(f"{len(ok)} imagenes emparejadas, {len(trabajos)} por decodificar", flush=True)
    with ProcessPoolExecutor(max_workers=trabajadores) as pool:
        for i, res in enumerate(pool.map(_decodificar, trabajos, chunksize=4), start=1):
            if res["problema"]:
                raise RuntimeError(f"{res['image_id']}: {res['problema']}")
            if i % 200 == 0:
                print(f"  {i}/{len(trabajos)}", flush=True)
    filas = []
    for r in ok.itertuples():  # los metadatos se recalculan del fichero y del DICOM: la reanudacion no pierde nada
        pequena = np.load(salida / f"{r.image_id}.npy", mmap_mode="r")
        h, w = pequena.shape
        escala = lado_largo / max(r.alto, r.ancho)
        cociente = float("nan")  # auditoria: intensidad media bajo la mascara / media de la mama
        if r.tipo == "masa":
            import cv2

            m = cv2.imread(str(salida / "masks" / f"{r.image_id}.png"), 0) > 0
            cociente = float(pequena[m].mean() / max(float(pequena[np.asarray(pequena) > 0].mean()), 1.0)) if m.any() else 0.0
        filas.append({"image_id": r.image_id, "study_id": r.id, "role": r.role,
                      "laterality": "LEFT" if r.lado == "L" else "RIGHT", "view_position": "MLO",
                      "breast_density": r.densidad, "height": r.alto, "width": r.ancho, "scale": escala,
                      "cache_h": h, "cache_w": w, "masses": json.dumps(r.masas), "n_masses": len(r.masas),
                      "is_positive": len(r.masas) > 0, "neg_kind": r.tipo, "classification": r.clasificacion,
                      "other_findings": ",".join(e for e in r.etiquetas if e != "mass"),
                      "mass_area_px": r.area_masa_px, "dup_group": r.grupo_dup, "lat_corrected": r.lat_corregida, "mask_tissue_ratio": cociente,
                      "tissue_side_ok": lado_del_tejido(np.asarray(pequena)) == r.lado})
    idx = pd.DataFrame(filas)
    idx.to_csv(salida / "index.csv", index=False)
    return idx


# --- orquestacion ----------------------------------------------------------------------
def preparar(salida: Path = SALIDA, limite: int | None = None,
             trabajadores: int = 24, con_cache: bool = True, overlays: Path | None = None,
             hash_duplicados: bool = True, rehacer: bool = False) -> dict:
    import pandas as pd

    man, informe = construir_manifiesto(limite=limite)
    print("emparejamiento:", json.dumps(informe, ensure_ascii=False), flush=True)
    anadir_cajas(man)

    # La particion se calcula sobre todos los pacientes con candidatas utilizables segun hoja y JSON,
    # no sobre las descargadas: asi no cambia mientras acaba la descarga.
    utiles = man[~man.estado.isin(["sin_fila_en_hoja", "excluida_exclusion", "excluida_invisible"])]
    con_masa = utiles.groupby("id").tipo.agg(lambda t: bool((t == "masa").any())).to_dict()
    pares = list(DUPLICADOS_TCIA)
    if hash_duplicados:
        extra = duplicados_por_hash(man, trabajadores)
        print(f"duplicados por hash entre pacientes (MLO descargadas): {extra}", flush=True)
        pares += [p for p in extra if p not in pares]
    rol = particionar(con_masa, pares)
    comprobar_particion(rol, pares)
    grupo = grupos_de_pacientes(sorted(con_masa), pares)
    man["role"] = man["id"].map(rol)
    man["grupo_dup"] = man["id"].map(grupo)

    ver = verificar_coordenadas(man) if (man.estado == "ok").any() else None
    if ver:
        resumen = {k: v for k, v in ver.items() if k != "casos"}
        print("coordenadas:", json.dumps(resumen, ensure_ascii=False), flush=True)
        DIARIO.mkdir(parents=True, exist_ok=True)
        (DIARIO / "tompei_coordenadas.json").write_text(json.dumps(ver, indent=1, ensure_ascii=False))
        if overlays:
            print("superposiciones:", superposiciones(man, overlays), flush=True)
        if not ver["ok_sin_voltear"]:
            raise RuntimeError("Las coordenadas no cuadran sin voltear; revisar antes de rasterizar y cachear.")

    uso = man[(man.estado == "ok")]
    cuentas = {}
    for r, g in uso.groupby("role"):
        cuentas[r] = {"imagenes_mlo": len(g), "con_masa": int((g.tipo == "masa").sum()),
                      "sin_masa": int((g.tipo != "masa").sum()), "masas": int(g.masas.map(len).sum()),
                      "pacientes": g["id"].nunique(), "negativas_normal": int((g.tipo == "normal").sum()),
                      "negativas_otros": int((g.tipo == "otros_hallazgos").sum())}
    print("cuentas:", json.dumps(cuentas, ensure_ascii=False), flush=True)
    resultado = {"informe": informe, "cuentas": cuentas, "coordenadas": ver and {k: v for k, v in ver.items() if k != "casos"}}
    if con_cache and len(uso):
        idx = construir_cache(man, salida, trabajadores, rehacer=rehacer)
        resultado["lado_tejido_no_coincide"] = int((~idx.tissue_side_ok).sum())
        print("imagenes cuyo tejido cae del lado contrario a la lateralidad:", resultado["lado_tejido_no_coincide"], flush=True)
        bajos = idx[(idx.neg_kind == "masa") & (idx.mask_tissue_ratio < 1.0)]
        resultado["masa_bajo_intensidad_mama"] = bajos.image_id.tolist()
        print(f"imagenes con masa cuya mascara cae sobre intensidad menor que la media de la mama: {len(bajos)}", flush=True)
        resultado["indice"] = str(salida / "index.csv")
        resultado["tamano_caja_cache_px"] = tamano_cajas(idx)
        print("tamanos de caja a 1536:", json.dumps(resultado["tamano_caja_cache_px"]), flush=True)
    return resultado


def tamano_cajas(idx) -> dict:
    """Mediana del lado mayor de la caja (px del cache) por particion; solo describe, sin modelo."""
    out = {}
    for rol, g in idx.groupby("role"):
        lados = []
        for fila in g.itertuples():
            for m in json.loads(fila.masses):
                x0, y0, x1, y1 = (v * fila.scale for v in m["box"])
                lados.append(max(x1 - x0, y1 - y0))
        if lados:
            out[rol] = {"n": len(lados), "mediana_lado_mayor": float(np.median(lados)),
                        "p10": float(np.percentile(lados, 10)), "p90": float(np.percentile(lados, 90))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=SALIDA)
    ap.add_argument("--limite", type=int, default=None, help="solo los N primeros pacientes (prueba)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--sin-cache", action="store_true")
    ap.add_argument("--sin-hash", action="store_true")
    ap.add_argument("--rehacer", action="store_true")
    ap.add_argument("--overlays", type=Path, default=DIARIO / "tompei_overlays.png")
    a = ap.parse_args(argv)
    res = preparar(a.out, a.limite, a.workers, not a.sin_cache, a.overlays, not a.sin_hash, a.rehacer)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
