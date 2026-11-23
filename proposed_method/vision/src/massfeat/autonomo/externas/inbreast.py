"""D4: tercera base digital externa, INbreast (copia de Kaggle `ramanathansp20/inbreast-dataset`, la que declara MassSeg).

[INbreast: permiso en tramite] (REGLAS.md, regla 4): las cifras no entran en documentos finales hasta que Pablo lo confirme.

INbreast (Moreira et al., Acad. Radiol. 2012): 410 mamografias digitales (DICOM de 16 bits, CC y MLO) de 108 identificadores de
paciente, con contornos dibujados en OsiriX y exportados a XML (un plist por imagen; cada ROI lleva su tipo en `Name`).

- **masa**: imagen con al menos un ROI `Mass` de 3 o mas puntos. La mascara es la union de sus ROI `Mass` (los demas tipos de
  la misma imagen no entran en la mascara).
- **normal** (sin masa): imagen sin XML o cuyo XML solo trae calcificaciones (`Calcification`, `Cluster`).
- **excluida**: imagen sin masa con otro hallazgo que un detector de masas podria marcar con razon (region espiculada,
  distorsion, asimetria) o con un ROI de tipo no reconocido.

Particion por paciente 30 % `val_ext` / 70 % `test_ext` (bloqueada), estratificada por tener masa, semilla fija. Misma cache
que TOMPEI y CDD-CESM (lado largo 1.536 px, uint16 normalizado, mascaras PNG, `index.csv` con las mismas columnas).
`predecir`, `cargar` y `conjuntos` tienen la misma interfaz que en `cdd_cesm.py`.

    python -m massfeat.autonomo.externas.inbreast preparar
    python -m massfeat.autonomo.externas.inbreast predecir --out $E/exp059_inbreast --gpu 2
    python -m massfeat.autonomo.externas.inbreast predecir --out $E/exp059_inbreast/ev10 --gpu 2 --detectores exp017_... exp042_...
"""
from __future__ import annotations

import argparse
import json
import os
import plistlib
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from massfeat.autonomo.externas import tompei_cmmd as T

RAIZ = T.DATOS / "INbreast_kaggle" / "INbreast Release 1.0"
SALIDA = T.DATOS / "derived" / "inbreast_1536"
EXP041 = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp041_factores_digital")
SEMILLA = 20261116
TIPOS_CALCIFICACION = ("calcification", "calcifications", "cluster")


# --- anotaciones ----------------------------------------------------------------------------------
def _puntos(textos: list[str]) -> np.ndarray:
    """['(x, y)', ...] de OsiriX -> matriz (n, 2) de x (columna), y (fila) en pixeles."""
    return np.array([[float(v) for v in t.strip("() ").split(",")[:2]] for t in textos], np.float64).reshape(-1, 2)


def leer_xml(ruta: str | Path) -> list[tuple[str, np.ndarray]]:
    """ROI de un XML de INbreast como (tipo en minusculas, puntos). Sin archivo: lista vacia."""
    if not ruta or not Path(ruta).exists():
        return []
    with open(ruta, "rb") as f:
        d = plistlib.load(f)
    return [(str(r.get("Name", "")).strip().lower(), _puntos(r.get("Point_px", []))) for im in d["Images"] for r in im["ROIs"]]


def poligonos_masa(rois: list[tuple[str, np.ndarray]]) -> list[np.ndarray]:
    return [p for n, p in rois if n == "mass" and len(p) >= 3]


def clasificar(rois: list[tuple[str, np.ndarray]]) -> str:
    """'masa', 'normal' o el motivo de exclusion (ver el encabezado del modulo)."""
    if poligonos_masa(rois):
        return "masa"
    if all(n in TIPOS_CALCIFICACION for n, _ in rois):
        return "normal"
    return "excl_otro_hallazgo_sin_masa"


def seleccionar(raiz: Path = RAIZ):
    """Manifiesto: una fila por DICOM con paciente, lado, vista, BI-RADS, densidad y clase (`tipo`)."""
    import pandas as pd

    hoja = pd.read_csv(raiz / "INbreast.csv", sep=";", dtype=str).set_index("File Name")
    filas = []
    for f in sorted((raiz / "AllDICOMs").glob("*.dcm")):
        num, pac, _, lado, vista = f.stem.split("_")[:5]
        xml = raiz / "AllXML" / f"{num}.xml"
        h = hoja.loc[num] if num in hoja.index else {}
        filas.append({"image_id": num, "id": pac, "lado": lado, "vista": "MLO" if vista.startswith("ML") else vista,
                      "densidad": str(h.get("ACR", "")).strip(), "birads": str(h.get("Bi-Rads", "")).strip(),
                      "tipo": clasificar(leer_xml(xml)), "ruta": str(f), "xml": str(xml) if xml.exists() else ""})
    return pd.DataFrame(filas)


# --- cache ----------------------------------------------------------------------------------------
def _decodificar(trabajo):
    import cv2

    from massfeat.detection.patches import _normalise

    ruta, salida, mascara_png, xml, nombre, lado, lado_largo = trabajo
    img = T._imagen_cruda(ruta)
    alto, ancho = img.shape
    escala = lado_largo / max(alto, ancho)
    tam = (int(round(ancho * escala)), int(round(alto * escala)))
    pequena = cv2.resize(_normalise(img), tam, interpolation=cv2.INTER_AREA)
    np.save(salida, (pequena * 65535).astype(np.uint16))
    masas, area = [], 0
    if mascara_png:
        m = T.rasterizar(poligonos_masa(leer_xml(xml)), img.shape)
        cv2.imwrite(mascara_png, (cv2.resize(m.astype(np.uint8) * 255, tam, interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8) * 255)
        masas = [{"box": c, "lesion_id": f"{nombre}_{k + 1}"} for k, c in enumerate(T.cajas_de_mascara(m))]
        area = int(m.sum())
    return {"image_id": nombre, "height": alto, "width": ancho, "scale": escala, "cache_h": tam[1], "cache_w": tam[0], "masses": json.dumps(masas),
            "n_masses": len(masas), "mass_area_px": area, "tissue_side_ok": T.lado_del_tejido(pequena) == lado}


def preparar(salida: Path = SALIDA, trabajadores: int = 24) -> dict:
    import pandas as pd

    man = seleccionar()
    cuentas = man.tipo.value_counts().to_dict()
    uso = man[man.tipo.isin(["masa", "normal"])].reset_index(drop=True)
    # La particion se calcula sobre TODOS los pacientes (tambien los de imagenes excluidas): no depende del filtro.
    con_masa = {p: bool((g.tipo == "masa").any()) for p, g in man.groupby("id")}
    rol = T.particionar(con_masa, pares_duplicados=(), semilla=SEMILLA)
    (salida / "masks").mkdir(parents=True, exist_ok=True)
    trabajos = [(r.ruta, str(salida / f"{r.image_id}.npy"), str(salida / "masks" / f"{r.image_id}.png") if r.tipo == "masa" else "", r.xml, r.image_id,
                 r.lado, T.LADO_LARGO) for r in uso.itertuples()]
    with ProcessPoolExecutor(max_workers=trabajadores) as pool:
        meta = pd.DataFrame(list(pool.map(_decodificar, trabajos, chunksize=4)))
    idx = uso.merge(meta, on="image_id")
    idx = idx.assign(study_id=idx.id, role=idx.id.map(rol), laterality=idx.lado.map({"L": "LEFT", "R": "RIGHT"}), view_position=idx.vista,
                     breast_density=idx.densidad, is_positive=idx.n_masses > 0, neg_kind=idx.tipo, classification=idx.birads, machine="")
    cols = ["image_id", "study_id", "role", "laterality", "view_position", "breast_density", "height", "width", "scale", "cache_h", "cache_w", "masses",
            "n_masses", "is_positive", "neg_kind", "classification", "machine", "mass_area_px", "tissue_side_ok"]
    idx[cols].to_csv(salida / "index.csv", index=False)
    man.assign(role=man.id.map(rol)).to_csv(salida / "manifiesto.csv", index=False)
    por_rol = {r: {"imagenes": len(g), "con_masa": int(g.is_positive.sum()), "masas": int(g.n_masses.sum()), "pacientes": int(g.study_id.nunique())}
               for r, g in idx.groupby("role")}
    fuga = set(idx[idx.role == "val_ext"].study_id) & set(idx[idx.role == "test_ext"].study_id)
    if fuga:
        raise RuntimeError(f"pacientes en las dos particiones: {sorted(fuga)[:5]}")
    res = {"seleccion": cuentas, "por_rol": por_rol, "sin_caja_tras_filtro": int(((idx.neg_kind == "masa") & (idx.n_masses == 0)).sum()),
           "lado_tejido_no_coincide": int((~idx.tissue_side_ok).sum()), "indice": str(salida / "index.csv")}
    (salida / "preparar.json").write_text(json.dumps(res, indent=1))
    print("TERMINADO preparar", json.dumps(res), flush=True)
    return res


# --- cascada y evaluacion (solo val_ext) ----------------------------------------------------------
def _ventanas_inbreast(job):
    """Ventanas (imagen, mascara de masas) de varias cajas desde el DICOM original y los ROI `Mass` del XML."""
    from massfeat.autonomo import cascada_val as C
    from massfeat.detection.patches import _normalise

    ruta, xml, cajas, tam, contexto = job
    cruda = T._imagen_cruda(ruta)
    union = T.rasterizar(poligonos_masa(leer_xml(xml)), cruda.shape).astype(np.uint8)
    return C.cortar_ventanas(_normalise(cruda), union, cajas, tam, contexto)


def cascada(filas, device: str, workers: int = 16):
    from massfeat.autonomo.externas import evaluar_campeon as E

    class CascadaINbreast(E.CascadaExterna):
        _funcion_ventanas = staticmethod(_ventanas_inbreast)

    dcm = {f.stem.split("_")[0]: str(f) for f in (RAIZ / "AllDICOMs").glob("*.dcm")}
    rutas = {}
    for r in E._registros(filas):
        i = str(r["image_id"])
        rutas[r["image_id"]] = {"dicom": dcm[i], "json": str(RAIZ / "AllXML" / f"{i}.xml") if int(r["n_masses"]) > 0 else ""}
    return CascadaINbreast(filas, SALIDA, rutas, device=device, workers=workers, max_entradas=20000)


def predecir(out: Path, detectores: list[str], device: str) -> None:
    """Campeon (12 miembros, parametros de CBIS, reajuste con mascara) y cada detector suelto en INbreast `val_ext`."""
    from detmax import refine

    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo import factores_digital as F
    from massfeat.autonomo import roles as R
    from massfeat.autonomo.externas import evaluar_campeon as E
    from massfeat.detection import detector, ensemble

    filas = E.cargar_filas(SALIDA)
    out.mkdir(parents=True, exist_ok=True)
    (out / R.carpeta_pred()).mkdir(exist_ok=True)
    E.exigir_val_ext(filas)
    en_disco = {d["nombre"]: d for d in F.detectores_en_disco()}
    for n in detectores:  # mismas claves que exp041/pred: `val` (CBIS, para Platt) y `val_ext`
        f = out / R.carpeta_pred() / f"{n}.npz"
        if not f.exists():
            t0 = time.time()
            ext = ensemble.predict_tta(F._modelo(en_disco[n], device), detector.DetectionDataset(SALIDA, E._registros(filas), train=False), device, True)
            ensemble._save(f, {"test_ext": ext} if R.en_prueba() else {"val": ensemble._load(EXP041 / "pred" / f"{n}.npz")["val"], "val_ext": ext})
            print(f"[{n}] {time.time() - t0:.0f} s", flush=True)
    if not detectores and not E.ruta_pred(out).exists():
        par = E.parametros_campeon()
        fusion = E.fusionar(E.miembros_en_disco(par["members"], filas, out, SALIDA, device), par)
        cv = cascada(filas, device)
        mb = C.mascaras_de_cajas(fusion, cv, C.CONTEXTO_REPORTE, True, 0.5, C.TOP_K_REAJUSTE)
        E.guardar_preds(E.ruta_pred(out), refine.apply(mb, par["alpha"], par["beta"]), filas.image_id)
    print("TERMINADO predecir", flush=True)


def cargar(out: Path, device: str = "cuda", workers: int = 16):
    """(cv, preds del campeon, gts, pacientes por imagen) de `val_ext` de INbreast."""
    from massfeat.autonomo.externas import evaluar_campeon as E

    filas = E.cargar_filas(SALIDA)
    cv = cascada(filas, device, workers)
    if [str(x) for x in np.load(E.ruta_pred(out))["ids"]] != [str(x) for x in filas.image_id]:
        raise RuntimeError(f"{E.ruta_pred(out).name} no esta alineado con las filas del indice")
    return cv, E.cargar_preds(E.ruta_pred(out)), cv.datos["gts"], filas.study_id.to_numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["preparar", "predecir"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--detectores", nargs="*", default=[])
    ap.add_argument("--rol", choices=["val", "test"], default="val", help="test (solo `predecir`): exige estado/PRUEBA_DESBLOQUEADA")
    a = ap.parse_args(argv)
    from massfeat.autonomo import roles as R

    R.activar(a.rol)
    if a.orden == "preparar":
        preparar()
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    predecir(a.out, a.detectores, "cuda:0")


if __name__ == "__main__":
    main()
