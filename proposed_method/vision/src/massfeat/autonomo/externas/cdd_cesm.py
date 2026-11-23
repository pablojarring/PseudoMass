"""H-6: segunda base digital externa, CDD-CESM (imagenes de baja energia), para confirmar H4 sin tocar `test_ext`.

CDD-CESM (Khaled et al., Sci Data 2022; TCIA, CC BY 4.0): 326 pacientes, 1.003 imagenes de baja energia (equivalentes a
mamografia digital; JPG de 8 bits, CC y MLO) con segmentaciones dibujadas a mano.
Equipo: segun el articulo (Khaled et al. 2022, doi:10.1038/s41597-022-01238-0, Methods, "Description of dataset") se usaron dos maquinas,
"GE Healthcare Senographe DS and Hologic Selenia Dimensions Mammography Systems", para el conjunto entero y sin decir cual es cada imagen;
no consta por imagen en los archivos (solo el codigo `Machine` de la hoja, sin leyenda). Ver docs/r1_equipo_densidad.md.
Las regiones del CSV no llevan tipo de hallazgo, asi que solo se usan imagenes donde el tipo es inequivoco:

- **masa**: imagen de baja energia que figura en la hoja `mass_description`, en ninguna otra hoja de hallazgos
  (calcificaciones, distorsion, asimetria, postoperatorio, quimioterapia), con un solo hallazgo descrito (sin `$`),
  que no sea un ganglio intramamario (IMLN: no es una masa en el vocabulario de CBIS) y con todas sus regiones
  rasterizables (poligono, elipse o circulo). La mascara es la union de sus regiones.
- **normal**: imagen de baja energia con seguimiento `Normal`, sin regiones y fuera de todas las hojas de hallazgos.
- El resto se excluye (se informa cuantas y por que).

Particion por paciente 30 % `val_ext` / 70 % `test_ext` (bloqueada), estratificada por tener masa, semilla fija.
Misma cache que TOMPEI (lado largo 1.536 px, uint16 normalizado, mascaras PNG, `index.csv` con las mismas columnas).

    python -m massfeat.autonomo.externas.cdd_cesm preparar
    python -m massfeat.autonomo.externas.cdd_cesm predecir --out $E/exp047_cdd_cesm --gpu 2 --detectores exp017_... exp042_...
    python -m massfeat.autonomo.externas.cdd_cesm conjuntos --out $E/exp047_cdd_cesm --gpu 2 --conjunto E_V=a,b E_V10=...
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from massfeat.autonomo.externas import tompei_cmmd as T

RAIZ = T.DATOS / "CDD-CESM"
IMAGENES = RAIZ / "raw" / "PKG - CDD-CESM" / "CDD-CESM" / "Low energy images of CDD-CESM"
HOJA = RAIZ / "Radiology-manual-annotations.xlsx"
REGIONES = RAIZ / "Radiology_hand_drawn_segmentations_v2.csv"
SALIDA = T.DATOS / "derived" / "cdd_cesm_1536"
EXP041 = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments/exp041_factores_digital")
SEMILLA = 20261113
HOJAS_OTROS = ("distortion", "postoperative", "postneoajuvant chemotherapy", "asymmetry", "calcifications")
FORMAS = ("polygon", "ellipse", "circle")


# --- anotaciones ----------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def leer_regiones(ruta: str = str(REGIONES)) -> dict[str, list[dict]]:
    """nombre de imagen (sin extension ni espacios) -> lista de formas del CSV (formato VIA)."""
    import pandas as pd

    c = pd.read_csv(ruta)
    out: dict[str, list[dict]] = {}
    for nombre, forma in zip(c["#filename"], c["region_shape_attributes"]):
        f = json.loads(forma)
        if f:
            out.setdefault(Path(nombre).stem.strip(), []).append(f)
    return out


def mascara_regiones(formas: list[dict], forma_img: tuple[int, int]) -> np.ndarray:
    """Union de poligonos, elipses y circulos como mascara bool. Lanza ValueError con una forma no admitida."""
    import cv2

    m = np.zeros(forma_img, np.uint8)
    for f in formas:
        if f["name"] == "polygon":
            pts = np.stack([f["all_points_x"], f["all_points_y"]], 1)
            if len(pts) >= 3:
                cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        elif f["name"] == "ellipse":
            ang = float(np.degrees(f.get("theta", 0.0)))
            cv2.ellipse(m, (int(round(f["cx"])), int(round(f["cy"]))), (int(round(f["rx"])), int(round(f["ry"]))), ang, 0, 360, 1, -1)
        elif f["name"] == "circle":
            cv2.circle(m, (int(round(f["cx"])), int(round(f["cy"]))), int(round(f["r"])), 1, -1)
        else:
            raise ValueError(f"forma no admitida: {f['name']}")
    return m.astype(bool)


def clasificar(fila: dict, en_masa: bool, en_otros: bool, hallazgo_masa: str, formas: list[dict]) -> str:
    """'masa', 'normal' o el motivo de exclusion de una imagen de baja energia (ver el encabezado del modulo)."""
    if en_masa:
        if en_otros:
            return "excl_masa_con_otros_hallazgos"
        if "$" in hallazgo_masa:
            return "excl_masa_varios_hallazgos"
        if "IMLN" in hallazgo_masa.upper():
            return "excl_ganglio_intramamario"
        if not formas:
            return "excl_masa_sin_region"
        if any(f["name"] not in FORMAS for f in formas):
            return "excl_forma_no_admitida"
        return "masa"
    if str(fila["patologia"]).strip() == "Normal" and not en_otros and not formas:
        return "normal"
    return "excl_otros"


def seleccionar():
    """Manifiesto de las imagenes de baja energia con su clase (`tipo`) y la ruta del JPG."""
    import pandas as pd

    hojas = pd.read_excel(HOJA, sheet_name=None)
    limpio = lambda s: s.astype(str).str.strip()  # noqa: E731
    a = hojas["all"]
    a = a[a.Type == "DM"].assign(n=limpio(a.Image_name))
    otros = set().union(*[set(limpio(hojas[h].Image_name)) for h in HOJAS_OTROS])
    m = hojas["mass_description"]
    hall = dict(zip(limpio(m.Image_name), m.Findings.astype(str)))
    archivos = {f.stem.strip(): f for f in IMAGENES.glob("*.jpg")}
    reg = leer_regiones()
    filas = []
    for r in a.itertuples():
        f = {"patologia": a.loc[r.Index, "Pathology Classification/ Follow up"]}
        tipo = clasificar(f, r.n in hall, r.n in otros, hall.get(r.n, ""), reg.get(r.n, []))
        if r.n not in archivos:
            tipo = "excl_sin_archivo"
        filas.append({"image_id": r.n, "id": f"P{int(r.Patient_ID)}", "lado": str(r.Side).strip(), "vista": str(r.View).strip(),
                      "densidad": str(a.loc[r.Index, "Breast density (ACR)"]).strip(), "maquina": int(r.Machine), "patologia": str(f["patologia"]).strip(),
                      "tipo": tipo, "ruta": str(archivos.get(r.n, ""))})
    return pd.DataFrame(filas)


# --- cache ----------------------------------------------------------------------------------------
def _gris(ruta: str) -> np.ndarray:
    import cv2

    return cv2.imread(ruta, cv2.IMREAD_GRAYSCALE).astype(np.float32)


def _decodificar(trabajo):
    import cv2

    from massfeat.detection.patches import _normalise

    ruta, salida, mascara_png, nombre, lado_largo = trabajo
    img = _gris(ruta)
    alto, ancho = img.shape
    escala = lado_largo / max(alto, ancho)
    tam = (int(round(ancho * escala)), int(round(alto * escala)))
    pequena = cv2.resize(_normalise(img), tam, interpolation=cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR)
    np.save(salida, (pequena * 65535).astype(np.uint16))
    masas, area = [], 0
    if mascara_png:
        m = mascara_regiones(leer_regiones()[nombre], img.shape)
        cv2.imwrite(mascara_png, (cv2.resize(m.astype(np.uint8) * 255, tam, interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8) * 255)
        masas = [{"box": c, "lesion_id": f"{nombre}_{k + 1}"} for k, c in enumerate(T.cajas_de_mascara(m))]
        area = int(m.sum())
    return {"image_id": nombre, "height": alto, "width": ancho, "scale": escala, "cache_h": tam[1], "cache_w": tam[0], "masses": json.dumps(masas),
            "n_masses": len(masas), "mass_area_px": area, "tissue_side_ok": T.lado_del_tejido(pequena) == nombre.split("_")[1]}


def preparar(salida: Path = SALIDA, trabajadores: int = 24) -> dict:
    import pandas as pd

    man = seleccionar()
    cuentas = man.tipo.value_counts().to_dict()
    uso = man[man.tipo.isin(["masa", "normal"])].reset_index(drop=True)
    # La particion se calcula sobre TODOS los pacientes (tambien los excluidos): no depende del filtro de imagenes.
    con_masa = {p: bool((g.tipo == "masa").any()) for p, g in man.groupby("id")}
    rol = T.particionar(con_masa, pares_duplicados=(), semilla=SEMILLA)
    (salida / "masks").mkdir(parents=True, exist_ok=True)
    trabajos = [(r.ruta, str(salida / f"{r.image_id}.npy"), str(salida / "masks" / f"{r.image_id}.png") if r.tipo == "masa" else "", r.image_id, T.LADO_LARGO)
                for r in uso.itertuples()]
    with ProcessPoolExecutor(max_workers=trabajadores) as pool:
        meta = pd.DataFrame(list(pool.map(_decodificar, trabajos, chunksize=4)))
    idx = uso.merge(meta, on="image_id")
    idx = idx.assign(study_id=idx.id, role=idx.id.map(rol), laterality=idx.lado.map({"L": "LEFT", "R": "RIGHT"}), view_position=idx.vista,
                     breast_density=idx.densidad, is_positive=idx.n_masses > 0, neg_kind=idx.tipo, classification=idx.patologia, machine=idx.maquina)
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
def _ventanas_cesm(job):
    """Ventanas (imagen, mascara de masas) de varias cajas desde el JPG original y las regiones del CSV."""
    from massfeat.autonomo import cascada_val as C
    from massfeat.detection.patches import _normalise

    ruta, nombre, cajas, tam, contexto = job
    cruda = _gris(ruta)
    union = mascara_regiones(leer_regiones()[nombre], cruda.shape).astype(np.uint8) if nombre else np.zeros(cruda.shape, np.uint8)
    return C.cortar_ventanas(_normalise(cruda), union, cajas, tam, contexto)


def cascada(filas, device: str, workers: int = 16):
    from massfeat.autonomo.externas import evaluar_campeon as E

    class CascadaCESM(E.CascadaExterna):
        _funcion_ventanas = staticmethod(_ventanas_cesm)

    archivos = {f.stem.strip(): str(f) for f in IMAGENES.glob("*.jpg")}
    rutas = {r["image_id"]: {"dicom": archivos[r["image_id"]], "json": r["image_id"] if int(r["n_masses"]) > 0 else ""} for r in E._registros(filas)}
    return CascadaCESM(filas, SALIDA, rutas, device=device, workers=workers, max_entradas=20000)


def predecir(out: Path, detectores: list[str], device: str) -> None:
    """Campeon (12 miembros, parametros de CBIS, reajuste con mascara) y cada detector suelto en CDD-CESM `val_ext`."""
    from detmax import refine

    from massfeat.autonomo import cascada_val as C
    from massfeat.autonomo.externas import evaluar_campeon as E
    from massfeat.detection import ensemble

    filas = E.cargar_filas(SALIDA)
    out.mkdir(parents=True, exist_ok=True)
    from massfeat.autonomo import roles as R

    (out / R.carpeta_pred()).mkdir(exist_ok=True)
    from massfeat.autonomo import factores_digital as F
    from massfeat.detection import detector

    E.exigir_val_ext(filas)
    en_disco = {d["nombre"]: d for d in F.detectores_en_disco()}  # tambien lee los YAML de este worktree (exp042)
    for n in detectores:  # mismas claves que exp041/pred: `val` (CBIS, para Platt) y `val_ext`
        f = out / R.carpeta_pred() / f"{n}.npz"
        if not f.exists():
            t0 = time.time()
            ext = ensemble.predict_tta(F._modelo(en_disco[n], device), detector.DetectionDataset(SALIDA, E._registros(filas), train=False), device, True)
            # en prueba solo `test_ext`: Platt llega congelado y no se toca la validacion
            ensemble._save(f, {"test_ext": ext} if R.en_prueba() else {"val": ensemble._load(EXP041 / "pred" / f"{n}.npz")["val"], "val_ext": ext})
            print(f"[{n}] {time.time() - t0:.0f} s", flush=True)
    if not E.ruta_pred(out).exists():
        par = E.parametros_campeon()
        fusion = E.fusionar(E.miembros_en_disco(par["members"], filas, out, SALIDA, device), par)
        cv = cascada(filas, device)
        mb = C.mascaras_de_cajas(fusion, cv, C.CONTEXTO_REPORTE, True, 0.5, C.TOP_K_REAJUSTE)
        E.guardar_preds(E.ruta_pred(out), refine.apply(mb, par["alpha"], par["beta"]), filas.image_id)
    print("TERMINADO predecir", flush=True)


def cargar(out: Path, device: str = "cuda", workers: int = 16):
    """(cv, preds del campeon, gts, pacientes por imagen) de `val_ext` de CDD-CESM."""
    from massfeat.autonomo.externas import evaluar_campeon as E

    filas = E.cargar_filas(SALIDA)
    cv = cascada(filas, device, workers)
    if list(np.load(E.ruta_pred(out))["ids"]) != filas.image_id.tolist():
        raise RuntimeError(f"{E.ruta_pred(out).name} no esta alineado con las filas del indice")
    return cv, E.cargar_preds(E.ruta_pred(out)), cv.datos["gts"], filas.study_id.to_numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orden", choices=["preparar", "predecir", "conjuntos"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--detectores", nargs="*", default=[])
    ap.add_argument("--conjunto", nargs="*", default=[], help="nombre=det1,det2,...")
    ap.add_argument("--salida", default="conjuntos.json", help="conjuntos: nombre del JSON dentro de --out")
    ap.add_argument("--rol", choices=["val", "test"], default="val", help="test (solo `predecir`): exige estado/PRUEBA_DESBLOQUEADA")
    a = ap.parse_args(argv)
    from massfeat.autonomo import roles as R

    R.activar(a.rol)
    if a.rol == "test" and a.orden != "predecir":
        raise SystemExit("--rol test solo vale para `predecir`; las cifras de prueba las calcula scripts/prueba_unica.sh")
    if a.orden == "preparar":
        preparar()
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.orden == "predecir":
        predecir(a.out, a.detectores, "cuda:0")
        return
    from massfeat.autonomo import factores_digital as F

    conjuntos = {c.split("=")[0]: c.split("=")[1].split(",") for c in a.conjunto}
    if a.salida != "conjuntos.json" and (a.out / a.salida).exists():
        raise SystemExit(f"{a.out / a.salida} ya existe: usa otro --salida")
    F.evaluar_conjuntos(a.out, conjuntos, "cuda:0", externas={"cesm_val_ext": ("val_ext",) + cargar(a.out, "cuda:0")}, salida=a.salida)
    print("TERMINADO conjuntos", flush=True)


if __name__ == "__main__":
    main()
