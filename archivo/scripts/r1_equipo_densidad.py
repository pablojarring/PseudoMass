"""R1.3 y R1.5 de `docs/revision_capitulo.md`: metadatos de equipo (encabezados DICOM) y estratificacion por densidad.

Analisis descriptivo y de robustez; NO elige nada. Solo lee roles de entrenamiento y validacion:
VinDr `train`/`val`, CBIS `train`/`val`, y `val_ext` de TOMPEI-CMMD, CDD-CESM e INbreast. Antes de abrir cualquier archivo
se filtra por rol (`exigir_roles`); `test`, `test_ext` y `test` de VinDr no se abren ni se imprimen.

Uso:  python scripts/r1_equipo_densidad.py equipo|densidad
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

DATOS = Path("/home/pdjarrin/Datasets")
DER = DATOS / "derived"
EXP = Path("/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/outputs/experiments")
SALIDA = EXP / "exp061_r1_equipo_densidad"
FIG = Path("/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/diario/2026-11-17")
SAML = EXP / "exp057_prueba_unica_saml" / "val"
TABLA_TOMPEI = EXP / "exp056_descripcion_tompei" / "tabla_tompei.csv"
VINDR = DATOS / "physionet.org/files/vindr-mammo/1.0.0/images"
CAMPOS = ["Manufacturer", "ManufacturerModelName", "PhotometricInterpretation", "BitsStored", "PresentationLUTShape",
          "PixelSpacing", "ImagerPixelSpacing"]


class ErrorRol(RuntimeError):
    pass


def exigir_roles(df: pd.DataFrame, permitidos: set[str]) -> pd.DataFrame:
    """Devuelve solo las filas permitidas; falla si el resultado queda vacio. Se llama antes de construir rutas."""
    out = df[df.role.isin(permitidos)].reset_index(drop=True)
    if out.empty or set(out.role) - permitidos:
        raise ErrorRol(f"roles no permitidos o vacio: {sorted(set(out.role))}")
    return out


def _ps(v) -> str:
    try:
        return "x".join(f"{float(x):.4g}" for x in v)
    except Exception:
        return ""


def cabecera(ruta: str) -> dict:
    import pydicom

    try:
        d = pydicom.dcmread(ruta, stop_before_pixels=True, force=True)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:80]}
    g = lambda k: getattr(d, k, "")  # noqa: E731
    return {"Manufacturer": str(g("Manufacturer")).strip(), "ManufacturerModelName": str(g("ManufacturerModelName")).strip(),
            "PhotometricInterpretation": str(g("PhotometricInterpretation")), "BitsStored": g("BitsStored"),
            "PresentationLUTShape": str(g("PresentationLUTShape")), "PixelSpacing": _ps(g("PixelSpacing") or []),
            "ImagerPixelSpacing": _ps(g("ImagerPixelSpacing") or []), "SeriesInstanceUID": str(g("SeriesInstanceUID")),
            "SecondaryCaptureDeviceManufacturer": str(g("SecondaryCaptureDeviceManufacturer")), "DetectorType": str(g("DetectorType"))}


def leer(rutas: dict[str, str]) -> pd.DataFrame:
    with ThreadPoolExecutor(16) as ex:
        cab = list(ex.map(cabecera, rutas.values()))
    return pd.DataFrame([{"image_id": k, **c} for k, c in zip(rutas, cab)])


def rutas_vindr() -> tuple[dict, dict]:
    idx = pd.read_csv(DER / "vindr_detection_1280" / "index.csv", keep_default_na=False)
    idx = exigir_roles(idx, {"train", "val"})
    assert set(idx.official_split) == {"training"}
    return {r.image_id: str(VINDR / r.study_id / f"{r.image_id}.dicom") for r in idx.itertuples()}, idx.role.value_counts().to_dict()


def rutas_cbis() -> tuple[dict, dict]:
    idx = pd.read_csv(DER / "cbis_detection_1536" / "index.csv", keep_default_na=False)
    idx = exigir_roles(idx, {"train", "val"})
    out = {}
    for r in idx.itertuples():
        carpeta = DATOS / "CBIS-DDSM" / f"Mass-Training_{r.image_id}"  # solo la serie de la mamografia completa, no las `_1`
        f = sorted(carpeta.rglob("*.dcm"))
        if f:
            out[r.image_id] = str(f[0])
    return out, idx.role.value_counts().to_dict()


def rutas_inbreast() -> tuple[dict, dict]:
    idx = pd.read_csv(DER / "inbreast_1536" / "index.csv", keep_default_na=False)
    idx = exigir_roles(idx, {"val_ext"})
    todos = {f.stem.split("_")[0]: str(f) for f in (DATOS / "INbreast_kaggle" / "INbreast Release 1.0" / "AllDICOMs").glob("*.dcm")}
    return {str(i): todos[str(i)] for i in idx.image_id}, idx.role.value_counts().to_dict()


def rutas_cmmd() -> tuple[dict, dict]:
    from massfeat.autonomo.externas import evaluar_campeon as E

    filas = E.cargar_filas()  # solo val_ext, con guarda
    loc = E.localizar_dicom(filas)
    return {k: v["dicom"] for k, v in loc.items()}, filas.role.value_counts().to_dict()


def digest_cmmd(tab: pd.DataFrame) -> dict:
    """Fabricante y modelo del resumen NBIA (por serie) de las series de `val_ext`; se filtra por UID de serie ANTES de usar el resto."""
    dg = pd.read_excel(DATOS / "CMMD/metadata/The-Chinese-Mammography-Database-nbia-digest.xlsx", sheet_name="Metadata",
                       usecols=["Series Instance UID", "Manufacturer", "Manufacturer Model Name", "Software Versions", "Modality"])
    dg = dg[dg["Series Instance UID"].isin(set(tab.SeriesInstanceUID))]
    m = tab.merge(dg, left_on="SeriesInstanceUID", right_on="Series Instance UID", how="left", suffixes=("", "_nbia"))
    assert len(m) == len(tab)
    c = m.groupby(["Manufacturer_nbia", "Manufacturer Model Name", "Software Versions"], dropna=False).size().reset_index(name="n_imagenes")
    print("CMMD val_ext, digest NBIA por serie:\n", c.to_string(index=False))
    return {"series_val_ext": int(len(set(tab.SeriesInstanceUID))), "series_con_digest": int(dg["Series Instance UID"].nunique()),
            "por_imagen": c.rename(columns={"Manufacturer_nbia": "Manufacturer"}).to_dict("records")}


def equipo() -> dict:
    SALIDA.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    for base, f in (("VinDr train+val", rutas_vindr), ("CBIS train+val", rutas_cbis), ("TOMPEI-CMMD val_ext", rutas_cmmd), ("INbreast val_ext", rutas_inbreast)):
        rutas, roles = f()
        tab = leer(rutas)
        tab.to_csv(SALIDA / f"cabeceras_{base.split()[0].lower()}_{base.split()[-1].replace('+', '_')}.csv", index=False)
        ok = tab[tab.get("error", pd.Series([np.nan] * len(tab))).isna()] if "error" in tab else tab
        cols = ["Manufacturer", "ManufacturerModelName", "PhotometricInterpretation", "BitsStored", "ImagerPixelSpacing", "PixelSpacing"]
        comb = ok.groupby(cols, dropna=False).size().reset_index(name="n").sort_values("n", ascending=False)
        res[base] = {"roles": roles, "n_rutas": len(rutas), "n_leidas": int(len(ok)),
                     "combinaciones": comb.to_dict("records"),
                     "otros_campos": {c: ok[c].value_counts().to_dict() for c in ("SecondaryCaptureDeviceManufacturer", "DetectorType")},
                     "fabricantes": ok.groupby(["Manufacturer", "ManufacturerModelName"]).size().reset_index(name="n").to_dict("records")}
        if base.startswith("TOMPEI"):
            res[base]["digest_nbia"] = digest_cmmd(ok)
        print(base, roles, len(rutas), len(ok)); print(comb.to_string(index=False)[:2500]); sys.stdout.flush()
    (SALIDA / "equipo.json").write_text(json.dumps(res, indent=1, default=str))
    return res


# --- R1.5: estratificacion de TOMPEI val_ext por densidad, malignidad y margen -------------------------------------
REPS = 5000
SEMILLA = 20261117
MIN_IC = 15
DENS_ORDEN = ["fatty", "scattered", "heterogeneous dense", "extremely dense"]


def masas_val_ext() -> pd.DataFrame:
    """Una fila por masa de `val_ext` de TOMPEI-CMMD en el orden de `cargar_tompei` (filas `val_ext` del indice, cajas en orden)."""
    idx = pd.read_csv(DER / "tompei_cmmd_1536" / "index.csv", keep_default_na=False)
    idx = exigir_roles(idx, {"val_ext"})  # las filas test_ext se descartan aqui, antes de cualquier otra cosa
    filas = []
    for r in idx.itertuples():
        cajas = json.loads(r.masses)
        assert len(cajas) == int(r.n_masses)
        for k in range(len(cajas)):
            filas.append({"image_id": r.image_id, "study_id": r.study_id, "dup_group": r.dup_group, "k": k, "n_masas_imagen": int(r.n_masses),
                          "dens_indice": r.breast_density, "clase_indice": r.classification})
    return pd.DataFrame(filas)


def boot_dif(vals: dict[str, np.ndarray], grupos: np.ndarray, mascara: np.ndarray, reps=REPS, seed=SEMILLA):
    """Medias por estrato y su IC por paciente (bootstrap de grupos, estimador de razon). `vals`: nombre -> vector por masa.
    Devuelve media de cada serie y de las diferencias pareadas (a - b) con IC percentil 95 %."""
    g = pd.factorize(grupos[mascara])[0]
    G = g.max() + 1
    rng = np.random.default_rng(seed)
    w = np.bincount(rng.integers(0, G, size=(reps, G)).ravel() + np.repeat(np.arange(reps) * G, G), minlength=reps * G).reshape(reps, G)
    n_g = np.bincount(g, minlength=G).astype(float)
    den = w @ n_g
    out = {}
    series = dict(vals)
    if "cand" in vals and "camp" in vals:
        series["dif"] = vals["cand"] - vals["camp"]
    for k, v in series.items():
        x = v[mascara].astype(float)
        sg = np.bincount(g, weights=x, minlength=G)
        est = (w @ sg) / den
        out[k] = {"media": float(x.mean()), "ic95": [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]}
    return out


def estrato(nombre, mascara, grupos, d, con_ic=True):
    n = int(mascara.sum())
    res = {"estrato": nombre, "n_masas": n, "n_pacientes": int(len(set(grupos[mascara])))}
    for k in ("camp", "cand", "sens_camp", "sens_cand"):
        res[k] = float(d[k][mascara].mean()) if n else None
    if n:
        res["dif"] = float((d["cand"] - d["camp"])[mascara].mean())
    if con_ic and n >= MIN_IC:
        b = boot_dif({k: d[k] for k in d}, grupos, mascara)
        for k in b:
            res[k + "_ic95"] = b[k]["ic95"]
    else:
        res["nota"] = f"n < {MIN_IC}: solo descriptivo, sin IC"
    return res


def densidad() -> dict:
    SALIDA.mkdir(parents=True, exist_ok=True)
    m = masas_val_ext()
    zc = np.load(SAML / "campeon_propio" / "dice_por_masa_tompei_val_ext.npz", allow_pickle=True)
    ze = np.load(SAML / "ev10_propio" / "dice_por_masa_tompei_val_ext.npz", allow_pickle=True)
    assert len(m) == len(zc["hallada"]) == len(ze["hallada"]) == 320
    grupos = zc["grupos_cascada"].astype(str)
    assert (grupos == ze["grupos_cascada"].astype(str)).all()
    # clave de union masa(npz) <-> imagen del indice: el orden. Se verifica con el grupo de paciente de cada masa.
    ok_est = (grupos == m.study_id.to_numpy()).all()
    ok_dup = (grupos == np.where(m.dup_group.astype(str) != "", m.dup_group.astype(str), m.study_id)).all()
    d = {"camp": zc["cascada_top__campeon"].astype(float), "cand": ze["cascada_top__c_saml"].astype(float),
         "sens_camp": zc["hallada"].astype(float), "sens_cand": ze["hallada"].astype(float)}
    # comprobacion contra tabla.json
    tj = json.loads((SAML / "tabla.json").read_text())["bases"]["tompei_val_ext"]["sistemas"]
    chk = {"campeon": [float(d["camp"].mean()), tj["campeon|propio"]["dice_top"]], "candidato": [float(d["cand"].mean()), tj["candidato|propio"]["dice_top"]],
           "sens_campeon": [float(d["sens_camp"].mean()), tj["campeon|propio"]["sens_umbral"]], "sens_candidato": [float(d["sens_cand"].mean()), tj["candidato|propio"]["sens_umbral"]]}
    for k, (a, b) in chk.items():
        assert abs(a - b) < 1e-9, (k, a, b)
    # union con tabla_tompei.csv (filas val_ext solamente, filtradas antes de cualquier otra operacion)
    t = pd.read_csv(TABLA_TOMPEI, keep_default_na=False)
    t = exigir_roles(t, {"val_ext"})
    assert t.image_id.is_unique and len(t) == 295
    m["fila_tabla"] = m.image_id.map({i: j for j, i in enumerate(t.image_id)})
    con = m.fila_tabla.notna().to_numpy()
    tt = t.iloc[m.fila_tabla[con].astype(int)].reset_index(drop=True)
    assert (tt.study_id.to_numpy() == m.study_id[con].to_numpy()).all() and (m.n_masas_imagen[con] == 1).all()
    assert set(t.image_id) <= set(m.image_id[con]) and con.sum() == 295   # 1:1: cada fila de la tabla casa con exactamente una masa
    coincide_dens = float((tt.densidad_mama.to_numpy() == m.dens_indice[con].to_numpy()).mean())
    sin = m[~con]
    expl = {"n_sin_tabla": int((~con).sum()), "por_n_masas_imagen": sin.n_masas_imagen.value_counts().to_dict(),
            "imagenes_sin_tabla": int(sin.image_id.nunique()),
            "de_ellas_imagenes_con_1_masa": int(sin[sin.n_masas_imagen == 1].image_id.nunique()),
            "dens_indice_en_sin_tabla": sin.dens_indice.value_counts().to_dict(), "clase_indice_en_sin_tabla": sin.clase_indice.value_counts().to_dict()}
    dens = np.array(["NA"] * len(m), dtype=object); mal = dens.copy(); mar = dens.copy()
    dens[con] = tt.densidad_mama.to_numpy(); mal[con] = tt.malignant.to_numpy()
    mar[con] = np.where(tt.margin.to_numpy() == "", "fuera de vocabulario", tt.margin.to_numpy())
    res = {"clave_union": "orden de las masas (filas val_ext del indice en su orden, cajas en el orden de `masses`) = orden del npz; "
                          "verificado con grupos_cascada; imagen -> fila de tabla_tompei.csv por image_id (solo imagenes con exactamente 1 masa y forma anotada)",
           "grupos_igual_study_id": bool(ok_est), "grupos_igual_dup_group_o_study": bool(ok_dup),
           "n_masas_npz": 320, "n_filas_tabla_val_ext": 295, "n_masas_con_atributos": int(con.sum()), "union_1_a_1": True,
           "densidad_tabla_igual_indice": coincide_dens, "sin_atributos": expl, "comprobacion_contra_tabla_json": chk, "estratos": {}}
    dens_all = m.dens_indice.to_numpy(object)
    clase_all = np.array([{"Malignant": "malignant", "Benign": "benign"}.get(c, "") for c in m.clase_indice], dtype=object)
    res["clases_indice_todas"] = {"densidad": pd.Series(dens_all).value_counts().to_dict(), "clasificacion": pd.Series(m.clase_indice).value_counts().to_dict()}
    def bloque(titulo, vec, valores, extra=None):
        res["estratos"][titulo] = [estrato(f"{v}", vec == v, grupos, d) for v in valores if (vec == v).any()]
    bloque("densidad (tabla, 295)", dens, DENS_ORDEN + sorted(set(dens) - set(DENS_ORDEN) - {"NA"}))
    bloque("malignidad (tabla, 295)", mal, ["benign", "malignant"])
    bloque("margen (tabla, 295)", mar, sorted(set(mar) - {"NA", "fuera de vocabulario"}) + ["fuera de vocabulario"])
    res["estratos"]["sin atributos (25)"] = [estrato("sin fila en la tabla", ~con, grupos, d)]
    res["estratos"]["global (320)"] = [estrato("todas", np.ones(len(m), bool), grupos, d)]
    res["estratos"]["global (295 con atributos)"] = [estrato("con atributos", con, grupos, d)]
    def contraste(nombre, A, B):
        """(dif en A) - (dif en B), IC percentil por paciente con los mismos remuestreos de pacientes en ambos estratos."""
        g = pd.factorize(grupos)[0]; G = g.max() + 1
        rng = np.random.default_rng(SEMILLA)
        w = np.bincount(rng.integers(0, G, size=(REPS, G)).ravel() + np.repeat(np.arange(REPS) * G, G), minlength=REPS * G).reshape(REPS, G)
        dd = d["cand"] - d["camp"]
        def est(M):
            n_ = np.bincount(g, weights=M.astype(float), minlength=G); s_ = np.bincount(g, weights=dd * M, minlength=G)
            with np.errstate(invalid="ignore", divide="ignore"):
                return (w @ s_) / (w @ n_)
        e = est(A) - est(B)
        punto = float(dd[A].mean() - dd[B].mean())
        res["contrastes"][nombre] = {"n_A": int(A.sum()), "n_B": int(B.sum()), "dif_A": float(dd[A].mean()), "dif_B": float(dd[B].mean()), "dif_de_difs": punto,
                                    "ic95": [float(np.nanpercentile(e, 2.5)), float(np.nanpercentile(e, 97.5))]}
    res["contrastes"] = {}
    denso = np.isin(dens, ["heterogeneous dense", "extremely dense"])
    contraste("denso (heterogeneo+extremo) - no denso (graso+disperso), tabla 295", denso, np.isin(dens, ["fatty", "scattered"]))
    contraste("benigna - maligna, tabla 295", mal == "benign", mal == "malignant")
    dd_ = np.isin(dens_all, ["heterogeneous dense", "extremely dense"])
    contraste("denso - no denso, indice 320", dd_, ~dd_)
    bloque("densidad (indice, 320)", dens_all, DENS_ORDEN + sorted(set(dens_all) - set(DENS_ORDEN) - {""}))
    bloque("malignidad (indice, 320)", clase_all, ["benign", "malignant"])
    # CDD-CESM: masas por maquina (solo val_ext)
    ci = exigir_roles(pd.read_csv(DER / "cdd_cesm_1536" / "index.csv", keep_default_na=False), {"val_ext"})
    res["cdd_cesm_val_ext_por_maquina"] = {str(k): {"imagenes": int(len(v)), "masas": int(v.n_masses.astype(int).sum()), "pacientes_con_masa": int(v[v.n_masses.astype(int) > 0].study_id.nunique())} for k, v in ci.groupby("machine")}
    (SALIDA / "r1.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in res if k != "estratos"}, indent=1, default=str)[:3500])
    print("## contrastes", json.dumps(res["contrastes"], indent=1))
    for t_, L in res["estratos"].items():
        print("##", t_)
        for e in L:
            f = lambda k: f"{e[k]:.3f}"  # noqa: E731
            ic = (lambda k: f"[{e[k][0]:+.3f};{e[k][1]:+.3f}]" if k in e else "")  # noqa: E731
            print(f"  {e['estrato'][:26]:26s} n={e['n_masas']:3d} pac={e['n_pacientes']:3d} camp {f('camp')} cand {f('cand')} dif {e['dif']:+.3f} {ic('dif_ic95')} sensC {f('sens_camp')} sensE {f('sens_cand')}")
    return res


def figura() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = json.loads((SALIDA / "r1.json").read_text())
    grupos = [("Densidad mamaria (ACR)", r["estratos"]["densidad (tabla, 295)"], {"fatty": "grasa", "scattered": "dispersa", "heterogeneous dense": "heterogénea", "extremely dense": "extrema"}),
              ("Malignidad", r["estratos"]["malignidad (tabla, 295)"], {"benign": "benigna", "malignant": "maligna"})]
    filas = []
    for tit, L, et in grupos:
        for e in L:
            filas.append((f"{tit.split(' ')[0]}: {et.get(e['estrato'], e['estrato'])}\n(n={e['n_masas']}, pac.={e['n_pacientes']})", e))
    g = r["estratos"]["global (295 con atributos)"][0]
    filas.append((f"Global (295 con atributos)\n(n={g['n_masas']}, pac.={g['n_pacientes']})", g))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    y = np.arange(len(filas))[::-1]
    for yi, (et, e) in zip(y, filas):
        if "dif_ic95" in e:
            ax.errorbar(e["dif"], yi, xerr=[[e["dif"] - e["dif_ic95"][0]], [e["dif_ic95"][1] - e["dif"]]], fmt="o", color="#1f4e79", capsize=3, lw=1.5)
        else:
            ax.plot(e["dif"], yi, "o", mfc="none", color="#1f4e79")
            ax.text(e["dif"] + 0.012, yi, "n < 15, sin IC", va="center", fontsize=7.5, color="#555")
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(r["estratos"]["global (320)"][0]["dif"], color="#888", ls="--", lw=0.8)
    ax.set_yticks(y, [f[0] for f in filas], fontsize=8)
    ax.set_xlabel("Dice de mayor puntuación: c_saml (E_V10) − campeón, TOMPEI-CMMD val_ext\n(IC 95 % bootstrap por paciente; discontinua = global de las 320 masas)", fontsize=8.5)
    ax.set_title("R1.5: diferencia pareada por estrato (descriptivo, no selecciona nada)", fontsize=9.5)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "r1_dif_por_densidad.png", dpi=150)
    print("figura", FIG / "r1_dif_por_densidad.png")


if __name__ == "__main__":
    {"figura": figura, "equipo": equipo, "densidad": densidad}[sys.argv[1]]()
