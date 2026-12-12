"""Descarga desde TCIA: el subconjunto de masas de CBIS-DDSM y las imagenes de CMMD.

La coleccion completa son 163,51 GB e incluye las calcificaciones, que este
proyecto no usa. Aqui se bajan solo las series cuyo `PatientID` empieza por
`Mass-`: 3.391 series, 82,5 GB (medido sobre el listado de TCIA, 2026-10-11).

    full mammogram images   1.592 series   53,6 GB   la mamografia entera
    ROI mask images         1.694 series   28,9 GB   mascara binaria + recorte
    cropped images            105 series   <0,1 GB   recorte suelto

Se usa la API publica de NBIA, que no pide cuenta: `getSeries` lista las series
y `getImage` devuelve un zip por serie. Cada serie se deja en

    <raiz>/<PatientID>/<StudyInstanceUID>/<SeriesInstanceUID>/

que es la misma jerarquia que usan las rutas de los CSV de descripcion de casos.
Los nombres de fichero dentro de la serie NO coinciden con los de los CSV
(`00000001.dcm` frente a `000000.dcm`), y en las series de dos imagenes el orden
entre mascara y recorte no es fiable. Por eso nada aguas abajo se fia del
nombre: `pseudomass.datos.cbis_index` abre cada DICOM y decide por contenido.

La descarga es reanudable. Una serie terminada deja un fichero `.done`; si el
proceso se corta, volver a lanzarlo salta las que ya lo tienen.

CMMD (las imagenes que anota TOMPEI-CMMD) usa la misma API, sin el nivel del
estudio: <raiz>/images/<PatientID>/<SeriesInstanceUID>/ (1.775 pacientes, 22,9 GB).
"""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTION = "CBIS-DDSM"
MASS_PREFIX = "Mass-"

#: Los CSV de descripcion de casos cuelgan de la wiki de TCIA, no de la API.
CSV_URLS = {
    "mass_case_description_train_set.csv": (
        "https://wiki.cancerimagingarchive.net/download/attachments/22516629/"
        "mass_case_description_train_set.csv?version=1&modificationDate=1506796355038&api=v2"
    ),
    "mass_case_description_test_set.csv": (
        "https://wiki.cancerimagingarchive.net/download/attachments/22516629/"
        "mass_case_description_test_set.csv?version=1&modificationDate=1506796343686&api=v2"
    ),
}


def _get(url: str, timeout: int = 300, retries: int = 4) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001 - la red falla de muchas formas
            last = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"No se pudo descargar {url}: {last}")


def list_mass_series() -> list[dict]:
    """Las series del subconjunto de masas, tal como las lista TCIA."""
    query = urllib.parse.urlencode({"Collection": COLLECTION, "format": "json"})
    series = json.loads(_get(f"{NBIA}/getSeries?{query}"))
    return [s for s in series if s["PatientID"].startswith(MASS_PREFIX)]


def series_dir(root: Path, series: dict) -> Path:
    return root / series["PatientID"] / series["StudyInstanceUID"] / series["SeriesInstanceUID"]


def cmmd_dir(root: Path, series: dict) -> Path:
    return root / "images" / series["PatientID"] / series["SeriesInstanceUID"]


def _download_series(root: Path, series: dict, donde=series_dir) -> int:
    target = donde(root, series)
    if (target / ".done").exists():
        return 0
    query = urllib.parse.urlencode({"SeriesInstanceUID": series["SeriesInstanceUID"]})
    payload = _get(f"{NBIA}/getImage?{query}")
    target.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for member in archive.namelist():
            if not member.lower().endswith(".dcm"):
                continue
            (target / Path(member).name).write_bytes(archive.read(member))
            written += 1
    if written != series["ImageCount"]:
        raise RuntimeError(
            f"{series['SeriesInstanceUID']}: TCIA anuncia {series['ImageCount']} imagenes "
            f"y el zip trae {written}"
        )
    (target / ".done").write_text(series.get("SeriesDescription", ""), encoding="utf-8")
    return written


def download_cbis_ddsm_mass(root: str | Path, workers: int = 8, limit: int | None = None) -> dict:
    """Baja los CSV y todas las series de masa. Devuelve un resumen."""
    root = Path(root)
    csv_dir = root / "metadata-csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    for name, url in CSV_URLS.items():
        if not (csv_dir / name).exists():
            (csv_dir / name).write_bytes(_get(url))

    series = list_mass_series()
    (csv_dir / "tcia_mass_series.json").write_text(json.dumps(series, indent=1), encoding="utf-8")
    return _descargar(root, series[:limit] if limit else series, workers, series_dir)


def download_cmmd(root: str | Path, workers: int = 8, limit: int | None = None) -> dict:
    """Baja todas las series de CMMD. Las anotaciones (TOMPEI-CMMD) se descargan aparte, ver docs/reproducir.md."""
    root = Path(root)
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    series = json.loads(_get(f"{NBIA}/getSeries?{urllib.parse.urlencode({'Collection': 'CMMD', 'format': 'json'})}"))
    (root / "metadata" / "tcia_series.json").write_text(json.dumps(series, indent=1), encoding="utf-8")
    return _descargar(root, series[:limit] if limit else series, workers, cmmd_dir)


def _descargar(root: Path, series: list[dict], workers: int, donde) -> dict:
    done = failed = 0
    errors: list[str] = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_series, root, s, donde): s for s in series}
        for future in as_completed(futures):
            try:
                future.result()
                done += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                errors.append(str(exc))
            if (done + failed) % 50 == 0:
                minutes = (time.time() - started) / 60
                print(f"{done + failed}/{len(series)} series, {failed} fallidas, {minutes:.1f} min",
                      flush=True)
    return {"series": len(series), "ok": done, "failed": failed, "errors": errors[:20]}


if __name__ == "__main__":
    summary = download_cbis_ddsm_mass(sys.argv[1], workers=int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    print(json.dumps(summary, indent=2))
    print("DESCARGA_TERMINO", "ok" if not summary["failed"] else "CON_FALLOS")
