"""Sin los experimentos en disco (un clon recien hecho), las pruebas que leen resultados usan los guardados en `resultados/`."""
import os
from pathlib import Path

from pseudomass import rutas

if not rutas.experimentos().is_dir():
    os.environ["PSEUDOMASS_SALIDAS"] = str(Path(__file__).resolve().parents[1] / "resultados")
