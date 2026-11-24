"""Familia `handcrafted`: descriptores explicitos de contorno, margen y textura.

Es la familia con precedente mas directo en el grupo de investigacion, donde la
seleccion de subconjuntos optimos de caracteristicas calculadas sobre la imagen
dio esquemas de clasificacion competitivos (Perez et al., FedCSIS 2014). Aqui se
calcula un conjunto fijo y se deja la seleccion para la fase experimental.

El conjunto esta organizado segun lo que la tesis necesita predecir:

*   **Forma** (oval, round, lobulated, irregular): excentricidad, solidez,
    circularidad, elongacion, relacion de ejes.
*   **Margen** (circumscribed, obscured, microlobulated, indistinct, spiculated):
    estadisticos de la distancia radial del contorno al centroide, que es el
    descriptor clasico de espiculacion y lobulacion, mas la convexidad.
*   **Textura interna y contraste con el fondo**: matriz de co-ocurrencia de
    niveles de gris y estadisticos de intensidad dentro y fuera de la mascara.

Todas las medidas de forma son adimensionales a proposito. DMID no publica
pixel spacing, asi que cualquier descriptor en milimetros no seria comparable
entre bases; las magnitudes absolutas quedan fuera hasta que se trabaje solo con
colecciones que si lo traen.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from pseudomass.caracteristicas.base import FeatureExtractor, register

_GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation")
_GLCM_DISTANCES = (1, 3, 5)
_GLCM_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
_LEVELS = 64


def _radial_distances(mask: np.ndarray) -> np.ndarray:
    """Distancias del centroide a cada punto del contorno, normalizadas.

    La normalizacion por la media hace la medida invariante al tamano, de modo
    que describe la forma del borde y no cuan grande es la lesion.
    """
    from skimage import measure

    contours = measure.find_contours(mask.astype(float), 0.5)
    if not contours:
        return np.array([])
    contour = max(contours, key=len)
    centroid = contour.mean(axis=0)
    radii = np.linalg.norm(contour - centroid, axis=1)
    mean = radii.mean()
    return radii / mean if mean > 0 else radii


def _entropy(values: np.ndarray, bins: int = 32) -> float:
    if values.size == 0:
        return 0.0
    hist, _ = np.histogram(values, bins=bins, density=False)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


@register
class ShapeTextureExtractor(FeatureExtractor):
    """Descriptores interpretables de forma, margen y textura de la masa."""

    name = "shape_texture"
    family = "handcrafted"

    def __init__(self, glcm_levels: int = _LEVELS) -> None:
        self.glcm_levels = int(glcm_levels)
        self._names: Optional[list[str]] = None

    # -- bloques -----------------------------------------------------------
    def _shape_features(self, mask: np.ndarray) -> tuple[list[float], list[str]]:
        from skimage import measure

        props = measure.regionprops(mask.astype(np.uint8))
        if not props:
            raise ValueError("La mascara esta vacia: no hay region que describir.")
        p = max(props, key=lambda r: r.area)

        area = float(p.area)
        perimeter = float(p.perimeter) or 1.0
        major = float(p.axis_major_length) or 1.0
        minor = float(p.axis_minor_length)
        convex_area = float(p.area_convex) or 1.0

        values = [
            float(p.eccentricity),
            float(p.solidity),
            float(p.extent),
            4.0 * np.pi * area / (perimeter**2),   # circularidad
            perimeter**2 / (4.0 * np.pi * area) if area else 0.0,  # compacidad
            minor / major,                          # relacion de ejes
            area / convex_area,                     # convexidad de area
            float(p.equivalent_diameter_area) / major,
        ]
        names = [
            "shape_eccentricity",
            "shape_solidity",
            "shape_extent",
            "shape_circularity",
            "shape_compactness",
            "shape_axis_ratio",
            "shape_area_convexity",
            "shape_equivdiam_over_major",
        ]
        return values, names

    def _margin_features(self, mask: np.ndarray) -> tuple[list[float], list[str]]:
        radii = _radial_distances(mask)
        if radii.size == 0:
            values = [0.0] * 6
        else:
            diffs = np.diff(radii)
            values = [
                float(radii.std()),                       # rugosidad del borde
                float(radii.max() - radii.min()),         # amplitud radial
                _entropy(radii),                          # desorden del contorno
                float(np.abs(diffs).mean()) if diffs.size else 0.0,   # variacion local
                float((diffs[:-1] * diffs[1:] < 0).mean()) if diffs.size > 1 else 0.0,  # cambios de signo
                float(np.percentile(radii, 95) - np.percentile(radii, 5)),
            ]
        names = [
            "margin_radial_std",
            "margin_radial_range",
            "margin_radial_entropy",
            "margin_radial_mean_abs_diff",
            "margin_radial_sign_changes",
            "margin_radial_p95_p05",
        ]
        return values, names

    def _intensity_features(
        self, image: np.ndarray, mask: Optional[np.ndarray]
    ) -> tuple[list[float], list[str]]:
        from scipy import stats

        img = image.astype(np.float64)
        inside = img[mask] if mask is not None and mask.any() else img.ravel()
        outside = img[~mask] if mask is not None and (~mask).any() else np.array([])

        # Con una region casi uniforme los momentos de orden alto pierden toda
        # la precision por cancelacion; ahi el valor honesto es cero, no ruido.
        spread = float(inside.std())
        stable = spread > 1e-8 * max(1.0, abs(float(inside.mean())))

        values = [
            float(inside.mean()),
            spread,
            float(stats.skew(inside)) if stable and inside.size > 2 else 0.0,
            float(stats.kurtosis(inside)) if stable and inside.size > 3 else 0.0,
            float(np.percentile(inside, 10)),
            float(np.percentile(inside, 90)),
            _entropy(inside),
            float(inside.mean() - outside.mean()) if outside.size else 0.0,
        ]
        names = [
            "int_mean",
            "int_std",
            "int_skew",
            "int_kurtosis",
            "int_p10",
            "int_p90",
            "int_entropy",
            "int_inside_minus_outside",
        ]
        return values, names

    def _texture_features(
        self, image: np.ndarray, mask: Optional[np.ndarray]
    ) -> tuple[list[float], list[str]]:
        from skimage.feature import graycomatrix, graycoprops

        img = image.astype(np.float64)
        if mask is not None and mask.any():
            # Fuera de la lesion se pone el minimo interior, para que la matriz de
            # co-ocurrencia describa la masa y no el fondo.
            filled = np.full_like(img, img[mask].min())
            filled[mask] = img[mask]
            img = filled

        lo, hi = float(img.min()), float(img.max())
        span = hi - lo if hi > lo else 1.0
        quantised = np.clip(((img - lo) / span) * (self.glcm_levels - 1), 0, self.glcm_levels - 1)
        quantised = quantised.astype(np.uint8)

        glcm = graycomatrix(
            quantised,
            distances=list(_GLCM_DISTANCES),
            angles=list(_GLCM_ANGLES),
            levels=self.glcm_levels,
            symmetric=True,
            normed=True,
        )
        values: list[float] = []
        names: list[str] = []
        for prop in _GLCM_PROPS:
            matrix = graycoprops(glcm, prop)  # (distancias, angulos)
            for di, distance in enumerate(_GLCM_DISTANCES):
                # Se promedia sobre angulos para que el descriptor sea isotropo.
                values.append(float(matrix[di].mean()))
                names.append(f"glcm_{prop.lower()}_d{distance}")
        return values, names

    # -- interfaz ----------------------------------------------------------
    def extract(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        image = np.asarray(image)
        if image.ndim != 2:
            raise ValueError(f"Se esperaba un recorte 2D en escala de grises, llego {image.shape}.")
        if mask is not None:
            mask = np.asarray(mask).astype(bool)
            if mask.shape != image.shape:
                raise ValueError(f"mascara {mask.shape} e imagen {image.shape} no coinciden.")
            if not mask.any():
                raise ValueError("La mascara no marca ningun pixel.")

        blocks = []
        names: list[str] = []
        if mask is not None:
            for values, block_names in (self._shape_features(mask), self._margin_features(mask)):
                blocks.extend(values)
                names.extend(block_names)
        for values, block_names in (
            self._intensity_features(image, mask),
            self._texture_features(image, mask),
        ):
            blocks.extend(values)
            names.extend(block_names)

        self._names = names
        vector = np.asarray(blocks, dtype=np.float64)
        # Un NaN silencioso se propaga hasta la tabla de resultados; mejor cortarlo aqui.
        return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)

    def feature_names(self) -> Optional[list[str]]:
        return list(self._names) if self._names else None

    def describe(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "dim": self.dim,
            "glcm_levels": self.glcm_levels,
            "glcm_distances": list(_GLCM_DISTANCES),
            "glcm_angles_deg": [round(float(np.degrees(a))) for a in _GLCM_ANGLES],
            "needs_mask": True,
            "scale_invariant": True,
        }
