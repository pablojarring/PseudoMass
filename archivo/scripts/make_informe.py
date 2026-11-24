"""Genera el informe HTML de resultados de exp001-exp004 a partir de los ficheros de salida.

Cada cifra del informe se lee de `outputs/experiments/`; nada se escribe a mano
salvo los textos. Las matrices de confusion de exp001 se recalculan con las
caracteristicas ya guardadas (validacion cruzada, repeticion 0: cada masa se
predice una vez, con un modelo que no la vio ni vio a su paciente).

    python scripts/make_informe.py [salida.html]
"""

from __future__ import annotations

import html
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "outputs" / "experiments"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO.parent / "informe-experimentos-21-10.html"

E1 = EXP / "exp001_familias_sobre_mascara_anotada"
E2 = EXP / "exp002_segmentacion_roi_cbis"
E3 = EXP / "exp003_detector_vindr" / "faster_rcnn_r50_fpn"
E4 = EXP / "exp004_transferencia_vindr"

NAMES = {"unet_resnet34": "U-Net / ResNet-34 (ImageNet)", "unet_resnet34_scratch": "U-Net / ResNet-34 (sin preentrenar)",
         "unetpp_resnet34": "U-Net++ / ResNet-34", "segformer_mitb2": "SegFormer / MiT-B2",
         "shape_texture": "Descriptores explícitos", "cnn_resnet50": "ResNet-50 (ImageNet)"}
TARGETS = {"shape": "Forma", "margin": "Margen", "malignant": "Malignidad"}


def esc(x) -> str:
    return html.escape(str(x))


def f(x, n=3) -> str:
    return f"{x:.{n}f}".replace(".", ",")


# --- graficos SVG ---------------------------------------------------------
def bars(groups, series, *, ymax=None, ymin=0.0, ref=None, ref_label="", height=260, width=720, errors=None, fmt=lambda v: f(v, 3), dots=False):
    """Barras agrupadas. groups: etiquetas; series: [(nombre, valores, clase)]; errors: [(lo, hi)] por serie."""
    ml, mr, mt, mb = 44, 12, 14, 62
    w, h = width, height
    pw, ph = w - ml - mr, h - mt - mb
    ymax = ymax if ymax is not None else max(max(v) for _, v, _ in series) * 1.12
    sy = lambda v: mt + ph * (1 - (v - ymin) / (ymax - ymin))
    gw = pw / len(groups)
    bw = min(46, gw * 0.8 / len(series))
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart">']
    decimals = 3 if (ymax - ymin) < 0.1 else 2
    for t in np.linspace(ymin, ymax, 5):
        o.append(f'<line x1="{ml}" x2="{w - mr}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" class="grid"/>'
                 f'<text x="{ml - 6}" y="{sy(t) + 4:.1f}" text-anchor="end" class="axis">{f(t, decimals)}</text>')
    for gi, g in enumerate(groups):
        cx = ml + gw * (gi + 0.5)
        parts = str(g).split("\n")
        o.append(f'<text x="{cx:.1f}" y="{h - mb + 18}" text-anchor="middle" class="axis">'
                 + "".join(f'<tspan x="{cx:.1f}" dy="{0 if k == 0 else 13}">{esc(t)}</tspan>' for k, t in enumerate(parts)) + "</text>")
        for si, (name, vals, cls) in enumerate(series):
            x = cx - bw * len(series) / 2 + si * bw + 2
            v = vals[gi]
            base = 0.0 if ymin < 0 < ymax else ymin
            if dots:
                o.append(f'<circle cx="{x + (bw - 4) / 2:.1f}" cy="{sy(v):.1f}" r="6" class="dot {cls}">'
                         f'<title>{esc(g)} · {esc(name)}: {fmt(v)}</title></circle>')
            else:
                top_, bottom_ = sy(max(v, base)), sy(min(v, base))
                o.append(f'<rect x="{x:.1f}" y="{top_:.1f}" width="{bw - 4:.1f}" height="{max(bottom_ - top_, 0.5):.1f}" rx="3" class="{cls}">'
                         f'<title>{esc(g)} · {esc(name)}: {fmt(v)}</title></rect>')
            if errors and errors[si]:
                lo, hi = errors[si][gi]
                xm = x + (bw - 4) / 2
                o.append(f'<line x1="{xm:.1f}" x2="{xm:.1f}" y1="{sy(lo):.1f}" y2="{sy(hi):.1f}" class="err"/>')
            label_y = sy(errors[si][gi][1] if errors and errors[si] else max(v, 0.0 if ymin < 0 < ymax else v)) - (9 if dots else 5)
            if not dots and ymin < 0 < ymax and v < 0:
                label_y = sy(v) + 13
            o.append(f'<text x="{x + (bw - 4) / 2:.1f}" y="{label_y:.1f}" text-anchor="middle" class="val">{fmt(v)}</text>')
    if ref:
        for rx, rv in ref:
            o.append(f'<line x1="{rx[0]:.1f}" x2="{rx[1]:.1f}" y1="{sy(rv):.1f}" y2="{sy(rv):.1f}" class="ref"/>')
    o.append("</svg>")
    return "".join(o)


def chance_ref(n_groups, chances, ml=44, mr=12, width=720):
    pw = width - ml - mr
    gw = pw / n_groups
    return [((ml + gw * i + 6, ml + gw * (i + 1) - 6), c) for i, c in enumerate(chances)]


def legend(items):
    return '<div class="legend">' + "".join(f'<span><i class="sw {c}"></i>{esc(n)}</span>' for n, c in items) + "</div>"


def lines(xs, series, *, xlabel, ylabel, ymax=1.0, width=720, height=280, bands=None, xt=None, markers=True):
    ml, mr, mt, mb = 48, 14, 14, 44
    w, h = width, height
    pw, ph = w - ml - mr, h - mt - mb
    x0, x1 = min(xs), max(xs)
    sx = lambda v: ml + pw * (v - x0) / (x1 - x0)
    sy = lambda v: mt + ph * (1 - v / ymax)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart">']
    for t in np.linspace(0, ymax, 5):
        o.append(f'<line x1="{ml}" x2="{w - mr}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" class="grid"/>'
                 f'<text x="{ml - 6}" y="{sy(t) + 4:.1f}" text-anchor="end" class="axis">{f(t, 2)}</text>')
    for t in (xt or xs):
        o.append(f'<text x="{sx(t):.1f}" y="{h - mb + 16}" text-anchor="middle" class="axis">{f(t, 2) if x1 < 10 and not float(t).is_integer() else int(t)}</text>')
    o.append(f'<text x="{ml + pw / 2}" y="{h - 6}" text-anchor="middle" class="axis">{esc(xlabel)}</text>')
    o.append(f'<text x="12" y="{mt + ph / 2}" transform="rotate(-90 12 {mt + ph / 2})" text-anchor="middle" class="axis">{esc(ylabel)}</text>')
    for si, (name, ys, cls) in enumerate(series):
        if bands and bands[si]:
            lo, hi = bands[si]
            pts = [f"{sx(x):.1f},{sy(v):.1f}" for x, v in zip(xs, hi)] + [f"{sx(x):.1f},{sy(v):.1f}" for x, v in zip(xs[::-1], lo[::-1])]
            o.append(f'<polygon points="{" ".join(pts)}" class="band {cls}"/>')
        o.append(f'<polyline points="{" ".join(f"{sx(x):.1f},{sy(v):.1f}" for x, v in zip(xs, ys))}" class="line {cls}"/>')
        if markers:
            for x, v in zip(xs, ys):
                o.append(f'<circle cx="{sx(x):.1f}" cy="{sy(v):.1f}" r="4" class="dot {cls}"><title>{esc(name)} · x={f(x, 2)}: {f(v, 3)}</title></circle>')
    o.append("</svg>")
    return "".join(o)


def heat(matrix, row_labels, col_labels, *, title_fmt=lambda v: f(v, 2), counts=None):
    """Matriz como tabla coloreada. Los valores son proporciones por fila; counts muestra el n absoluto."""
    o = ['<table class="cm"><thead><tr><th class="corner">real ↓ / predicho →</th>' + "".join(f"<th>{esc(c)}</th>" for c in col_labels) + "</tr></thead><tbody>"]
    for i, r in enumerate(row_labels):
        o.append(f"<tr><th>{esc(r)}" + (f' <small>n={int(counts[i].sum())}</small>' if counts is not None else "") + "</th>")
        for j in range(len(col_labels)):
            v = matrix[i, j]
            diag = " diag" if i == j else ""
            o.append(f'<td class="{diag}" style="--p:{v * 100:.0f}%" title="{esc(r)} → {esc(col_labels[j])}: {title_fmt(v)}'
                     + (f" ({int(counts[i, j])})" if counts is not None else "") + f'"><span>{title_fmt(v)}</span></td>')
        o.append("</tr>")
    o.append("</tbody></table>")
    return "".join(o)


def table(df, cols, heads, fmts=None):
    fmts = fmts or {}
    o = ["<table class='data'><thead><tr>" + "".join(f"<th>{esc(h)}</th>" for h in heads) + "</tr></thead><tbody>"]
    for _, r in df.iterrows():
        o.append("<tr>" + "".join(f"<td>{esc(fmts.get(c, lambda v: v)(r[c]))}</td>" for c in cols) + "</tr>")
    o.append("</tbody></table>")
    return "".join(o)


# --- datos ----------------------------------------------------------------
def confusion_matrices():
    """Matrices de confusion fuera de muestra (repeticion 0 de la validacion cruzada) de exp001."""
    from massfeat.config import Paths, load_yaml
    from massfeat.data.curation.cbis_ddsm import MARGIN_MAP, SHAPE_MAP
    from massfeat.detection.analysis import _first_term
    from massfeat.evaluation.families import cv_splits, make_probe
    from massfeat.schema import NOT_APPLICABLE
    from sklearn.metrics import confusion_matrix

    config = load_yaml(REPO / "configs/experiments/exp001_familias_sobre_mascara_anotada.yaml")
    patch_dir = Paths.load().datasets[config["patches"]]
    index = pd.read_csv(patch_dir / "index.csv", dtype=str, keep_default_na=False)
    built = pd.read_csv(patch_dir / "_patches.csv", dtype=str, keep_default_na=False)
    index = index[index.lesion_id.isin(set(built[built.problem == ""].lesion_id))].reset_index(drop=True)
    index["shape"] = index.mass_shape.map(lambda v: _first_term(v, SHAPE_MAP))
    index["margin"] = index.mass_margin.map(lambda v: _first_term(v, MARGIN_MAP))
    out = {}
    for name in ("shape_texture", "cnn_resnet50"):
        data = np.load(E1 / f"features_{name}.npz", allow_pickle=True)
        assert list(data["ids"]) == index.lesion_id.tolist()
        x_all = data["vectors"]
        for target in ("shape", "margin"):
            valid = (index[target] != NOT_APPLICABLE).to_numpy()
            x, y, g = x_all[valid], index[target].to_numpy()[valid], index.patient_id.to_numpy()[valid]
            labels = sorted(set(y))
            pred = np.empty(len(y), dtype=object)
            for repeat, _, train, test in cv_splits(y, g, config["cv"]["folds"], 1, int(config["seed"])):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pred[test] = make_probe().fit(x[train], y[train]).predict(x[test])
            counts = confusion_matrix(y, pred.astype(str), labels=labels)
            out[(name, target)] = (counts, labels)
    return out


LAB_FAMILIES = {
    "base": ("U-Net / ResNet-34 (base)", ["r1_base", "r2_base_s2", "r2_base_s3"]),
    "convnext_t": ("U-Net / ConvNeXt-T", ["r1_enc_convnext_t", "r2_convnext_t_s2", "r2_convnext_t_s3"]),
    "convnext_t_borde": ("ConvNeXt-T + pérdida de borde", ["r3_convnext_t_boundary", "r3_convnext_t_boundary_s2", "r3_convnext_t_boundary_s3"]),
    "convnext_s": ("U-Net / ConvNeXt-S", ["r3_convnext_s", "r3_convnext_s_s2", "r3_convnext_s_s3"]),
    "effb2_mc": ("U-Net / EfficientNet-B2 Mammo-CLIP", ["r1_effb2_mammoclip", "r2_effb2_mammoclip_s2", "r2_effb2_mammoclip_s3"]),
    "effb5_in": ("U-Net / EfficientNet-B5 ImageNet", ["r1_effb5_imagenet", "r2_effb5_imagenet_s2", "r2_effb5_imagenet_s3"]),
}
E5 = EXP / "exp005_lab_segmentacion"
E6 = EXP / "exp006_embeddings"
E7 = EXP / "exp007_embedding_dinov2_pooling"
E8 = EXP / "exp008_atributos_dinov2"
E9 = EXP / "exp009_cascada_cbis"


def _img(path: Path, alt: str) -> str:
    import base64
    import io

    from PIL import Image

    image = Image.open(path).convert("RGB")
    image.thumbnail((1100, 4000))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=78)
    data = base64.b64encode(buffer.getvalue()).decode()
    return f"<img alt='{esc(alt)}' src='data:image/jpeg;base64,{data}' style='width:100%;height:auto;border-radius:6px'>"


def lab_sections() -> str:
    import re

    t = pd.read_csv(E5 / "summary.csv").set_index("name")
    fam_rows = []
    for key, (label, runs) in LAB_FAMILIES.items():
        d = t.loc[[r for r in runs if r in t.index]]
        row = {"fam": key, "label": label, "n": len(d)}
        for c in ("val_dice", "val_dice_shifted", "val_bf1_main", "val_hd95", "test_dice", "test_dice_shifted", "test_bf1_main",
                  "occlusion_faithfulness", "gradcam_decoder_faithfulness", "occlusion_exterior", "probe_shape", "probe_margin"):
            row[c] = d[c].mean()
            row[c + "_sd"] = d[c].std()
        fam_rows.append(row)
    fam = pd.DataFrame(fam_rows)
    pm = lambda c: (lambda r: f"{f(r[c])} ± {f(r[c + '_sd'])}")
    for c in ("val_dice_shifted", "val_bf1_main", "test_dice_shifted", "test_bf1_main", "occlusion_faithfulness", "gradcam_decoder_faithfulness", "occlusion_exterior"):
        fam[c + "_txt"] = fam.apply(pm(c), axis=1)
    order = ["base", "effb5_in", "effb2_mc", "convnext_t", "convnext_s", "convnext_t_borde"]
    fam = fam.set_index("fam").loc[order].reset_index()
    short = {"base": "ResNet-34\nbase", "effb5_in": "EffNet-B5\nImageNet", "effb2_mc": "EffNet-B2\nMammo-CLIP",
             "convnext_t": "ConvNeXt-T", "convnext_s": "ConvNeXt-S", "convnext_t_borde": "ConvNeXt-T\n+ borde"}
    fig_dice = bars([short[k] for k in fam.fam], [("Dice desplazado (validación)", fam.val_dice_shifted.tolist(), "s1")],
                    ymin=0.825, ymax=0.85, height=270, width=760, dots=True,
                    errors=[list(zip(fam.val_dice_shifted - fam.val_dice_shifted_sd, fam.val_dice_shifted + fam.val_dice_shifted_sd))])
    fig_bf1 = bars([short[k] for k in fam.fam], [("F1 de borde (validación)", fam.val_bf1_main.tolist(), "s2")],
                   ymin=0.22, ymax=0.32, height=270, width=760, dots=True,
                   errors=[list(zip(fam.val_bf1_main - fam.val_bf1_main_sd, fam.val_bf1_main + fam.val_bf1_main_sd))])
    fig_faith = bars([short[k] for k in fam.fam], [("Oclusión", fam.occlusion_faithfulness.tolist(), "s1"),
                                                     ("Seg-Grad-CAM decodificador", fam.gradcam_decoder_faithfulness.tolist(), "s2")],
                     ymin=-0.06, ymax=0.18, height=280, width=760)

    r1 = t[t.index.str.startswith("r1_")].copy().reset_index()
    r1 = r1.sort_values("val_dice_shifted", ascending=False)

    out = []
    A = out.append
    A("<h2>exp005 · Laboratorio de segmentación: tres rondas, 29 modelos</h2>")
    A("<p><span class='tag'>CBIS-DDSM</span><span class='tag'>misma partición que exp002</span><span class='tag'>60 épocas</span><span class='tag'>decisiones en validación (202 masas)</span></p>")
    A("<p>Cada modelo se mide igual: Dice con la ventana centrada y <b>desplazada</b> (la que obliga a localizar), calidad del contorno "
      "(F1 de borde a 3 px y HD95), <b>explicabilidad</b> con fidelidad por borrado y sonda del embedding. La época se elige con el Dice desplazado "
      "en validación y la prueba solo se informa. Ronda 1: una ablación por variable. Ronda 2: 3 semillas de la base y de los candidatos. "
      "Ronda 3: variantes del ganador.</p>")
    A(f"<div class='fig'><h4>Dice con ventana desplazada en validación (punto = media de 3 semillas; barra = ± 1 desviación; eje ampliado)</h4>{fig_dice}</div>")
    A(f"<div class='fig'><h4>Calidad del contorno: F1 de borde en validación (punto = media de 3 semillas; barra = ± 1 desviación)</h4>{fig_bf1}</div>")
    A("<div class='scroll'>" + table(fam, ["label", "n", "val_dice_shifted_txt", "val_bf1_main_txt", "test_dice_shifted_txt", "test_bf1_main_txt"],
                                       ["Familia", "Semillas", "Dice desplazado (val.)", "F1 de borde (val.)", "Dice desplazado (prueba)", "F1 de borde (prueba)"]) + "</div>")
    A("<p><b>Lectura.</b> <b>ConvNeXt-T es el ganador</b>: mejor contorno (F1 de borde 0,290 frente a 0,276) y algo más de Dice desplazado (0,841 frente a 0,836), "
      "ambos por encima de la variación entre semillas; en la prueba se confirma (0,832 frente a 0,818 y 0,284 frente a 0,261). La mejora es <b>pequeña</b>: "
      "las seis familias caben en 0,007 de Dice. Codificador más grande (ConvNeXt-S) y pérdida de borde no añaden nada: el segmentador está saturado.</p>")
    A("<details><summary>Ronda 1 completa: 13 ablaciones de una semilla</summary><div class='scroll'>")
    A(table(r1, ["name", "val_dice", "val_dice_shifted", "val_bf1_main", "val_hd95", "probe_shape", "probe_margin"],
            ["Corrida", "Dice (val.)", "Dice desplazado", "F1 de borde", "HD95 (px)", "Sonda forma", "Sonda margen"],
            {c: (lambda v: f(v)) for c in ("val_dice", "val_dice_shifted", "val_bf1_main", "probe_shape", "probe_margin")} | {"val_hd95": lambda v: f(v, 1)}))
    A("</div><p class='note'>Focal-Tversky, pérdida de borde, aumentación fuerte y TTA no cambian el Dice más allá del ruido (TTA: +0,007 sin reentrenar). "
      "Las tres variantes multitarea bajan el Dice desplazado (0,817-0,826) pero mejoran la sonda de margen: para el embedding es mejor el camino de exp008.</p></details>")

    A("<h3>Explicabilidad: ¿en qué se apoya cada modelo?</h3>")
    A("<p>Tres mapas por modelo sobre las mismas 64 masas de prueba. La <b>fidelidad</b> mide cuánto cae la máscara predicha al borrar los píxeles que el mapa marca "
      "como importantes, frente a borrar un mapa aleatorio suavizado (relleno con la imagen desenfocada). Positivo = el mapa señala lo que de verdad sostiene la predicción.</p>")
    A(f"<div class='fig'><h4>Fidelidad por borrado (media de 3 semillas); 0 = no mejor que el azar</h4>{fig_faith}"
      f"{legend([('Oclusión', 's1'), ('Seg-Grad-CAM del decodificador', 's2')])}</div>")
    A("<div class='scroll'>" + table(fam, ["label", "occlusion_faithfulness_txt", "gradcam_decoder_faithfulness_txt", "occlusion_exterior_txt"],
                                       ["Familia", "Fidelidad oclusión", "Fidelidad Grad-CAM dec.", "Peso de la oclusión fuera de la masa"]) + "</div>")
    A("<p><b>Lectura.</b> Seg-Grad-CAM <b>no es fiel</b> en casi ningún modelo: se dibuja sobre la masa, pero borrar lo que marca daña menos que el azar. "
      "La excepción, estable en las 3 semillas, es el modelo con <b>preentrenamiento Mammo-CLIP</b>: es el único con Grad-CAM fiel (+0,08) y el de oclusión más fiel (+0,12). "
      "El preentrenamiento en mamografía no mejora el Dice, pero sí hace que el modelo decida por razones verificables. Para la tesis: un mapa de Grad-CAM por sí solo no es una explicación.</p>")
    imgs = [(E5 / "r1_enc_convnext_t" / "explain_examples.png", "ConvNeXt-T"), (E5 / "r1_effb2_mammoclip" / "explain_examples.png", "EfficientNet-B2 Mammo-CLIP")]
    A("<details><summary>Ejemplos de mapas (de la peor a la mejor masa por Dice): ConvNeXt-T y Mammo-CLIP B2</summary>")
    for path, label in imgs:
        if path.exists():
            A(f"<div class='fig'><h4>{esc(label)}</h4>{_img(path, label)}</div>")
    A("</details>")

    # embeddings
    A("<h2>exp006-exp008 · ¿Qué embedding debería recibir el modelo de lenguaje?</h2>")
    A("<p>La pregunta de fondo de la tesis: lo que el vector de la masa no conserve, el informe no lo puede decir. Se mide con sondas de forma, margen y malignidad.</p>")
    s6 = pd.read_csv(E6 / "summary.csv").pivot(index="extractor", columns="target", values="bal_acc_mean")
    s6 = s6.sort_values("shape", ascending=False).reset_index()
    names6 = {"dinov2_mascara": "DINOv2, promedio en máscara", "explicitos+dinov2": "Explícitos + DINOv2", "dinov2_cls": "DINOv2, token CLS",
              "mammoclip_b5_global": "Mammo-CLIP B5, ventana entera", "explicitos+mammoclip_b5": "Explícitos + Mammo-CLIP B5",
              "mammoclip_b5_mascara": "Mammo-CLIP B5, máscara", "mammoclip_b2_mascara": "Mammo-CLIP B2, máscara",
              "resnet50_imagenet": "ResNet-50 ImageNet", "explicitos": "Descriptores explícitos"}
    s6["rep"] = s6.extractor.map(names6)
    top = s6.head(9)
    fig6 = bars([n for n in ["Forma", "Margen", "Malignidad"]],
                [(names6["dinov2_mascara"], s6.set_index("extractor").loc["dinov2_mascara", ["shape", "margin", "malignant"]].tolist(), "s1"),
                 (names6["mammoclip_b5_mascara"], s6.set_index("extractor").loc["mammoclip_b5_mascara", ["shape", "margin", "malignant"]].tolist(), "s2"),
                 (names6["resnet50_imagenet"], s6.set_index("extractor").loc["resnet50_imagenet", ["shape", "margin", "malignant"]].tolist(), "s3")],
                ymax=0.9, height=280, ref=chance_ref(3, [0.25, 0.20, 0.50]))
    A(f"<div class='fig'><h4>exp006: las cuatro familias congeladas (validación cruzada 5×5 agrupada por paciente)</h4>{fig6}"
      f"{legend([(names6['dinov2_mascara'], 's1'), (names6['mammoclip_b5_mascara'], 's2'), (names6['resnet50_imagenet'], 's3')])}"
      f"<div class='legend'><span><i class='ref'></i>azar</span></div></div>")
    A("<details><summary>Tabla completa de exp006</summary><div class='scroll'>" + table(top, ["rep", "shape", "margin", "malignant"], ["Representación", "Forma (0,25)", "Margen (0,20)", "Malignidad (0,50)"],
                                                                                          {c: (lambda v: f(v)) for c in ("shape", "margin", "malignant")}) + "</div></details>")
    A("<p><b>exp006.</b> <b>DINOv2</b> (visión general, autosupervisado) con promedio de tokens dentro de la máscara es la mejor representación congelada: "
      "forma 0,436, margen 0,467, malignidad 0,766, por encima de Mammo-CLIP (0,38 / 0,39 / 0,70) y muy por encima de ResNet-50 y los descriptores explícitos (0,32-0,33). "
      "Mammo-CLIP no gana pese a ser específico de mamografía; hipótesis sin comprobar: se preentrenó con mamografías completas, no con recortes de una masa.</p>")
    s7 = pd.read_csv(E7 / "summary.csv").pivot(index="extractor", columns="target", values="bal_acc_mean").reset_index()
    names7 = {"base_mascara": "Promedio en máscara (referencia)", "base_banda": "Solo banda del contorno", "base_mascara+banda": "Máscara + banda",
              "base_mascara+banda+sectores": "Máscara + banda + 8 sectores", "base_multicapa_mascara": "4 capas, máscara",
              "base_multicapa_mascara+banda": "4 capas, máscara + banda", "base_518_mascara": "Resolución 518",
              "small_mascara": "ViT-S", "large_mascara": "ViT-L"}
    s7["rep"] = s7.extractor.map(names7)
    s7 = s7.set_index("extractor").loc[list(names7)].reset_index()
    A("<p><b>exp007 · cómo agrupar.</b> Sobre DINOv2, ninguna forma de agrupar supera el promedio simple dentro de la máscara por encima del ruido. "
      "La hipótesis de que la banda del contorno y los sectores angulares conservan más forma <b>no se confirma</b> con una sonda lineal (los 8 sectores incluso bajan el margen). "
      "Tamaño del modelo y resolución tampoco importan.</p>")
    A("<details><summary>Tabla de exp007</summary><div class='scroll'>" + table(s7, ["rep", "shape", "margin", "malignant"], ["Variante", "Forma", "Margen", "Malignidad"],
                                                                                 {c: (lambda v: f(v)) for c in ("shape", "margin", "malignant")}) + "</div></details>")
    groups = {}
    for path in sorted(E8.glob("*/summary.json")):
        x = json.loads(path.read_text())
        groups.setdefault(re.sub(r"_s\d$", "", x["name"]), []).append(x)
    base8 = {r["target"] + "_" + r["test_mask"]: r["balanced_accuracy"] for r in groups["a0_congelado_sonda_lineal"][0]["linear_baseline"]}
    rows8 = [{"variante": "DINOv2 congelado + sonda lineal", "n": 1, "forma": f(base8["shape_predicha"]), "margen": f(base8["margin_predicha"]),
              "malignidad": f(base8["malignant_predicha"]), "ece": "—"}]
    labels8 = {"a1_cabezas_congelado": "Congelado + cabezas entrenadas", "a4_completo": "Ajuste completo del ViT",
               "a5_ultimos4_sin_malignidad": "Últimos 4 bloques, sin malignidad", "a2_ultimos4": "Últimos 4 bloques", "a3_ultimos8": "Últimos 8 bloques"}
    for key, label in labels8.items():
        g = groups.get(key, [])
        if not g:
            continue
        vals = lambda t_: [x["test_predicha"][t_]["balanced_accuracy"] for x in g]
        sd = lambda v: f" ± {f(float(np.std(v, ddof=1)))}" if len(v) > 1 else ""
        rows8.append({"variante": label, "n": len(g), "forma": f(np.mean(vals("shape"))) + sd(vals("shape")),
                      "margen": f(np.mean(vals("margin"))) + sd(vals("margin")), "malignidad": f(np.mean(vals("malignant"))),
                      "ece": f(np.mean([x["test_predicha"]["shape"]["ece_calibrated"] for x in g]))})
    A("<h3>exp008 · entrenar la representación</h3>")
    A("<p>DINOv2 con cabezas de forma, margen y malignidad, partición oficial, prueba con la máscara <b>predicha</b> por el segmentador (escenario real), calibración por temperatura en validación.</p>")
    A("<div class='scroll'>" + table(pd.DataFrame(rows8), ["variante", "n", "forma", "margen", "malignidad", "ece"],
                                       ["Variante", "Semillas", "Forma (0,25)", "Margen (0,20)", "Malignidad (0,50)", "ECE forma calibrado"]) + "</div>")
    A("<p><b>Lectura.</b> Entrenar cabezas sobre DINOv2 congelado sube +0,03 en forma y margen, estable entre semillas; ajustar el ViT entero no añade nada y varía más. "
      "La calibración por temperatura deja el error de calibración en ~0,05-0,07. <b>Recomendación:</b> DINOv2 congelado + cabezas calibradas como generador de los "
      "hallazgos estructurados que recibiría el LLM. El techo sigue siendo modesto (forma ~0,47, margen ~0,51): la variabilidad entre lectores de las etiquetas de CBIS-DDSM "
      "pone un límite desconocido a cualquier representación.</p>")

    # cascada
    c1 = json.loads((E9 / "cascade" / "summary_r1_enc_convnext_t_fp1.json").read_text())
    cb = json.loads((E9 / "cascade" / "summary_r1_base_fp1.json").read_text())
    c2 = json.loads((E9 / "cascade" / "summary_r1_enc_convnext_t_fp2.json").read_text())
    c4 = json.loads((E9 / "cascade" / "summary_r1_enc_convnext_t_fp4.json").read_text())
    fig9 = bars(["Oráculo\n(caja anotada)", "Oráculo, solo\ndetectadas", "Cascada, solo\ndetectadas", "Cascada,\ntodas las masas"],
                [("ConvNeXt-T", [c1["dice_oracle_all"], c1["dice_oracle_same_lesions"], c1["dice_cascade_detected"], c1["dice_cascade_all"]], "s1"),
                 ("ResNet-34 base", [cb["dice_oracle_all"], cb["dice_oracle_same_lesions"], cb["dice_cascade_detected"], cb["dice_cascade_all"]], "s2")],
                ymax=1.0, height=290)
    A("<h2>exp009-exp010 · La cascada realista: detector → segmentador en CBIS-DDSM completa</h2>")
    A("<p><span class='tag'>prueba oficial: 361 mamografías, 378 masas</span><span class='tag'>umbral fijado en validación a ≤ 1 FP/imagen</span></p>")
    A("<p>Hasta aquí todos los Dice partían de una ventana construida desde la caja del radiólogo. En la cascada, un detector busca la masa en la mamografía entera, "
      "de su caja sale la ventana y el segmentador la delinea. Una masa que el detector no encuentra cuenta Dice 0. Es la cifra que tendría un sistema real.</p>")
    A(f"<div class='fig'><h4>De dónde sale la pérdida de Dice</h4>{fig9}{legend([('ConvNeXt-T (ganador del laboratorio)', 's1'), ('ResNet-34 base', 's2')])}</div>")
    A(f"<div class='cards'><div class='card'><b>{f(c1['dice_cascade_all'])}</b><span>Dice realista de la cascada (todas las masas, ≤ 1 FP/imagen)</span></div>"
      f"<div class='card'><b>{f(c1['sensitivity'] * 100, 1)} %</b><span>masas que encuentra el detector a ese punto de operación</span></div>"
      f"<div class='card'><b>{f(c4['dice_cascade_all'])}</b><span>Dice de cascada permitiendo 4 FP/imagen (sensibilidad {f(c4['sensitivity'] * 100, 1)} %)</span></div></div>")
    A(f"<p><b>Lectura.</b> Delinear desde una caja predicha en lugar de la anotada cuesta solo {f(c1['dice_oracle_same_lesions'] - c1['dice_cascade_detected'], 2)} de Dice; "
      f"las masas que el detector no encuentra cuestan {f(c1['dice_cascade_detected'] - c1['dice_cascade_all'], 2)}. <b>El cuello de botella de la segmentación realista es la detección, "
      f"no el segmentador</b>: el mejor segmentador del laboratorio mueve el Dice de cascada solo {f(c1['dice_cascade_all'] - cb['dice_cascade_all'], 3)}.</p>")
    trade = pd.DataFrame([{"fp": "1", **{k: c1[k] for k in ("fp_per_image_test", "sensitivity", "dice_cascade_all", "dice_cascade_detected")}},
                          {"fp": "2", **{k: c2[k] for k in ("fp_per_image_test", "sensitivity", "dice_cascade_all", "dice_cascade_detected")}},
                          {"fp": "4", **{k: c4[k] for k in ("fp_per_image_test", "sensitivity", "dice_cascade_all", "dice_cascade_detected")}}])
    A("<div class='scroll'>" + table(trade, ["fp", "fp_per_image_test", "sensitivity", "dice_cascade_all", "dice_cascade_detected"],
                                       ["Objetivo FP/imagen (val.)", "FP/imagen en prueba", "Sensibilidad", "Dice cascada (todas)", "Dice cascada (detectadas)"],
                                       {c: (lambda v: f(v)) for c in ("fp_per_image_test", "sensitivity", "dice_cascade_all", "dice_cascade_detected")}) + "</div>")
    rows10 = []
    for name, label in (("exp009_cascada_cbis", "Base: Faster R-CNN, 1.536 px"), ("exp010_d1_fpnv2", "Faster R-CNN v2"), ("exp010_d2_jitter", "Variación de escala"),
                        ("exp010_d3_2048", "Resolución 2.048 px"), ("exp010_d4_v2_jitter_2048", "v2 + escala + 2.048")):
        hist = pd.read_csv(EXP / name / "faster_rcnn_r50_fpn" / "history.csv")
        sm = json.loads((EXP / name / "faster_rcnn_r50_fpn" / "summary.json").read_text())
        b = hist.loc[hist.val_mean_sens_center.idxmax()]
        rows10.append({"det": label, "val": f(b.val_mean_sens_center), "ep": int(b.epoch), "t1": f(sm["froc_center"]["1.0"]), "t4": f(sm["froc_center"]["4.0"]), "ap": f(sm["ap50"])})
    A("<h3>exp010 · ¿se puede mejorar el detector?</h3>")
    A("<div class='scroll'>" + table(pd.DataFrame(rows10), ["det", "val", "ep", "t1", "t4", "ap"],
                                       ["Detector", "Sensibilidad media (val.)", "Época elegida", "Sens. a 1 FP (prueba)", "Sens. a 4 FP (prueba)", "AP50 (prueba)"]) + "</div>")
    A("<p><b>Lectura.</b> Ninguna variante supera a la base en validación, y todas eligen épocas muy tempranas (2-7 de 24): con 1.043 mamografías de entrenamiento el límite "
      "parece ser la <b>cantidad de datos</b>, no la arquitectura ni la resolución. El siguiente paso con más valor esperado es entrenar el detector con VinDr-Mammo y CBIS-DDSM juntos.</p>")
    return "".join(out)


CSS = """
:root{color-scheme:light;--bg:#fcfcfb;--card:#ffffff;--ink:#0b0b0b;--ink2:#52514e;--muted:#7a7974;--line:#e4e3de;--grid:#ecebe6;
--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--warn:#fdf3dc;--warnink:#6b4a00;--bad:#fdeaea;--badink:#7a1f1f}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#141413;--card:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#9b9a92;--line:#2f2f2c;--grid:#2a2a27;
--s1:#3987e5;--s2:#d95926;--s3:#199e70;--warn:#2d2610;--warnink:#e8cf8a;--bad:#2e1818;--badink:#f0b4b4}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#141413;--card:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#9b9a92;--line:#2f2f2c;--grid:#2a2a27;
--s1:#3987e5;--s2:#d95926;--s3:#199e70;--warn:#2d2610;--warnink:#e8cf8a;--bad:#2e1818;--badink:#f0b4b4}
code{overflow-wrap:anywhere}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:28px 16px 80px}
h1{font-size:1.9rem;line-height:1.2;margin:.2em 0 .1em}h2{font-size:1.4rem;margin:2.2em 0 .3em;padding-top:.6em;border-top:1px solid var(--line)}
h3{font-size:1.05rem;margin:1.6em 0 .3em}p{margin:.5em 0}.sub{color:var(--ink2)}small,.note{color:var(--muted);font-size:.86rem}
.tag{display:inline-block;font-size:.75rem;padding:.1em .6em;border-radius:99px;border:1px solid var(--line);color:var(--ink2);margin-right:.4em}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:14px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card b{display:block;font-size:1.7rem;line-height:1.15}.card span{color:var(--ink2);font-size:.88rem}
.box{border-radius:8px;padding:10px 14px;margin:12px 0;font-size:.93rem}.warn{background:var(--warn);color:var(--warnink)}.bad{background:var(--bad);color:var(--badink)}
.fig{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 10px 8px;margin:10px 0}
.fig h4{margin:0 4px 4px;font-size:.95rem}.chart{width:100%;height:auto;display:block}
.grid{stroke:var(--grid);stroke-width:1}.axis{fill:var(--muted);font-size:11px}.val{fill:var(--ink);font-size:11px}
.err{stroke:var(--ink2);stroke-width:1.5}.ref{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:5 4}
.s1{fill:var(--s1);stroke:none}.s2{fill:var(--s2);stroke:none}.s3{fill:var(--s3);stroke:none}
polyline.line{fill:none;stroke-width:2.5}polyline.s1{stroke:var(--s1)}polyline.s2{stroke:var(--s2)}polyline.s3{stroke:var(--s3)}
circle.dot{stroke:var(--card);stroke-width:2}polygon.band{opacity:.16;stroke:none}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.85rem;color:var(--ink2);margin:2px 6px 2px}.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.sw.s1{background:var(--s1)}.sw.s2{background:var(--s2)}.sw.s3{background:var(--s3)}
.legend .ref{display:inline-block;width:18px;border-top:2px dashed var(--ink2);margin-right:6px;vertical-align:3px}
table{border-collapse:collapse;width:100%;font-size:.88rem}table.data th,table.data td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}
table.data th:first-child,table.data td:first-child{text-align:left}table.data thead th{color:var(--ink2);font-weight:600}
.scroll{overflow-x:auto}
table.cm{width:auto;margin:6px 0}table.cm th{font-weight:500;color:var(--ink2);padding:4px 8px;font-size:.8rem}table.cm th:not(.corner):not(:first-child){text-align:center}
table.cm td{text-align:center;padding:0;border:2px solid var(--card);min-width:54px;height:40px;background:color-mix(in srgb,var(--s1) var(--p),var(--card));border-radius:4px}
table.cm td span{color:var(--ink);font-weight:500;font-size:.85rem;text-shadow:0 0 3px var(--card)}table.cm td.diag{outline:1.5px solid var(--ink2);outline-offset:-3px}
.stack .fig{margin:10px 0}.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}
details{margin:8px 0}summary{cursor:pointer;color:var(--ink2);font-size:.9rem}
.toggle{float:right;font-size:.8rem;background:none;border:1px solid var(--line);color:var(--ink2);border-radius:6px;padding:3px 9px;cursor:pointer}
@media(max-width:560px){h1{font-size:1.5rem}.card b{font-size:1.4rem}}
"""


def build() -> str:
    # ---- exp002 ----
    s2 = pd.read_csv(E2 / "summary.csv")
    prior = pd.read_csv(E2 / "prior_control.csv")
    probe = pd.read_csv(E2 / "unet_resnet34" / "probe.csv")
    bd2 = pd.read_csv(E2 / "unet_resnet34" / "breakdown.csv")
    order = ["unetpp_resnet34", "unet_resnet34_scratch", "unet_resnet34", "segformer_mitb2"]
    s2 = s2.set_index("name").loc[order].reset_index()
    pc = prior.pivot(index="modelo", columns="condicion", values="dice_medio")
    circle = pc.loc["circulo centrado, sin mirar la imagen"]
    fig_e2 = bars([NAMES[n].split(" (")[0] if n != "unet_resnet34_scratch" else "U-Net sin preentrenar" for n in order] + ["Círculo fijo"],
                  [("Ventana centrada (evaluación habitual)", [pc.loc[n, "centrada"] for n in order] + [circle["centrada"]], "s1"),
                   ("Ventana desplazada al azar", [pc.loc[n, "desplazada"] for n in order] + [circle["desplazada"]], "s2")],
                  ymax=1.0, height=270)

    def probe_rows(tgt):
        d = probe[(probe.target == tgt) & (probe.test_mask == "anotada")]
        return d

    # ---- exp003 ----
    sm3 = json.loads((E3 / "eval_best" / "summary.json").read_text())
    sm3_last = json.loads((E3 / "eval_last" / "summary.json").read_text())
    froc = pd.read_csv(E3 / "eval_best" / "test_froc.csv")
    xs = [0.25, 0.5, 1.0, 2.0, 4.0]
    c = froc[froc.criterion == "center"].set_index("fp_per_image")
    i5 = froc[froc.criterion == "iou50"].set_index("fp_per_image")
    fig_froc = lines(xs, [("Centro dentro de la caja", c.sensitivity.tolist(), "s1"), ("IoU ≥ 0,5", i5.sensitivity.tolist(), "s2")],
                     xlabel="falsos positivos por imagen", ylabel="sensibilidad (masas halladas)", ymax=1.0,
                     bands=[(c.ci95_low.tolist(), c.ci95_high.tolist()), (i5.ci95_low.tolist(), i5.ci95_high.tolist())], xt=xs)
    hist = pd.read_csv(E3 / "history.csv")
    fig_hist = lines(hist.epoch.tolist(), [("AP50 en validación", hist.val_ap50.tolist(), "s1")], xlabel="época", ylabel="AP50 (validación)",
                     ymax=1.0, markers=False, xt=[1, 6, 12, 18, 24], height=230)
    per = pd.read_csv(E3 / "eval_best" / "test_per_lesion.csv")
    n_m = len(per)
    bk3 = pd.read_csv(E3 / "eval_best" / "test_breakdown.csv")
    bk3 = bk3[bk3.factor.isin(["birads", "density", "view"])]
    fig_bk3 = bars([f"{r.value.replace('DENSITY ', 'Densidad ')}\nn={r.n}" for r in bk3.itertuples()],
                   [("Sensibilidad a 1 FP/imagen (centro)", bk3.sens_at_1fp.tolist(), "s1")], ymax=1.0, height=270, width=760)
    n_found = int(per.detected_at_1fp.sum())

    # ---- exp004 ----
    s4 = pd.read_csv(E4 / "summary.csv")
    o4 = ["unetpp_resnet34", "unet_resnet34_scratch", "segformer_mitb2", "unet_resnet34"]
    cb = s4[s4.dataset.str.startswith("cbis")].set_index("model").box_iou_mediana
    vd = s4[s4.dataset == "vindr_mammo"].set_index("model").box_iou_mediana
    fig_e4 = bars([NAMES[m].split(" (")[0] if m != "unet_resnet34_scratch" else "U-Net sin preentrenar" for m in o4],
                  [("CBIS-DDSM, prueba (referencia)", [cb[m] for m in o4], "s1"), ("VinDr-Mammo, 1.226 masas", [vd[m] for m in o4], "s2")],
                  ymax=1.0, height=260)
    bk4 = pd.read_csv(E4 / "breakdown.csv")
    pv = bk4.pivot_table(index=["factor", "value"], columns="model", values="box_iou_mediana").reset_index()
    nn = bk4[bk4.model == "unet_resnet34"].set_index(["factor", "value"]).n
    pv["n"] = [nn[(a, b)] for a, b in zip(pv.factor, pv.value)]
    pv["grupo"] = pv.value.str.replace("DENSITY ", "Densidad ").str.replace("2812x2012", "imagen 2812×2012").str.replace("3518x2800", "imagen 3518×2800").str.replace("otro", "imagen otro tamaño")

    # ---- exp001 ----
    s1 = pd.read_csv(E1 / "summary.csv")
    cmp1 = pd.read_csv(E1 / "comparison.csv")
    cost = pd.read_csv(E1 / "cost.csv").set_index("extractor")
    tg = ["shape", "margin", "malignant"]
    ser, errs = [], []
    for ex, cls in (("shape_texture", "s1"), ("cnn_resnet50", "s2")):
        d = s1[s1.extractor == ex].set_index("target").loc[tg]
        ser.append((NAMES[ex], d.bal_acc_mean.tolist(), cls))
        errs.append(list(zip(d["bal_acc_p2.5"], d["bal_acc_p97.5"])))
    chances = s1[s1.extractor == "cnn_resnet50"].set_index("target").loc[tg].chance.tolist()
    fig_e1 = bars([f"{TARGETS[t]} ({int(round(1 / c0))} clases)" for t, c0 in zip(tg, chances)], ser, ymax=0.8, height=280, errors=errs,
                  ref=chance_ref(3, chances))
    cms = confusion_matrices()
    cm_html = ""
    for target in ("shape", "margin"):
        cm_html += f"<h3>{TARGETS[target]}: matrices de confusión</h3><div class='{'pair' if target == 'shape' else 'stack'}'>"
        for ex in ("shape_texture", "cnn_resnet50"):
            counts, labels = cms[(ex, target)]
            norm = counts / counts.sum(axis=1, keepdims=True)
            bal = np.mean(np.diag(norm))
            cm_html += f"<div class='fig'><h4>{NAMES[ex]} · exactitud balanceada {f(bal)}</h4><div class='scroll'>{heat(norm, labels, labels, counts=counts)}</div></div>"
        cm_html += "</div>"
    cmp1 = cmp1.set_index("target").loc[tg].reset_index()
    cmp1["objetivo"] = cmp1.target.map(TARGETS)
    cmp1["intervalo"] = [f"[{f(a, 3)} ; {f(b, 3)}]" for a, b in zip(cmp1["diff_p2.5"], cmp1["diff_p97.5"])]

    # ---- ensamblado ----
    e2_probe = probe[(probe.test_mask == "anotada") & probe.representation.isin(["handcrafted (forma+margen+textura)", "embedding del segmentador, dentro de la mascara"])].copy()
    e2_probe["rep"] = e2_probe.representation.map(lambda r: "Descriptores explícitos" if r.startswith("handcrafted") else "Embedding del segmentador")
    e2_probe["objetivo"] = e2_probe.target.map(TARGETS)
    e2_probe["ic"] = [f"[{f(a)} ; {f(b)}]" for a, b in zip(e2_probe.ci95_low, e2_probe.ci95_high)]

    h = []
    A = h.append
    A(f"<!doctype html><html lang='es'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
      f"<title>Informe de experimentos</title><style>{CSS}</style></head><body><div class='wrap'>")
    A("<button class='toggle' onclick=\"var r=document.documentElement;r.dataset.theme=(r.dataset.theme==='dark'||(!r.dataset.theme&&matchMedia('(prefers-color-scheme:dark)').matches))?'light':'dark'\">claro / oscuro</button>")
    A("<span class='tag'>Tesis · OE2 y OE3</span><span class='tag'>Actualizado el 21/10/2026</span>")
    A("<h1>Qué probamos y cómo nos fue</h1><p class='sub'>Diez experimentos sobre mamografías: segmentar la masa (exp002 y el laboratorio exp005), encontrarla en la imagen completa "
      "(exp003, exp009, exp010), comprobar si lo aprendido sirve en otra base (exp004) y medir qué embedding conserva la forma y el margen que el informe necesita (exp001, exp006-exp008).</p>")

    A("<div class='cards'>")
    A(f"<div class='card'><b>{f(sm3['froc_center']['1.0'] * 100, 1)} %</b><span>de las masas halladas con ≤ 1 falso positivo por imagen (detector, criterio del centro)</span></div>")
    A(f"<div class='card'><b>{f(vd['unet_resnet34'], 2)} vs {f(cb['unet_resnet34'], 2)}</b><span>coherencia de cajas en VinDr frente a CBIS-DDSM (U-Net): la segmentación casi no pierde al cambiar de base</span></div>")
    _c = json.loads((E9 / "cascade" / "summary_r1_enc_convnext_t_fp1.json").read_text())
    A(f"<div class='card'><b>{f(_c['dice_cascade_all'], 2)} vs {f(_c['dice_oracle_all'], 2)}</b><span>Dice realista de la cascada frente al de la ventana regalada: el cuello de botella es la detección</span></div>")
    A("<div class='card'><b>0,47 / 0,51</b><span>forma / margen con el mejor embedding (DINOv2 + cabezas calibradas), con azar en 0,25 / 0,20</span></div>")
    A("</div>")

    A("<div class='box warn'><b>Dos advertencias antes de leer nada.</b> (1) Todo es una sola semilla y son líneas base sin ajustar: diferencias pequeñas no se pueden distinguir del ruido. "
      "(2) <b>Error propio corregido hoy:</b> la primera evaluación del detector daba 100 % de sensibilidad por un fallo en mi código del FROC (las masas sin ninguna detección contaban como halladas). "
      "Ya está corregido, cubierto por una prueba y reevaluado; las cifras de abajo son las correctas, y los ficheros erróneos están aislados en <code>_invalido_error_froc/</code>.</div>")

    # exp002
    A("<h2>exp002 · Segmentar la masa (11/10)</h2>")
    A("<p><span class='tag'>CBIS-DDSM</span><span class='tag'>4 arquitecturas</span><span class='tag'>prueba oficial, 378 masas</span></p>")
    A("<p>Se le da al modelo una ventana alrededor de la masa (construida desde la caja anotada) y tiene que dibujar su contorno. Se midió el Dice medio, que va de 0 (nada en común) a 1 (idéntico).</p>")
    A(f"<div class='fig'><h4>Dice medio en la prueba</h4>{fig_e2}{legend([('Ventana centrada en la masa (la evaluación habitual)', 's1'), ('Ventana desplazada al azar', 's2')])}</div>")
    A(f"<p><b>Lectura.</b> Los cuatro modelos quedan entre {f(s2.test_dice_mean.min())} y {f(s2.test_dice_mean.max())}, pero un círculo de tamaño fijo que no mira la imagen ya saca {f(circle['centrada'])}: "
      "con la masa siempre al centro, la evaluación habitual casi no distingue un modelo de un círculo. Al desplazar la ventana el círculo se hunde a "
      f"{f(circle['desplazada'])} y los modelos se mantienen (0,82-0,83): sí localizan la masa. La arquitectura y el preentrenamiento no cambian el resultado.</p>")
    A("<details><summary>Dónde falla (U-Net / ResNet-34): Dice por subtlety y densidad</summary><div class='scroll'>")
    sub = bd2[bd2.factor.isin(["subtlety", "breast_density"])].copy()
    sub["factor"] = sub.factor.map({"subtlety": "Sutileza (1 = muy sutil)", "breast_density": "Densidad mamaria (1-4)"})
    A(table(sub, ["factor", "value", "n", "dice_mean", "dice_median"], ["Factor", "Valor", "n", "Dice medio", "Dice mediana"], {"dice_mean": lambda v: f(v), "dice_median": lambda v: f(v)}))
    A("</div></details>")
    A("<h3>Sonda lineal: cuánta forma y margen deja leer el embedding</h3>")
    A("<p>Un clasificador lineal sobre el vector de la masa, medido con exactitud balanceada. No puede inventar información: si acierta, el vector ya la traía.</p><div class='scroll'>")
    A(table(e2_probe, ["objetivo", "rep", "dim", "chance", "balanced_accuracy", "ic"], ["Objetivo", "Representación", "Dim.", "Azar", "Exactitud bal.", "IC 95 %"],
            {"chance": lambda v: f(v, 2), "balanced_accuracy": lambda v: f(v)}))
    A("</div>")

    # exp003
    A("<h2>exp003 · Encontrar la masa en la mamografía completa (VinDr-Mammo)</h2>")
    A("<p><span class='tag'>Faster R-CNN ResNet-50 FPN</span><span class='tag'>prueba oficial: 4.000 imágenes, 237 masas</span><span class='tag'>62 min de entrenamiento</span></p>")
    A("<p>Aquí nadie le dice dónde está la masa: es el escenario real, y casi todas las imágenes no tienen ninguna. "
      "Se mide con <b>FROC</b>: qué fracción de las masas se encuentra permitiendo cierto número de falsos positivos por imagen. "
      "Hay dos criterios de acierto: <i>centro dentro de la caja anotada</i> (laxo) e <i>IoU ≥ 0,5</i> (estricto).</p>")
    A(f"<div class='fig'><h4>Curva FROC en la prueba (banda = IC 95 % por bootstrap sobre imágenes)</h4>{fig_froc}"
      f"{legend([('Centro dentro de la caja', 's1'), ('IoU ≥ 0,5', 's2')])}</div>")
    A("<div class='scroll'>" + table(froc.assign(criterio=froc.criterion.map({"center": "Centro", "iou50": "IoU ≥ 0,5"}), ic=[f"[{f(a)} ; {f(b)}]" for a, b in zip(froc.ci95_low, froc.ci95_high)]),
                                       ["criterio", "fp_per_image", "sensitivity", "ic"], ["Criterio", "FP por imagen", "Sensibilidad", "IC 95 %"],
                                       {"fp_per_image": lambda v: f(v, 2), "sensitivity": lambda v: f(v)}) + "</div>")
    A(f"<p><b>Lectura.</b> La curva se aplana a partir de 1 FP/imagen en {f(sm3['froc_center']['1.0'] * 100, 1)} % (centro) y {f(sm3['froc_iou50']['1.0'] * 100, 1)} % (IoU ≥ 0,5): "
      f"permitir más falsos positivos no encuentra más masas, porque ninguna de las detecciones del modelo acierta a {237 - n_found} de las 237 masas. "
      f"El AP50 es {f(sm3['ap50'])} en la prueba frente a {f(sm3['val_ap50'])} en validación; la diferencia es esperable porque la validación tiene 35 % de imágenes con masa y la prueba, 5,5 %. "
      "No se compara con la literatura aquí: hay que verificar primero su protocolo (criterio de acierto y partición).</p>")
    A("<div class='fig'><h4>Sensibilidad a 1 FP/imagen por subgrupo (criterio del centro)</h4>" + fig_bk3 + "</div>")
    A("<p class='note'>Los subgrupos son pequeños (BI-RADS 5: 26 masas; densidad B y D: 27 y 23) y sus intervalos muy anchos: que BI-RADS 5 salga en 1,0 no es una diferencia demostrada.</p>")
    A("<h3>Resumen de aciertos y fallos en la prueba (punto de 1 FP/imagen, criterio del centro)</h3>")
    A(f"<div class='scroll'><table class='data'><thead><tr><th></th><th>Masas</th><th>Proporción</th></tr></thead><tbody>"
      f"<tr><td>Masas halladas (verdaderos positivos)</td><td>{n_found}</td><td>{f(n_found / n_m)}</td></tr>"
      f"<tr><td>Masas no halladas (falsos negativos)</td><td>{n_m - n_found}</td><td>{f(1 - n_found / n_m)}</td></tr></tbody></table></div>")
    A("<details><summary>Entrenamiento y selección de época</summary>"
      f"<div class='fig'><h4>AP50 en validación por época</h4>{fig_hist}</div>"
      f"<p class='note'>La época se eligió con la sensibilidad de validación calculada con el código que tenía el error. Por eso se evaluó también el último modelo (época 24) como comprobación: "
      f"sensibilidad a 1 FP/imagen {f(sm3_last['froc_center']['1.0'])} (centro) y {f(sm3_last['froc_iou50']['1.0'])} (IoU ≥ 0,5), frente a {f(sm3['froc_center']['1.0'])} y {f(sm3['froc_iou50']['1.0'])} de la época 18. "
      "Las diferencias caen dentro del intervalo de confianza: la selección no cambia la conclusión. El AP50 de validación está plano desde la época 6.</p></details>")

    # exp004
    A("<h2>exp004 · ¿Sirve en otra base? Transferencia a VinDr-Mammo</h2>")
    A("<p><span class='tag'>4 modelos de exp002</span><span class='tag'>sin reentrenar</span><span class='tag'>1.226 masas</span></p>")
    A("<p>Los segmentadores se entrenaron con CBIS-DDSM (película digitalizada) y se aplican tal cual a VinDr (mamografía digital directa, otro país y otros equipos). "
      "VinDr no tiene máscaras, así que no hay Dice: se mide cuánto coincide la caja de la máscara predicha con la caja del radiólogo (IoU mediano de cajas).</p>")
    A(f"<div class='fig'><h4>IoU mediano entre la caja predicha y la anotada</h4>{fig_e4}{legend([('CBIS-DDSM, prueba (referencia)', 's1'), ('VinDr-Mammo', 's2')])}</div>")
    A("<p><b>Lectura.</b> La caída entre bases es pequeña (de 0,006 a 0,023 según el modelo) y ningún modelo deja masas sin predicción. "
      "<span class='note'>Control: el resultado de U-Net/ResNet-34 reproduce exactamente el de exp002 (0,769 y 0,746).</span> "
      "Es una <b>comprobación débil</b>: la ventana sale de la caja anotada y se compara con esa misma caja, por lo que no mide localización ni forma.</p>")
    A("<details><summary>Desglose en VinDr por BI-RADS, densidad, vista y tamaño de imagen (IoU mediano de cajas)</summary><div class='scroll'>")
    A(table(pv, ["grupo", "n", "unet_resnet34", "unet_resnet34_scratch", "unetpp_resnet34", "segformer_mitb2"], ["Grupo", "n", "U-Net", "U-Net sin preentr.", "U-Net++", "SegFormer"],
            {m: (lambda v: f(v)) for m in ("unet_resnet34", "unet_resnet34_scratch", "unetpp_resnet34", "segformer_mitb2")}))
    A("</div><p class='note'>Las imágenes de 2812×2012 (183 masas) son las de peor coincidencia en los cuatro modelos; el tamaño de imagen es solo un indicio del equipo, no una identificación.</p></details>")

    # exp001
    A("<h2>exp001 · ¿Qué familia de características conserva forma y margen?</h2>")
    A("<p><span class='tag'>CBIS-DDSM</span><span class='tag'>1.696 masas, 892 pacientes</span><span class='tag'>validación cruzada 5×5 agrupada por paciente</span></p>")
    A("<p>Se le da a cada representación la masa ya segmentada con la máscara del radiólogo y se entrena el mismo clasificador lineal para predecir su forma, su margen y si es maligna. "
      "Se comparan dos de las cuatro familias previstas: <b>descriptores explícitos</b> (40 números de forma, borde y textura) y <b>ResNet-50 preentrenada en ImageNet</b> (2.048 números). "
      "Las líneas punteadas son el azar.</p>")
    A(f"<div class='fig'><h4>Exactitud balanceada (media de 25 pliegues; barra = percentiles 2,5-97,5 de los pliegues)</h4>{fig_e1}"
      f"{legend([(NAMES['shape_texture'], 's1'), (NAMES['cnn_resnet50'], 's2')])}<div class='legend'><span><i class='ref'></i>azar</span></div></div>")
    A("<p><b>Lectura.</b> En forma y margen las dos familias quedan apenas por encima del azar (0,32-0,33 con azar en 0,25 y 0,20) y <b>no se distinguen entre sí</b>: "
      "en los tres objetivos el intervalo de la diferencia incluye el cero. La malignidad sí se lee algo mejor (0,63, azar 0,50). "
      "Es coherente con exp002: el cuello de botella parece ser la representación, no la segmentación.</p>")
    A("<div class='scroll'>" + table(cmp1, ["objetivo", "mean_a", "mean_b", "mean_diff_a_minus_b", "intervalo", "p_holm"],
                                       ["Objetivo", "ResNet-50", "Explícitos", "Diferencia (ResNet − explícitos)", "Intervalo de la diferencia", "p (Holm)"],
                                       {"mean_a": lambda v: f(v), "mean_b": lambda v: f(v), "mean_diff_a_minus_b": lambda v: f(v, 3), "p_holm": lambda v: f(v, 2)}) + "</div>")
    A("<p class='note'>Los 25 pliegues comparten datos y no son independientes, así que el p-valor es orientativo; manda el intervalo de la diferencia.</p>")
    A("<h3>Costo de extracción</h3><div class='scroll'><table class='data'><thead><tr><th>Extractor</th><th>Dimensión</th><th>ms por masa</th><th>Dispositivo</th><th>Fallos</th></tr></thead><tbody>")
    for ex in ("shape_texture", "cnn_resnet50"):
        r = cost.loc[ex]
        A(f"<tr><td>{NAMES[ex]}</td><td>{int(r['dim'])}</td><td>{f(r.seconds_per_lesion_mean * 1000, 1)}</td><td>{'CPU' if r.device == 'cpu' else 'GPU'}</td><td>{int(r.failed)}</td></tr>")
    A("</tbody></table></div>")
    A(cm_html)
    A("<p class='note'>Matrices fuera de muestra (repetición 0 de la validación cruzada): cada masa se predice una vez con un modelo que no la vio ni vio a su paciente. "
      "Filas = clase real, normalizadas a 1; el número absoluto está en la ayuda al pasar el cursor. Una diagonal clara sería un modelo que acierta; aquí lo habitual es que la predicción se reparta por varias clases.</p>")

    A(lab_sections())

    # cierre
    A("<h2>Qué NO se puede concluir todavía</h2><ul>"
      "<li>Las diferencias entre segmentadores son pequeñas (≤ 0,007 de Dice desplazado) aunque estables entre semillas; con otra partición podrían cambiar de orden.</li>"
      "<li>El techo del embedding (forma ~0,47, margen ~0,51) mezcla la capacidad de la representación con la variabilidad entre lectores de las etiquetas de CBIS-DDSM; no se ha medido esta última.</li>"
      "<li>En CBIS-DDSM (masas) no hay imágenes sin lesión: los falsos positivos por imagen de la cascada solo se miden sobre imágenes con masa.</li>"
      "<li>Que agrupar por contorno y sectores no sirva vale para una sonda lineal; un proyector no lineal del VLM podría aprovecharlos.</li>"
      "<li>No se compara con cifras de la literatura sin verificar antes su protocolo.</li></ul>")
    A("<h2>Siguientes pasos propuestos</h2><ol>"
      "<li><b>Detector con más datos</b>: entrenar con VinDr-Mammo + CBIS-DDSM; es la palanca con más efecto sobre el Dice realista.</li>"
      "<li><b>Hallazgos estructurados de extremo a extremo</b>: cabezas calibradas de exp008 sobre la máscara de la cascada, y su evaluación slot a slot con el LLM (OE4).</li>"
      "<li>Confirmar con Noel la licencia de Mammo-CLIP (CC BY-NC-SA 4.0) antes de usarlo en el modelo final.</li></ol>")
    A("<p class='note'>Generado por <code>BreastMassFeatureExtraction/scripts/make_informe.py</code> a partir de <code>outputs/experiments/</code>.</p>")
    A("</div></body></html>")
    return "".join(h)


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
    print(f"escrito {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
