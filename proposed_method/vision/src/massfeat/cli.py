"""Interfaz de linea de comandos.

    massfeat info                    comprueba el entorno y las rutas configuradas
    massfeat datasets                que ofrece cada base frente a los requisitos
    massfeat extractors              extractores registrados y su estado
    massfeat curate dmid             normaliza una base y escribe registros e informe
    massfeat split dmid              construye la particion y su manifiesto
    massfeat download cbis_ddsm      baja de TCIA el subconjunto de masas
    massfeat seg-prepare             indexa CBIS-DDSM y construye los parches
    massfeat seg-train CONFIG        entrena y mide los segmentadores de un experimento
    massfeat seg-analyze CONFIG M    desglose, explicabilidad y sonda lineal del modelo M
    massfeat det-prepare CONFIG      decodifica y cachea VinDr-Mammo para el detector
    massfeat det-train CONFIG        entrena el detector de masas y lo mide en prueba (exp003)
    massfeat det-eval CONFIG         vuelve a medir en prueba el mejor detector ya entrenado
    massfeat seg-transfer CONFIG     segmentadores de CBIS-DDSM aplicados a VinDr-Mammo (exp004)
    massfeat families-run CONFIG     compara familias de extraccion con sonda lineal (exp001)

Los comandos de GPU aceptan --wait-gpu MIB: esperan hasta que alguna GPU tenga esa
memoria libre, la fijan y escriben su estado en --status (JSON). Util en un servidor
compartido, donde lanzar sin mirar termina en fallo de memoria.

Todos los comandos escriben bajo `outputs/`, que esta en .gitignore. Lo que se
versiona son los configs que los producen, no los productos.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from massfeat import __version__


def _print_table(rows: list[list[str]], headers: list[str]) -> None:
    widths = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)))


def cmd_info(args) -> int:
    from massfeat.config import ENV_DATA_ROOT, PATHS_FILE, ConfigError, Paths

    print(f"massfeat {__version__}")
    print(f"python  {sys.version.split()[0]}")
    try:
        import torch

        print(f"torch   {torch.__version__} (cuda disponible: {torch.cuda.is_available()})")
    except ImportError:
        print("torch   no instalado")

    print()
    try:
        paths = Paths.load()
    except ConfigError as exc:
        print(f"rutas   SIN CONFIGURAR\n\n{exc}")
        return 1

    print(f"rutas   {PATHS_FILE if PATHS_FILE.exists() else ENV_DATA_ROOT}")
    print(f"datos   {paths.data_root}")
    print(f"salidas {paths.outputs}")
    if paths.datasets:
        print()
        rows = [
            [name, str(root), "presente" if root.exists() else "AUSENTE"]
            for name, root in sorted(paths.datasets.items())
        ]
        _print_table(rows, ["base", "ruta", "estado"])
    return 0


def cmd_datasets(args) -> int:
    from massfeat.data.curation import CURATORS

    rows = []
    for name, curator in sorted(CURATORS.items()):
        cap = curator.capabilities
        unmet = cap.unmet_requirements()
        rows.append(
            [
                name,
                "si" if cap.has_mass_shape else "no",
                "si" if cap.has_mass_margin else "no",
                "si" if cap.has_patient_id else "NO",
                cap.roi_kind,
                "si" if cap.has_free_text_report else "no",
                f"{cap.bit_depth} bit",
                "cumple" if not unmet else f"falta: {', '.join(unmet)}",
            ]
        )
    _print_table(
        rows,
        ["base", "forma", "margen", "id pac.", "roi", "informe", "bits", "requisitos"],
    )
    print()
    print("Los requisitos son los del objetivo del proyecto: forma y margen por masa,")
    print("delimitacion de la lesion e identificador de paciente. Ver docs/datasets.md.")
    return 0


def cmd_extractors(args) -> int:
    import massfeat.features as F

    rows = []
    for name in F.available():
        try:
            extractor = F.build(name)
            info = extractor.describe()
            state = "pendiente" if info.get("implemented") is False else "implementado"
            rows.append([name, info.get("family", "?"), str(info.get("dim", "?")), state])
        except Exception as exc:  # noqa: BLE001
            rows.append([name, "?", "?", f"error: {type(exc).__name__}"])
    _print_table(rows, ["extractor", "familia", "dim", "estado"])
    return 0


def cmd_curate(args) -> int:
    from massfeat.config import Paths
    from massfeat.data.curation import CURATORS, records_to_dataframe

    if args.dataset not in CURATORS:
        print(f"Base desconocida: {args.dataset}. Conocidas: {sorted(CURATORS)}", file=sys.stderr)
        return 2

    paths = Paths.load()
    root = Path(args.root) if args.root else paths.dataset(args.dataset)

    curator = CURATORS[args.dataset](root)
    records, report = curator.curate()

    out_dir = paths.outputs / "curation" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = records_to_dataframe(records)
    frame.to_csv(out_dir / "records.csv", index=False, encoding="utf-8")
    report.save(out_dir / "report.json")

    print(f"{args.dataset}: {report.records} lesiones sobre {report.images} imagenes")
    if report.patients:
        print(f"  pacientes: {report.patients}")
    if report.issues:
        print("  incidencias:")
        for issue in report.issues:
            print(f"    - {issue}")
    print(f"  escrito: {out_dir / 'records.csv'}")
    print(f"  escrito: {out_dir / 'report.json'}")
    return 0


def cmd_split(args) -> int:
    from massfeat.config import Paths
    from massfeat.data.curation import CURATORS
    from massfeat.data.splits import LeakageRisk, describe, make_split

    paths = Paths.load()
    root = Path(args.root) if args.root else paths.dataset(args.dataset)
    records, _ = CURATORS[args.dataset](root).curate()

    try:
        split = make_split(
            records,
            name=args.name or f"{args.dataset}_default",
            test_size=args.test_size,
            val_size=args.val_size,
            seed=args.seed,
            allow_image_level=args.allow_image_level,
        )
    except LeakageRisk as exc:
        print(f"\nPARTICION RECHAZADA\n\n{exc}\n", file=sys.stderr)
        return 3

    out = paths.outputs / "splits" / f"{split.name}.json"
    split.save(out)
    print(f"particion '{split.name}' agrupada por {split.grouping}")
    print(f"  libre de fuga: {'si' if split.leak_free else 'NO'}")
    for warning in split.warnings:
        print(f"  aviso: {warning}")
    print(f"  tamanos: {split.sizes}")
    print(f"  escrito: {out}")
    if args.describe:
        print(json.dumps(describe(split, records), indent=2, ensure_ascii=False))
    return 0


def cmd_download(args) -> int:
    from massfeat.config import Paths
    from massfeat.data.download import download_cbis_ddsm_mass

    if args.dataset != "cbis_ddsm":
        print("Solo esta automatizada la descarga de cbis_ddsm.", file=sys.stderr)
        return 2
    summary = download_cbis_ddsm_mass(Paths.load().datasets["cbis_ddsm"], workers=args.workers)
    print(json.dumps(summary, indent=2))
    return 1 if summary["failed"] else 0


def cmd_seg_prepare(args) -> int:
    from massfeat.config import Paths
    from massfeat.detection.cbis_index import build_index, save_index
    from massfeat.detection.patches import build_patches

    paths = Paths.load()
    out_dir = paths.datasets["cbis_ddsm_patches"]
    entries = build_index(paths.dataset("cbis_ddsm"))
    index_csv = save_index(entries, out_dir / "index.csv")
    unusable = [e for e in entries if not e.usable]
    print(f"indice: {len(entries)} masas, {len(unusable)} sin resolver")
    for entry in unusable[:10]:
        print(f"  - {entry.lesion_id}: {entry.problem}")
    report = build_patches(index_csv, out_dir, size=args.size, context=args.context)
    bad = report[report.problem != ""]
    print(f"parches: {len(report) - len(bad)} construidos, {len(bad)} descartados")
    for _, row in bad.head(10).iterrows():
        print(f"  - {row.lesion_id}: {row.problem}")
    print(f"  escrito: {out_dir}")
    return 0


def cmd_seg_train(args) -> int:
    from massfeat.detection.segmentation import run_experiment

    for row in run_experiment(args.config, only=args.only):
        print(json.dumps(row, indent=2))
    return 0


def cmd_seg_analyze(args) -> int:
    from massfeat.detection import analysis

    print(analysis.breakdown(args.config, args.model).to_string(index=False))
    print(json.dumps(analysis.explain(args.config, args.model), indent=2))
    print(analysis.probe(args.config, args.model).to_string(index=False))
    return 0


def _gpu_gate(args, label: str) -> None:
    """Si se pidio, espera una GPU libre y la fija antes de que torch toque CUDA."""
    if getattr(args, "wait_gpu", None):
        from massfeat.utils.gpu import wait_for_gpu

        wait_for_gpu(args.wait_gpu, status_file=args.status, label=label)


def cmd_det_prepare(args) -> int:
    from massfeat.detection import detector

    detector.prepare(args.config, workers=args.workers)
    return 0


def cmd_det_train(args) -> int:
    _gpu_gate(args, args.label or "exp003")
    from massfeat.detection import detector

    print(json.dumps(detector.train(args.config, smoke=args.smoke, status=args.status,
                                    label=args.label or "exp003"), indent=2))
    return 0


def cmd_det_eval(args) -> int:
    _gpu_gate(args, args.label or "exp003")
    from massfeat.detection import detector

    detector.evaluate_saved(args.config, checkpoint=args.checkpoint)
    return 0


def cmd_seg_transfer(args) -> int:
    _gpu_gate(args, args.label or "exp004")
    from massfeat.detection import transfer

    print(transfer.run(args.config, smoke=args.smoke, status=args.status,
                       label=args.label or "exp004").to_string(index=False))
    return 0


def cmd_families_run(args) -> int:
    _gpu_gate(args, args.label or "exp001")
    from massfeat.evaluation import families

    families.run(args.config, smoke=args.smoke, status=args.status, label=args.label or "exp001")
    return 0


def cmd_lab_run(args) -> int:
    from massfeat.config import load_yaml
    from massfeat.detection import seg_lab

    config = load_yaml(args.config)
    for spec in config["runs"]:
        if args.only and spec["name"] != args.only:
            continue
        summary = seg_lab.run(spec, config, smoke=args.smoke)
        print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, (dict, list))}, indent=2))
    return 0


def cmd_attr_run(args) -> int:
    from massfeat.config import load_yaml
    from massfeat.features import attribute_finetune

    config = load_yaml(args.config)
    for spec in config["runs"]:
        if args.only and spec["name"] != args.only:
            continue
        summary = attribute_finetune.run(spec, config, smoke=args.smoke)
        print(json.dumps(summary, indent=1, default=str)[:4000])
    return 0


def cmd_cascade_prepare(args) -> int:
    from massfeat.detection import cbis_cascade

    cbis_cascade.prepare(args.config, workers=args.workers)
    return 0


def cmd_cascade_eval(args) -> int:
    _gpu_gate(args, args.label or "exp009")
    from massfeat.config import load_yaml
    from massfeat.detection import cbis_cascade

    if args.run:
        import yaml

        config = load_yaml(args.config)
        config["segmenter"] = {**config["segmenter"], "run": args.run, "tta": args.tta}
        tmp = Path(args.config).with_name(f".cascade_{args.run}.yaml")
        tmp.write_text(yaml.safe_dump(config), encoding="utf-8")
        cbis_cascade.evaluate(tmp, fp_per_image=args.fp)
        tmp.unlink()
    else:
        cbis_cascade.evaluate(args.config, fp_per_image=args.fp)
    return 0


def cmd_fp_filter(args) -> int:
    _gpu_gate(args, args.label or "exp014")
    from massfeat.detection import fp_reducer

    fp_reducer.run(args.config, min_score=args.min_score, max_candidates=args.max_candidates)
    return 0


def cmd_lab_queue(args) -> int:
    from massfeat.detection import seg_lab

    seg_lab.dispatch(args.config, gpus=tuple(int(g) for g in args.gpus.split(",")), per_gpu=args.per_gpu,
                     need_mib=args.need_mib, status=args.status)
    return 0


def cmd_lab_explain(args) -> int:
    from massfeat.detection import seg_lab

    print(json.dumps(seg_lab.reexplain(args.config, args.only), indent=2))
    return 0


def cmd_lab_collect(args) -> int:
    from massfeat.detection import seg_lab

    import pandas as pd

    pd.set_option("display.width", 250)
    print(seg_lab.collect(args.config).to_string(index=False))
    return 0


def _add_gpu_options(parser, smoke: bool = True) -> None:
    parser.add_argument("--wait-gpu", type=int, metavar="MIB",
                        help="espera una GPU con esta memoria libre y la fija antes de empezar")
    parser.add_argument("--status", help="JSON donde se anota el estado del trabajo")
    parser.add_argument("--label", help="nombre del trabajo en el JSON de estado")
    if smoke:
        parser.add_argument("--smoke", action="store_true",
                            help="prueba de humo: lote minimo para validar el flujo, sin resultados")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="massfeat", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=f"massfeat {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="comprueba entorno y rutas").set_defaults(func=cmd_info)
    sub.add_parser("datasets", help="capacidades de cada base").set_defaults(func=cmd_datasets)
    sub.add_parser("extractors", help="extractores registrados").set_defaults(func=cmd_extractors)

    p_curate = sub.add_parser("curate", help="normaliza una base de datos")
    p_curate.add_argument("dataset")
    p_curate.add_argument("--root", help="ruta a la base, si no es la de paths.yaml")
    p_curate.set_defaults(func=cmd_curate)

    p_split = sub.add_parser("split", help="construye una particion")
    p_split.add_argument("dataset")
    p_split.add_argument("--root")
    p_split.add_argument("--name")
    p_split.add_argument("--test-size", type=float, default=0.2)
    p_split.add_argument("--val-size", type=float, default=0.1)
    p_split.add_argument("--seed", type=int, default=20260922)
    p_split.add_argument(
        "--allow-image-level",
        action="store_true",
        help="autoriza agrupar por imagen cuando la base no publica identificador "
        "de paciente; la particion queda marcada como no libre de fuga",
    )
    p_split.add_argument("--describe", action="store_true")
    p_split.set_defaults(func=cmd_split)

    p_download = sub.add_parser("download", help="descarga una base de datos")
    p_download.add_argument("dataset")
    p_download.add_argument("--workers", type=int, default=12)
    p_download.set_defaults(func=cmd_download)

    p_prepare = sub.add_parser("seg-prepare", help="indice y parches de CBIS-DDSM")
    p_prepare.add_argument("--size", type=int, default=768)
    p_prepare.add_argument("--context", type=float, default=3.0)
    p_prepare.set_defaults(func=cmd_seg_prepare)

    p_train = sub.add_parser("seg-train", help="entrena los segmentadores de un experimento")
    p_train.add_argument("config")
    p_train.add_argument("--only", help="solo el modelo con este nombre")
    p_train.set_defaults(func=cmd_seg_train)

    p_analyze = sub.add_parser("seg-analyze", help="analiza un segmentador entrenado")
    p_analyze.add_argument("config")
    p_analyze.add_argument("model")
    p_analyze.set_defaults(func=cmd_seg_analyze)

    p_dprep = sub.add_parser("det-prepare", help="cache de VinDr-Mammo para el detector")
    p_dprep.add_argument("config")
    p_dprep.add_argument("--workers", type=int, default=24)
    p_dprep.set_defaults(func=cmd_det_prepare)

    p_dtrain = sub.add_parser("det-train", help="entrena y mide el detector de masas")
    p_dtrain.add_argument("config")
    _add_gpu_options(p_dtrain)
    p_dtrain.set_defaults(func=cmd_det_train)

    p_deval = sub.add_parser("det-eval", help="mide en prueba el mejor detector entrenado")
    p_deval.add_argument("config")
    _add_gpu_options(p_deval, smoke=False)
    p_deval.add_argument("--checkpoint", choices=["best", "last"], default="best")
    p_deval.set_defaults(func=cmd_det_eval)

    p_transfer = sub.add_parser("seg-transfer", help="segmentadores de CBIS-DDSM sobre VinDr")
    p_transfer.add_argument("config")
    _add_gpu_options(p_transfer)
    p_transfer.set_defaults(func=cmd_seg_transfer)

    p_families = sub.add_parser("families-run", help="familias de extraccion con sonda lineal")
    p_families.add_argument("config")
    _add_gpu_options(p_families)
    p_families.set_defaults(func=cmd_families_run)

    p_lab = sub.add_parser("lab-run", help="una o todas las corridas del laboratorio de segmentacion")
    p_lab.add_argument("config")
    p_lab.add_argument("--only")
    p_lab.add_argument("--smoke", action="store_true")
    p_lab.set_defaults(func=cmd_lab_run)

    p_attr = sub.add_parser("attr-run", help="codificador de atributos BI-RADS ajustado (exp008)")
    p_attr.add_argument("config")
    p_attr.add_argument("--only")
    p_attr.add_argument("--smoke", action="store_true")
    p_attr.set_defaults(func=cmd_attr_run)

    p_cprep = sub.add_parser("cascade-prepare", help="cache de CBIS-DDSM completo para el detector (exp009)")
    p_cprep.add_argument("config")
    p_cprep.add_argument("--workers", type=int, default=24)
    p_cprep.set_defaults(func=cmd_cascade_prepare)

    p_ceval = sub.add_parser("cascade-eval", help="Dice de la cascada detector -> segmentador (exp009)")
    p_ceval.add_argument("config")
    p_ceval.add_argument("--run", help="corrida del laboratorio que hace de segmentador")
    p_ceval.add_argument("--tta", action="store_true")
    p_ceval.add_argument("--fp", type=float, default=1.0, help="falsos positivos por imagen del punto de operacion")
    _add_gpu_options(p_ceval, smoke=False)
    p_ceval.set_defaults(func=cmd_cascade_eval)

    p_fpf = sub.add_parser("fp-filter", help="filtro de falsos positivos del detector de la cascada (exp014)")
    p_fpf.add_argument("config", help="config del detector (p. ej. exp009_cascada_cbis.yaml)")
    p_fpf.add_argument("--min-score", type=float, default=0.01)
    p_fpf.add_argument("--max-candidates", type=int, default=20)
    _add_gpu_options(p_fpf, smoke=False)
    p_fpf.set_defaults(func=cmd_fp_filter)

    p_labq = sub.add_parser("lab-queue", help="reparte las corridas pendientes entre las GPU libres")
    p_labq.add_argument("config")
    p_labq.add_argument("--gpus", default="0,1,2,3")
    p_labq.add_argument("--per-gpu", type=int, default=2)
    p_labq.add_argument("--need-mib", type=int, default=12000)
    p_labq.add_argument("--status")
    p_labq.set_defaults(func=cmd_lab_queue)

    p_labe = sub.add_parser("lab-explain", help="recalcula la explicabilidad de una corrida terminada")
    p_labe.add_argument("config")
    p_labe.add_argument("--only", required=True)
    p_labe.set_defaults(func=cmd_lab_explain)

    p_labc = sub.add_parser("lab-collect", help="tabla comparativa de las corridas terminadas")
    p_labc.add_argument("config")
    p_labc.set_defaults(func=cmd_lab_collect)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
