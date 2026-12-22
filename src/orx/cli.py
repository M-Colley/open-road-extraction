"""Command line interface: `orx <command>`. Commands import their dependencies lazily."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import warnings


def _exp_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--exp", required=True, help="name in configs/exp or a YAML path")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="recompute existing outputs")
    p.add_argument("overrides", nargs="*", help="config overrides such as train.max_steps=100")


def cmd_env(args: argparse.Namespace) -> int:
    from orx.envinfo import benchmark, collect_env
    from orx.paths import results_dir

    info = collect_env()
    print(json.dumps(info, indent=2))
    if not args.benchmark:
        return 0
    import pandas as pd

    rows = benchmark(
        args.models,
        crop=args.crop,
        batch_size=args.batch_size,
        steps=args.steps,
        device=args.device,
    )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    out = results_dir() / "env"
    out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", str(rows[0]["device"]).lower()).strip("-")
    table.to_csv(out / f"benchmark_{slug}.csv", index=False)
    (out / f"env_{slug}.json").write_text(json.dumps(info, indent=2))
    print(f"wrote {out / f'benchmark_{slug}.csv'}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from orx.config import load_config
    from orx.train import fit

    run = fit(load_config(args.exp, args.overrides), args.seed, force=args.force)
    print(f"run: {run}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from orx.config import load_config
    from orx.envinfo import free_cuda_memory
    from orx.evaluate import evaluate

    cfg = load_config(args.exp, args.overrides)
    targets = list(cfg.eval.targets) if args.target == ["all"] else args.target or [None]
    for target in targets:
        summary = evaluate(cfg, args.seed, args.split, args.ckpt, args.force, args.device, target)
        free_cuda_memory()
        print(json.dumps(summary, indent=2))
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    from orx.ablate import STAGES, run, stuck

    stages = STAGES if args.stage == "all" else (args.stage,)
    failed = run(args.matrix, stages=stages, device=args.device)
    for f in failed:
        print(f"failed: {f}")
    code = 1 if failed else 0
    if any(p.is_alive() for p in stuck):  # a normal exit would wait for these processes
        sys.stdout.flush()
        os._exit(code)
    return code


def cmd_vectorize(args: argparse.Namespace) -> int:
    from orx.config import load_config
    from orx.vectorize import vectorize

    cfg = load_config(args.exp, args.overrides)
    path = vectorize(
        cfg, args.seed, args.target, args.ckpt, args.m7, args.force, args.device, args.workers
    )
    print(path)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from orx.report import run

    summary, tests = run(args.matrix, copy=not args.no_collect)
    with pd_options():
        print(summary.to_string(index=False))
        print(tests.to_string(index=False))
    return 0


def pd_options():
    import pandas as pd

    return pd.option_context("display.width", 250, "display.max_columns", 50)


DATA_SOURCES = ("spacenet", "osm", "massachusetts", "deepglobe", "nl")


def cmd_data(args: argparse.Namespace) -> int:
    import importlib

    module = importlib.import_module(f"orx.data.{args.source}")
    kwargs = {"workers": args.workers, "verify": args.verify, "force": args.force}
    if args.aoi:
        kwargs["aois"] = args.aoi
    table = module.download(**kwargs)
    print(f"{len(table)} files, {table['size'].sum() / 1e9:.2f} GB")
    return 0


def cmd_labels(args: argparse.Namespace) -> int:
    if args.dataset == "nl":
        from orx.data.nl_labels import run as run_nl

        table = run_nl(args.aoi, workers=args.workers, force=args.force)
        if "split" in table:
            print(table.groupby(["region", "split"]).size().unstack(fill_value=0).to_string())
        else:
            print(table.groupby("region").size().to_string())
        return 0
    from orx.data.labels import run

    table = run(args.aoi, workers=args.workers, force=args.force)
    print(table.groupby("aoi").size().to_string())
    return 0


def cmd_synth(args: argparse.Namespace) -> int:
    from pathlib import Path

    from orx.data import synth_layers
    from orx.data.nl_labels import background_csv
    from orx.paths import data_dir

    cfg = synth_layers.load_synth_cfg(args.config, args.overrides)
    backgrounds = background_csv(px=int(cfg.px), workers=args.workers)
    if args.gallery:
        synth_layers.gallery(Path(args.gallery), cfg, n=16, backgrounds=backgrounds)
        print(f"gallery: {args.gallery}")
    if args.n:
        out = data_dir() / "synth" / args.name
        table = synth_layers.generate(
            out, args.n, cfg, workers=args.workers, force=args.force, backgrounds=backgrounds
        )
        print(f"{len(table)} scenes in {out}")
    return 0


def cmd_gold(args: argparse.Namespace) -> int:
    from pathlib import Path

    from orx.data import gold

    cfg = gold.load_cfg()
    if args.stage == "select":
        tiles = gold.select(cfg, force=args.force)
        by = tiles.groupby(["country", "rule"])
        counts = by.agg(n=("tile", "size"), second=("second", "sum"))
        print(counts)
    elif args.stage == "tasks":
        for path in gold.tasks(cfg, force=args.force):
            print(path)
    elif args.stage == "serve":
        return gold.serve(cfg, args.annotator)
    elif args.stage == "labels":
        if not args.export:
            raise SystemExit("orx gold --stage labels needs --export <Label Studio JSON file>")
        table = gold.labels(cfg, Path(args.export), args.annotator)
        print(table.drop(columns="note").to_string(index=False))
    else:
        print(gold.agreement(cfg).to_string(index=False))
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    from orx.data.splits import run

    chips = run(aois=args.aoi, force=args.force)
    print(chips.groupby(["aoi", "split"]).size().unstack(fill_value=0).to_string())
    return 0


def cmd_card(args: argparse.Namespace) -> int:
    from orx.data.card import run

    unchanged = run()
    if unchanged:
        print("tables without data:", ", ".join(unchanged))
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    from orx.smoke import run_smoke

    report = run_smoke(steps=args.steps, device=args.device)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="orx", description="Open road extraction pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("env", help="report devices, memory, and package versions")
    p.add_argument("--benchmark", action="store_true", help="measure train and inference speed")
    p.add_argument("--models", nargs="+", default=["dlinknet34", "dinov3_vitl16_dpt"])
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--device", default=None, help="cuda, mps, or cpu (default: best available)")
    p.set_defaults(func=cmd_env)

    p = sub.add_parser("data", help="download a dataset and record SHA-256 hashes")
    p.add_argument("source", choices=DATA_SOURCES)
    p.add_argument("--aoi", nargs="+", help="subset of areas, e.g. vegas paris (default: all)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--verify", action="store_true", help="rehash files that look present")
    p.add_argument("--force", action="store_true", help="download every file again")
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("labels", help="label rasters: Track A roads or Track B layer stacks")
    p.add_argument(
        "--dataset", default="track_a", choices=["track_a", "nl"], help="nl: Track B (default: A)"
    )
    p.add_argument("--aoi", nargs="+", help="subset of areas or regions (default: all)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force", action="store_true", help="recompute existing outputs")
    p.set_defaults(func=cmd_labels)

    p = sub.add_parser("synth", help="synthetic layered scenes on real backgrounds (Track B)")
    p.add_argument("--name", default="full", help="output folder under ORX_DATA_DIR/synth")
    p.add_argument("--config", default="default", help="name in configs/synth")
    p.add_argument("--n", type=int, default=10000, help="number of scenes (0: gallery only)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gallery", help="also write a gallery of 16 scenes to this PNG or JPEG file")
    p.add_argument("--force", action="store_true", help="render every scene again")
    p.add_argument("overrides", nargs="*", help="config overrides such as textures=false")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("gold", help="gold test set T1: tiles, tasks, labels, agreement")
    stages = ["select", "tasks", "serve", "labels", "agree"]
    p.add_argument("--stage", required=True, choices=stages)
    p.add_argument("--export", help="Label Studio JSON export (stage labels)")
    p.add_argument(
        "--annotator",
        default="annotator1",
        choices=["annotator1", "annotator2"],
        help="Label Studio instance (stage serve) or label set (stage labels)",
    )
    p.add_argument("--force", action="store_true", help="recompute existing outputs")
    p.set_defaults(func=cmd_gold)

    p = sub.add_parser("split", help="tile filter counts, block and LOCO splits, noise table")
    p.add_argument("--aoi", nargs="+", help="subset of areas; outputs then hold only these")
    p.add_argument("--force", action="store_true", help="recompute existing outputs")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("card", help="fill the data card tables from results/data")
    p.set_defaults(func=cmd_card)

    p = sub.add_parser("train", help="train one experiment and seed")
    _exp_args(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="evaluate a trained run on a split or eval targets")
    _exp_args(p)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--ckpt", default="best", choices=["best", "last"])
    p.add_argument("--device", default=None)
    p.add_argument(
        "--target", nargs="+", help="names in eval.targets, or all; each sets its own split"
    )
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("vectorize", help="road graphs of a run's predictions as a GeoPackage")
    _exp_args(p)
    p.add_argument("--target", default="test", help="name in eval.targets (default: test)")
    p.add_argument("--ckpt", default="best", choices=["best", "last"])
    p.add_argument("--m7", action="store_true", help="M7 post-processing tuned on validation")
    p.add_argument("--device", default=None, help="device for a missing prediction cache")
    p.add_argument("--workers", type=int, default=None, help="worker processes (default: 8)")
    p.set_defaults(func=cmd_vectorize)

    p = sub.add_parser("ablate", help="train and evaluate every run of a matrix file")
    p.add_argument("--matrix", required=True, help="name in configs/matrix or a YAML path")
    stages = [
        *("labels", "train", "eval", "zeroshot", "threshold", "m7", "missing", "width"),
        *("offsets", "lanes", "export", "carla", "all"),  # orx.ablate.STAGES, which imports torch
    ]
    p.add_argument("--stage", default="all", choices=stages)
    p.add_argument("--device", default=None, help="evaluation device")
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser("report", help="collect run outputs into results/ and test a matrix")
    p.add_argument("--matrix", required=True, help="name in configs/matrix or a YAML path")
    p.add_argument("--no-collect", action="store_true", help="analyze results/ without copying")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("smoke", help="train and evaluate on synthetic tiles")
    p.add_argument("--steps", type=int, default=60, help="a multiple of 20")
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=cmd_smoke)
    return parser


def use_expandable_segments() -> None:
    """Let the CUDA caching allocator grow segments instead of splitting fixed ones.

    Split segments fragment. One DINOv3 run held 2.4 GiB of reserved but unused memory and failed
    under the cap of `orx.envinfo.limit_cuda_memory`. torch reads the setting at CUDA
    initialization, so it is set before any command runs. A setting from the user stays.
    """
    if not any(k in os.environ for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")):
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"


def setup() -> None:
    """Process settings of every command: the CUDA allocator, logging, and warning filters."""
    use_expandable_segments()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("rasterio").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", message=".*does not have many workers.*")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
