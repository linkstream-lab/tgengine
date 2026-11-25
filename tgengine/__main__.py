"""TGEngine command-line interface."""

from __future__ import annotations

import argparse
import sys


def cmd_train(args):
    """Run training from a YAML config."""
    from tgengine.run import _run_config_cli

    _run_config_cli(args.config, args.overrides)


def cmd_build_index(args):
    from tgengine.run import build_index_from_config

    try:
        build_index_from_config(args.config, args.output, args.overrides)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Error: {exc}") from None


def cmd_show_config(args):
    from tgengine.run import _run_config_cli

    _run_config_cli(args.config, args.overrides, show_config=True)


def cmd_download(args):
    from tgengine.utils.download import download_dataset, list_available_datasets

    if not args.datasets:
        print("Available datasets:", ", ".join(list_available_datasets()))
        return

    failed = False
    for name in args.datasets:
        try:
            download_dataset(name, dest_dir=args.dest)
        except (ValueError, RuntimeError) as e:
            failed = True
            print(f"Error: {e}", file=sys.stderr)
    if failed:
        raise SystemExit(1)


def cmd_list_models(args):
    from tgengine.run import trainable_models

    print("\n".join(sorted(trainable_models())))


def cmd_list_configs(args):
    from tgengine.utils import bundled_configs

    print("\n".join(bundled_configs()))


def cmd_list_datasets(args):
    from tgengine.utils.download import list_datasets_by_family
    families = list_datasets_by_family()

    print("\nDatasets available for auto-download:\n")
    for family, datasets in families.items():
        label = {
            "dyglib": "DyGLib/DGB (link prediction, AP eval)",
            "tgb": "TGB (link prediction, MRR eval)",
            "tgbseq": "TGB-Seq (sequential dynamics, MRR eval)",
        }.get(family, family)
        print(f"  {label}:")
        for d in datasets:
            print(f"    - {d}")
        print()

    total = sum(len(v) for v in families.values())
    print(f"Total: {total} datasets")
    print(f"\nUsage: python -m tgengine download wikipedia")
    print(f"Or: load_dataset(\"wikipedia\") — downloads automatically.\n")


def _add_config_arguments(parser):
    parser.add_argument("config", help="YAML file path or preset ID from 'tgengine list-configs'")
    parser.add_argument(
        "overrides", metavar="KEY=VALUE", nargs="*", help="Override a YAML setting by its dotted key",
    )


def main():
    parser = argparse.ArgumentParser(
        prog="tgengine",
        description="TGEngine: High-Performance Temporal Graph Learning",
    )
    from tgengine import __version__
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    p_train = subparsers.add_parser(
        "train",
        help="Train a model from a YAML file or bundled preset",
        epilog="Example: tgengine train dygformer/uci training.epochs=1",
    )
    _add_config_arguments(p_train)
    p_train.set_defaults(func=cmd_train)

    p_index = subparsers.add_parser("build-index", help="Build a reusable temporal index snapshot")
    p_index.add_argument("config", help="YAML file path or bundled training preset")
    p_index.add_argument("output", help="New directory for the index")
    p_index.add_argument("overrides", metavar="KEY=VALUE", nargs="*", help="Override a YAML setting")
    p_index.set_defaults(func=cmd_build_index)

    p_show = subparsers.add_parser(
        "show-config",
        help="Print training YAML with overrides applied",
        description="Print the merged training YAML without starting a run.",
        epilog="Example: tgengine show-config dygformer/uci training.epochs=1 > my-run.yaml",
    )
    _add_config_arguments(p_show)
    p_show.set_defaults(func=cmd_show_config)

    p_dl = subparsers.add_parser("download", help="Download datasets")
    p_dl.add_argument("datasets", nargs="*", help="Dataset names (e.g., wikipedia reddit)")
    p_dl.add_argument("--dest", default="datasets", help="Destination directory")
    p_dl.set_defaults(func=cmd_download)

    p_lm = subparsers.add_parser("list-models", help="List available models")
    p_lm.set_defaults(func=cmd_list_models)

    subparsers.add_parser("list-configs", help="List bundled training presets").set_defaults(func=cmd_list_configs)

    p_ld = subparsers.add_parser("list-datasets", help="List downloadable datasets")
    p_ld.set_defaults(func=cmd_list_datasets)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
    else:
        args.func(args)


if __name__ == "__main__":
    main()
