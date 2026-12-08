"""Command line: `local-speak <command>`. Run `local-speak -h` for help."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .engines import PRESETS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="local-speak", description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=None,
        help="where clips are saved (default: ~/local-speak-data)",
    )
    sub = parser.add_subparsers(dest="command")

    def model_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--language", default=None,
            help="Whisper only: force a language (en, es). Default: detect automatically.",
        )
        p.add_argument(
            "--prompt", default=None,
            help="Whisper only: names and jargon you use, e.g. 'Zenyi, FastAPI, Kubernetes'.",
        )

    d = sub.add_parser("dictate", help="run push-to-talk dictation (the default)")
    d.add_argument("--engine", default="parakeet", help=f"model: {', '.join(PRESETS)} or kind:repo")
    d.add_argument(
        "--idle-unload", type=float, default=300,
        help="free the model's memory after this many idle seconds (0 = keep loaded)",
    )
    d.add_argument("--no-save", action="store_true", help="don't save clips for review/training")
    d.add_argument("--no-sounds", action="store_true", help="no start/stop sounds")
    d.add_argument(
        "--keep-clipboard", action="store_true",
        help="leave the transcript on the clipboard instead of restoring what was there",
    )
    model_args(d)

    sub.add_parser("check", help="test the microphone and macOS permissions")
    sub.add_parser("review", help="listen to saved clips and correct their transcripts")
    sub.add_parser("stats", help="how much reviewed data you have")

    e = sub.add_parser("eval", help="compare models on your reviewed test clips")
    e.add_argument(
        "engines", nargs="*", default=["parakeet"],
        help=f"models to compare: {', '.join(PRESETS)} or kind:repo (default: parakeet)",
    )
    e.add_argument("--split", default="test", choices=["test", "train"])
    model_args(e)

    args = parser.parse_args(argv)
    command = args.command or "dictate"

    if command == "dictate":
        from .dictate import run

        if args.command is None:  # plain `local-speak`: dictate with the defaults
            given = sys.argv[1:] if argv is None else argv
            args = parser.parse_args([*given, "dictate"])
        run(
            engine_spec=args.engine,
            idle_unload_seconds=args.idle_unload,
            save_clips=not args.no_save,
            data_dir=args.data_dir,
            language=args.language,
            prompt=args.prompt,
            restore_clipboard=not args.keep_clipboard,
            sounds=not args.no_sounds,
        )
    elif command == "check":
        from .dictate import check

        check()
    elif command == "review":
        from .review import run

        run(args.data_dir)
    elif command == "stats":
        from .dataset import Dataset, summary

        ds = Dataset(args.data_dir) if args.data_dir else Dataset()
        print(f"data folder: {ds.root}")
        print(summary(ds.load()))
    elif command == "eval":
        from .evaluate import run

        run(args.engines, args.data_dir, args.split, args.language, args.prompt)


if __name__ == "__main__":
    main()
