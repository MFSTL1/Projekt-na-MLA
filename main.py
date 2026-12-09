"""CLI and GUI entry point for Projekt-na-MLA hand tracking, dataset extraction, and training."""

from __future__ import annotations

import sys

import handler as hd


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    # No arguments or --path: launch PyQt6 GUI (imported lazily so CLI works headless)
    if not argv:
        import GUI

        return GUI.run_gui()

    if argv[0] == "--path":
        import GUI

        gui_parser = hd.argparse.ArgumentParser(
            description="Launch sign language classification GUI"
        )
        gui_parser.add_argument(
            "--path",
            type=str,
            default=None,
            help="Path to the trained .joblib classifier",
        )
        args = gui_parser.parse_args(argv)
        return GUI.run_gui(classifier_path=args.path)

    # Arguments supplied: retain existing CLI functionality
    parser = hd.build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
