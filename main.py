"""CLI entry point for Projekt-na-MLA hand tracking, dataset extraction, and training."""


import sys
import GUI
import handler as hd


def main(argv: list[str] | None = None) -> int:

    if argv is None:
        argv = sys.argv[1:]

    # No arguments: launch GUI
    if not argv:
        return GUI.run_gui()

    if argv[0] == "--path":
        gui_parser = hd.argparse.ArgumentParser(
            description="Launch sign language classification GUI"
        )
        gui_parser.add_argument(
            "--path",
            type=str,
            default=None,
            help="Path to the trained .joblib classifier"
        )

        args = gui_parser.parse_args(argv)
        return GUI.run_gui(classifier_path=args.path)

    # Arguments supplied: retain existing CLI functionality
    parser = hd.build_parser()
    args = parser.parse_args(argv)

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
