import argparse
import logging
from pathlib import Path

from paraphone2.core import CommandGroup
from paraphone2.core.utils import stream_handler
from paraphone2.extras.commands import ExtrasCommand
from paraphone2.pipeline.filter.commands import FilterCommand
from paraphone2.pipeline.imports.commands import ImportCommand
from paraphone2.pipeline.phonemize.commands import PhonemizeCommand
from paraphone2.pipeline.syllabify.commands import SyllabifyCommand
from paraphone2.pipeline.synth.commands import SynthCommand
from paraphone2.pipeline.tokenize.commands import TokenizeCommand
from paraphone2.pipeline.workspace_init.commands import WorkspaceInitCommand
from paraphone2.pipeline.wuggy.commands import WuggyCommand

COMMANDS = [
    WorkspaceInitCommand,
    ImportCommand,
    TokenizeCommand,
    PhonemizeCommand,
    SyllabifyCommand,
    SynthCommand,
    WuggyCommand,
    FilterCommand,
    ExtrasCommand,
]


def main() -> None:
    """paraphone CLI entry point (console script `paraphone`)."""
    argparser = argparse.ArgumentParser("paraphone")
    argparser.add_argument("workspace_path", type=Path, help="Path to workspace")
    argparser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show debug information in the standard output",
    )
    subparsers = argparser.add_subparsers()

    for command in COMMANDS:
        subparser = subparsers.add_parser(command.COMMAND, help=command.DESCRIPTION)
        subparser.set_defaults(
            func=command.main, command_class=command, subparser=subparser
        )
        command.wire_parser(subparser)

    args = argparser.parse_args()
    stream_handler.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    if not hasattr(args, "command_class"):
        argparser.print_help()
    elif issubclass(args.command_class, CommandGroup):
        args.subparser.print_help()
    else:
        args.func(args)
