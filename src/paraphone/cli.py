import argparse
import logging
from pathlib import Path

from paraphone.core import CommandGroup
from paraphone.core.utils import stream_handler
from paraphone.extras.commands import ExtrasCommand
from paraphone.pipeline.filter.commands import FilterCommand
from paraphone.pipeline.imports.commands import ImportCommand
from paraphone.pipeline.phonemize.commands import PhonemizeCommand
from paraphone.pipeline.syllabify.commands import SyllabifyCommand
from paraphone.pipeline.synth.commands import SynthCommand
from paraphone.pipeline.tokenize.commands import TokenizeCommand
from paraphone.pipeline.workspace_init.commands import WorkspaceInitCommand
from paraphone.pipeline.wuggy.commands import WuggyCommand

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
