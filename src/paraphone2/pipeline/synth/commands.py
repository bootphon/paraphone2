from argparse import ArgumentParser, Namespace

from paraphone2.core import BaseCommand, BaseTask, CommandGroup, Workspace

from .tasks import GatherSynthWordsTask, SynthWordsTask, TestSynthWordsTask


class SynthWordsCommand(BaseCommand):
    COMMAND = "words"
    DESCRIPTION = "Synthesise every form in synth/words.csv with each configured voice"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "--step", type=int, default=None, help="filter step to read (default: last)"
        )
        parser.add_argument(
            "-m", "--model", choices=["wavenet", "neural2", "chirp3"], default="neural2"
        )
        parser.add_argument(
            "--format",
            choices=["ogg", "wav", "flac"],
            default="flac",
            dest="audio_format",
        )
        parser.add_argument("-y", "--yes", action="store_true", dest="no_confirmation")

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> list[BaseTask]:
        return [
            GatherSynthWordsTask(step=args.step),
            SynthWordsTask(
                no_confirmation=args.no_confirmation,
                model=args.model,
                audio_format=args.audio_format,
            ),
        ]


class SynthTestCommand(BaseCommand):
    COMMAND = "test"
    DESCRIPTION = "Synthesise a random subsample to validate the TTS API"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "--step", type=int, default=None, help="filter step to read (default: last)"
        )

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> list[BaseTask]:
        return [GatherSynthWordsTask(step=args.step), TestSynthWordsTask()]


class SynthCommand(CommandGroup):
    COMMAND = "synth"
    DESCRIPTION = "Synthesise the benchmark to audio (Google TTS)"
    SUBCOMMANDS = [SynthWordsCommand, SynthTestCommand]
