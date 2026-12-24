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
        parser.add_argument(
            "--split", default=None, help="only the words of a split, e.g. dev"
        )
        parser.add_argument(
            "--voices",
            nargs="+",
            default=[],
            metavar="VOICE",
            help="voices of the model, e.g. Kore Puck (default: those of the language pack)",
        )
        parser.add_argument("-y", "--yes", action="store_true", dest="no_confirmation")

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> list[BaseTask]:
        return [
            GatherSynthWordsTask(step=args.step, split=args.split),
            SynthWordsTask(
                no_confirmation=args.no_confirmation,
                model=args.model,
                audio_format=args.audio_format,
                split=args.split,
                voices=args.voices,
            ),
        ]


class SynthTestCommand(BaseCommand):
    COMMAND = "test"
    DESCRIPTION = "Synthesise a sample of words + their non-words, across all voices, to validate TTS"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "-n",
            "--number-of-words",
            type=int,
            default=5,
            dest="number_of_words",
            help="number of words to sample; each is synthesised with a non-word (default: 5)",
        )
        parser.add_argument(
            "-m",
            "--model",
            choices=["wavenet", "neural2", "chirp3"],
            default=None,
            help="restrict the test to one TTS model (default: all models in the pack)",
        )
        parser.add_argument(
            "--voices",
            nargs="+",
            default=[],
            metavar="VOICE",
            help="voices of the model, e.g. Kore Puck (default: those of the language pack)",
        )
        parser.add_argument(
            "--step", type=int, default=None, help="filter step to read (default: last)"
        )
        parser.add_argument(
            "--format",
            choices=["ogg", "wav", "flac"],
            default="flac",
            dest="audio_format",
        )

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> list[BaseTask]:
        return [
            TestSynthWordsTask(
                number_of_words=args.number_of_words,
                step=args.step,
                model=args.model,
                audio_format=args.audio_format,
                voices=args.voices,
            )
        ]


class SynthCommand(CommandGroup):
    COMMAND = "synth"
    DESCRIPTION = "Synthesise the benchmark to audio (Google TTS)"
    SUBCOMMANDS = [SynthWordsCommand, SynthTestCommand]
