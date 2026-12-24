from argparse import ArgumentParser, Namespace

from paraphone2.core import BaseCommand, BaseTask, Workspace
from paraphone2.pipeline.imports.language import require_orthographic

from .tasks import WuggyGenerationTask, WuggyPrepareTask


class WuggyCommand(BaseCommand):
    COMMAND = "wuggy"
    DESCRIPTION = "Generate fake words (phonetic or orthographic) for the corpus"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument(
            "--phonetic", action="store_const", const="phonetic", dest="mode"
        )
        mode.add_argument(
            "--orthographic", action="store_const", const="orthographic", dest="mode"
        )
        parser.set_defaults(mode="phonetic")
        parser.add_argument(
            "--rebuild-inputs",
            action="store_true",
            help="delete and regenerate the wuggy working files before generating",
        )
        parser.add_argument(
            "--step",
            type=int,
            default=None,
            help="generate from a specific `filter words` step number "
            "(default: the last step, else the raw syllabification)",
        )
        parser.add_argument(
            "-n",
            "--num-candidates",
            type=int,
            default=10,
            help="non-words to look for per word; a wider search then adds about half as many",
        )
        parser.add_argument(
            "-w",
            "--num-workers",
            type=int,
            default=1,
            help="parallel generation workers (joblib); 1 = serial",
        )
        parser.add_argument("-s", "--seed", default=4577, type=int)

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        if args.mode == "orthographic":
            # Fails cleanly if the pack has no orthographic form; otherwise not built yet.
            require_orthographic(workspace)

        return [
            WuggyPrepareTask(args.mode, rebuild=args.rebuild_inputs, step=args.step),
            WuggyGenerationTask(
                args.mode,
                num_candidates=args.num_candidates,
                num_workers=args.num_workers,
                seed=args.seed,
            ),
        ]
