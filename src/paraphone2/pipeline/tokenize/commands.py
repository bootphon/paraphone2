from argparse import ArgumentParser, Namespace

from paraphone2.core import BaseCommand, BaseTask, Workspace

from .tasks import TokenizeTask


class TokenizeCommand(BaseCommand):
    COMMAND = "tokenize"
    DESCRIPTION = "Tokenize all registered datasets into generated/tokenized/"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "--dict",
            dest="unidic_dir",
            default=None,
            help="UniDic dir for the mecab tokenizer (Japanese); or set $UNIDIC_PATH",
        )

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        return TokenizeTask(unidic_dir=args.unidic_dir)
