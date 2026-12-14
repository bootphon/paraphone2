"""Leaf `filter words <form> <name>` command classes (populated by the per-filter proposals)."""

from argparse import ArgumentParser, Namespace

from paraphone2.core import BaseCommand, BaseTask, Workspace

from .frequency import FrequencyOrthographicWordFilter, FrequencyPhoneticWordFilter
from .length import LengthOrthographicWordFilter, LengthPhoneticWordFilter
from .phoneme_score import PhonemeScorePhoneticWordFilter
from .pos import POSOrthographicWordFilter, POSPhoneticWordFilter


class POSPhoneticWordCommand(BaseCommand):
    COMMAND = "pos"
    DESCRIPTION = "Keep only words with an allowed part-of-speech tag"

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return POSPhoneticWordFilter()


class POSOrthographicWordCommand(BaseCommand):
    COMMAND = "pos"
    DESCRIPTION = "Keep only words with an allowed part-of-speech tag"

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return POSOrthographicWordFilter()


class LengthPhoneticWordCommand(BaseCommand):
    COMMAND = "length"
    DESCRIPTION = "Drop words with fewer than N phonemes"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("-n", "--min-length", type=int, required=True)

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return LengthPhoneticWordFilter(min_length=args.min_length)


class LengthOrthographicWordCommand(BaseCommand):
    COMMAND = "length"
    DESCRIPTION = "Drop words with fewer than N letters"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("-n", "--min-length", type=int, required=True)

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return LengthOrthographicWordFilter(min_length=args.min_length)


def _add_frequency_args(parser: ArgumentParser) -> None:
    end = parser.add_mutually_exclusive_group(required=True)
    end.add_argument("--drop-lowest", type=float, dest="drop_lowest_fraction")
    end.add_argument("--drop-highest", type=float, dest="drop_highest_fraction")


class FrequencyPhoneticWordCommand(BaseCommand):
    COMMAND = "frequency"
    DESCRIPTION = "Drop a fraction of the lowest- or highest-frequency words"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        _add_frequency_args(parser)

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        low = args.drop_lowest_fraction
        return FrequencyPhoneticWordFilter(
            fraction=low if low is not None else args.drop_highest_fraction,
            drop_lowest=low is not None,
        )


class FrequencyOrthographicWordCommand(BaseCommand):
    COMMAND = "frequency"
    DESCRIPTION = "Drop a fraction of the lowest- or highest-frequency words"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        _add_frequency_args(parser)

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        low = args.drop_lowest_fraction
        return FrequencyOrthographicWordFilter(
            fraction=low if low is not None else args.drop_highest_fraction,
            drop_lowest=low is not None,
        )


class PhonemeScorePhoneticWordCommand(BaseCommand):
    COMMAND = "phoneme-score"
    DESCRIPTION = (
        "Drop the N words with the rarest or commonest phonemes (mean frequency)"
    )

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        end = parser.add_mutually_exclusive_group(required=True)
        end.add_argument("--drop-lowest", type=int, dest="drop_lowest_n")
        end.add_argument("--drop-highest", type=int, dest="drop_highest_n")

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        low = args.drop_lowest_n
        return PhonemeScorePhoneticWordFilter(
            n=low if low is not None else args.drop_highest_n,
            drop_lowest=low is not None,
        )
