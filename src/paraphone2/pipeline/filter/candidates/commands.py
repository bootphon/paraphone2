from argparse import ArgumentParser, Namespace
from pathlib import Path

from paraphone2.core import BaseCommand, BaseTask, Workspace

from .duplicates import (
    RemoveDuplicatesOrthographicFilter,
    RemoveDuplicatesPhoneticFilter,
)
from .equals import (
    EqualsPhoneticFilter,
    HomographeOrthographicFilter,
    MostFrequentHomophonePhoneticFilter,
    WuggyHomophonesPhoneticFilter,
)
from .levenshtein import (
    LevenshteinOrthographicFilter,
    LevenshteinPhoneticFilter,
)
from .min_candidates import MinCandidatesOrthographicFilter, MinCandidatesPhoneticFilter
from .ngram import NgramOrthographicFilter, NgramPhoneticFilter
from .random import (
    RandomOrthographicFilter,
    RandomPairsOrthographicFilter,
    RandomPairsPhoneticFilter,
    RandomPhoneticFilter,
)


class RandomPhoneticCommand(BaseCommand):
    COMMAND = "random"
    DESCRIPTION = "Keep a random fraction or number of the phonetic candidates"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        size = parser.add_mutually_exclusive_group()
        size.add_argument(
            "-r",
            "--ratio",
            type=float,
            default=0.2,
            help="fraction of rows to keep (default: %(default)s)",
        )
        size.add_argument(
            "-n",
            "--num",
            type=int,
            help="number of rows to keep (all if fewer are left)",
        )
        parser.add_argument("-s", "--seed", default=4577, type=int)

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        if args.num is not None:
            return RandomPhoneticFilter(num=args.num, seed=args.seed)
        return RandomPhoneticFilter(ratio=args.ratio, seed=args.seed)


class RandomOrthographicCommand(BaseCommand):
    COMMAND = "random"
    DESCRIPTION = "Keep a random fraction or number of the orthographic candidates"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        size = parser.add_mutually_exclusive_group()
        size.add_argument(
            "-r",
            "--ratio",
            type=float,
            default=0.2,
            help="fraction of rows to keep (default: %(default)s)",
        )
        size.add_argument(
            "-n",
            "--num",
            type=int,
            help="number of rows to keep (all if fewer are left)",
        )
        parser.add_argument("-s", "--seed", default=4577, type=int)

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        if args.num is not None:
            return RandomOrthographicFilter(num=args.num, seed=args.seed)
        return RandomOrthographicFilter(ratio=args.ratio, seed=args.seed)


class RandomPairsPhoneticCommand(BaseCommand):
    COMMAND = "random-pairs"
    DESCRIPTION = "Keep, for each real word, one random word/nonword pair"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("-s", "--seed", default=4577, type=int)

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return RandomPairsPhoneticFilter(seed=args.seed)


class EqualsPhoneticCommand(BaseCommand):
    COMMAND = "equals"
    DESCRIPTION = "Drop pairs whose fake phonetic form equals the real phonetic form"

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return EqualsPhoneticFilter()


class HomophonesPhoneticCommand(BaseCommand):
    COMMAND = "homophones"
    DESCRIPTION = "Keep only the most frequent graphemic form per homophone group"

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return MostFrequentHomophonePhoneticFilter()


class WuggyHomophonesPhoneticCommand(BaseCommand):
    COMMAND = "wuggy-homophones"
    DESCRIPTION = "Drop phonetic candidates that are homophones of a real word"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "--tts",
            action="store_true",
            help="also drop those that would get the same audio as a real word, once their "
            "phones are replaced by the ones the TTS accepts",
        )
        parser.add_argument(
            "--extra-dict",
            type=Path,
            action="append",
            default=[],
            metavar="DICT_CSV",
            help="dict.csv of another pack, whose words also count as real (repeatable)",
        )

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return WuggyHomophonesPhoneticFilter(tts=args.tts, extra_dicts=args.extra_dict)


class HomographeOrthographicCommand(BaseCommand):
    COMMAND = "homographe"
    DESCRIPTION = "Drop orthographic candidates that are real words"

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return HomographeOrthographicFilter()


class RemoveDuplicatesPhoneticCommand(BaseCommand):
    COMMAND = "remove-duplicates"
    DESCRIPTION = "Drop phonetic pairs that reuse a fake phonetic form"

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return RemoveDuplicatesPhoneticFilter()


class RemoveDuplicatesOrthographicCommand(BaseCommand):
    COMMAND = "remove-duplicates"
    DESCRIPTION = "Drop orthographic pairs that reuse a fake word"

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return RemoveDuplicatesOrthographicFilter()


class LevenshteinPhoneticCommand(BaseCommand):
    COMMAND = "levenshtein"
    DESCRIPTION = "Keep pairs within a phonetic levenshtein distance"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("-th", "--threshold", default=2, type=int)
        parser.add_argument("-e", "--encode-phonemes", action="store_true")

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return LevenshteinPhoneticFilter(
            max_distance=args.threshold, encode_phonemes=args.encode_phonemes
        )


class LevenshteinOrthographicCommand(BaseCommand):
    COMMAND = "levenshtein"
    DESCRIPTION = "Keep pairs within an orthographic levenshtein distance"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("-th", "--threshold", default=2, type=int)

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return LevenshteinOrthographicFilter(max_distance=args.threshold)


class MinCandidatesPhoneticCommand(BaseCommand):
    COMMAND = "min-candidates"
    DESCRIPTION = "Drop words with fewer than N surviving fake candidates"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("--threshold", type=int, required=True)

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return MinCandidatesPhoneticFilter(min_candidates=args.threshold)


class MinCandidatesOrthographicCommand(BaseCommand):
    COMMAND = "min-candidates"
    DESCRIPTION = "Drop words with fewer than N surviving fake candidates"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("--threshold", type=int, required=True)

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return MinCandidatesOrthographicFilter(min_candidates=args.threshold)


class RandomPairsOrthographicCommand(BaseCommand):
    COMMAND = "random-pairs"
    DESCRIPTION = "Keep, for each real word, one random word/nonword pair"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("-s", "--seed", default=4577, type=int)

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return RandomPairsOrthographicFilter(seed=args.seed)


class NgramPhoneticCommand(BaseCommand):
    COMMAND = "ngram"
    DESCRIPTION = (
        "Keep the N fakes whose phonotactic ngram profile best matches each word"
    )

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("-n", "--num", type=int, required=True)
        parser.add_argument(
            "--metric",
            default="euclidean",
            choices=["euclidean", "cosine", "absolute"],
        )
        parser.add_argument("--normalize", action="store_true")

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return NgramPhoneticFilter(
            num=args.num, metric=args.metric, normalize=args.normalize
        )


class NgramOrthographicCommand(BaseCommand):
    COMMAND = "ngram"
    DESCRIPTION = (
        "Keep the N fakes whose graphotactic ngram profile best matches each word"
    )

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("-n", "--num", type=int, required=True)
        parser.add_argument(
            "--metric",
            default="euclidean",
            choices=["euclidean", "cosine", "absolute"],
        )
        parser.add_argument("--normalize", action="store_true")

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return NgramOrthographicFilter(
            num=args.num, metric=args.metric, normalize=args.normalize
        )
