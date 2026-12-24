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
from .ngram import (
    SCORES,
    BalancePhoneticFilter,
    NgramOrthographicFilter,
    NgramPhoneticFilter,
    ScorePhoneticFilter,
)
from .random import (
    RandomOrthographicFilter,
    RandomPairsOrthographicFilter,
    RandomPairsPhoneticFilter,
    RandomPhoneticFilter,
)
from .split import SplitOrthographicFilter, SplitPhoneticFilter, SplitSize
from .subsample import (
    GroupBy,
    SubsampleOrthographicFilter,
    SubsamplePhoneticFilter,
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
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "--tts",
            action="store_true",
            help="words that would get the same audio from the TTS are homophones too",
        )

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return MostFrequentHomophonePhoneticFilter(tts=args.tts)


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


class ScorePhoneticCommand(BaseCommand):
    COMMAND = "score"
    DESCRIPTION = (
        "Add length, frequency and ngram score columns, for balance and subsample"
    )

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return ScorePhoneticFilter()


class BalancePhoneticCommand(BaseCommand):
    COMMAND = "balance"
    DESCRIPTION = (
        "Keep N fakes per word, each used once, so that the word is the more probable one in half "
        "of the pairs (after score; instead of remove-duplicates and ngram)"
    )

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "-n",
            "--num",
            type=int,
            default=1,
            help="fakes per word (default: %(default)s)",
        )
        parser.add_argument(
            "--scores",
            nargs="+",
            default=SCORES,
            metavar="SCORE",
            help="scores to balance (default: %(default)s)",
        )
        parser.add_argument("-s", "--seed", default=4577, type=int)
        parser.add_argument(
            "--tts",
            action="store_true",
            help="use only one of the fakes that would get the same audio from the TTS",
        )

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return BalancePhoneticFilter(
            num=args.num, scores=args.scores, seed=args.seed, tts=args.tts
        )


class _SubsampleCommand(BaseCommand):
    COMMAND = "subsample"
    DESCRIPTION = (
        "Keep N words with all their fakes: at random, by the value of a column, or so that "
        "scores are balanced between words and fakes"
    )

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "-n", "--num", type=int, required=True, help="number of words to keep"
        )
        parser.add_argument(
            "--group-by",
            nargs="+",
            type=GroupBy.parse,
            default=[],
            metavar="COLUMN[:BOUNDS]",
            help="keep the share of each group: a column, or bands of a numeric one "
            "(frequency:1,5,20 -> below 1, 1 to 5, 5 to 20, 20 and more)",
        )
        choice = parser.add_mutually_exclusive_group()
        choice.add_argument(
            "--balance",
            nargs="+",
            default=[],
            metavar="SCORE",
            help="drop first the words that keep these scores away from 50%% (the word scores "
            "higher than the fake, columns SCORE and fake_SCORE)",
        )
        choice.add_argument("--lowest", metavar="COLUMN", help="keep the lowest values")
        choice.add_argument(
            "--highest", metavar="COLUMN", help="keep the highest values"
        )
        parser.add_argument("-s", "--seed", default=4577, type=int)

    @staticmethod
    def options(args: Namespace) -> dict:
        names = ("num", "group_by", "balance", "lowest", "highest", "seed")
        return {name: getattr(args, name) for name in names}


class SubsamplePhoneticCommand(_SubsampleCommand):
    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return SubsamplePhoneticFilter(**cls.options(args))


class SubsampleOrthographicCommand(_SubsampleCommand):
    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return SubsampleOrthographicFilter(**cls.options(args))


class _SplitCommand(BaseCommand):
    COMMAND = "split"
    DESCRIPTION = "Add a `split` column (dev, test...): each word is in one split, with all its fakes"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "sizes",
            nargs="+",
            type=SplitSize.parse,
            metavar="NAME=SIZE",
            help="number of words of each split, e.g. dev=5000 test=20000",
        )
        parser.add_argument(
            "--group-by",
            nargs="+",
            type=GroupBy.parse,
            default=[],
            metavar="COLUMN[:BOUNDS]",
            help="same share of each group in every split (as in subsample)",
        )
        parser.add_argument(
            "--balance",
            nargs="+",
            default=[],
            metavar="SCORE",
            help="same balance of these scores in every split, the most important first",
        )
        parser.add_argument("-s", "--seed", default=4577, type=int)

    @staticmethod
    def options(args: Namespace) -> dict:
        return {k: getattr(args, k) for k in ("sizes", "group_by", "balance", "seed")}


class SplitPhoneticCommand(_SplitCommand):
    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return SplitPhoneticFilter(**cls.options(args))


class SplitOrthographicCommand(_SplitCommand):
    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return SplitOrthographicFilter(**cls.options(args))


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
