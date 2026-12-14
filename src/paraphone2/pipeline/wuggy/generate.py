import codecs
import importlib
import inspect
import os.path
import typing as t
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from wuggy.generators.wuggygenerator import BigramChain
from wuggy.generators.wuggygenerator import WuggyGenerator as _WuggyGenerator
from wuggy.plugins.baselanguageplugin import BaseLanguagePlugin

from paraphone2.core.utils import logger


@dataclass
class WuggyKwargs:
    """Generation parameters passed to `generate_classic` (one tier of the fallback chain)."""

    base_ncandidates_per_sequence: int = 10
    max_search_time_per_sequence: int = 10
    subsyllabic_segment_overlap_ratio: Fraction | None = Fraction(2, 3)
    match_subsyllabic_segment_length: bool = True
    match_letter_length: bool = True
    output_mode: str = "plain"
    concentric_search: bool = True
    # Over-request candidates when we intend to filter them down by diversity later.
    diversity_overrequest_factor: int = 0

    @property
    def ncandidates_per_sequence(self) -> int:
        return self.base_ncandidates_per_sequence + self.diversity_overrequest_factor

    def to_dict(self) -> dict[str, t.Any]:
        return {
            "ncandidates_per_sequence": self.ncandidates_per_sequence,
            "max_search_time_per_sequence": self.max_search_time_per_sequence,
            "subsyllabic_segment_overlap_ratio": self.subsyllabic_segment_overlap_ratio,
            "match_subsyllabic_segment_length": self.match_subsyllabic_segment_length,
            "match_letter_length": self.match_letter_length,
            "output_mode": self.output_mode,
            "concentric_search": self.concentric_search,
        }


FALLBACK_KWARGS_CHAIN: list[WuggyKwargs] = [
    # Tier 1 — Strict. All structural constraints active: same length, same syllable
    # structure, 2/3 bigram overlap. Best candidates, fewest results.
    WuggyKwargs(
        base_ncandidates_per_sequence=10,
        max_search_time_per_sequence=10,
        subsyllabic_segment_overlap_ratio=Fraction(2, 3),
        match_subsyllabic_segment_length=True,
        match_letter_length=True,
        output_mode="plain",
        concentric_search=True,
    ),
    # Tier 2 — Relaxed syllable structure, strong overlap. Drops the syllable-segment-count
    # match but keeps letter length and a strong 3/5 overlap.
    WuggyKwargs(
        match_letter_length=True,
        match_subsyllabic_segment_length=False,
        subsyllabic_segment_overlap_ratio=Fraction(3, 5),
        max_search_time_per_sequence=30,
    ),
    # Tier 3 — Relaxed syllable structure, weaker overlap (1/2). More candidates, lower
    # similarity to the source word.
    WuggyKwargs(
        match_letter_length=True,
        match_subsyllabic_segment_length=False,
        subsyllabic_segment_overlap_ratio=Fraction(1, 2),
        max_search_time_per_sequence=30,
    ),
    # Tier 4 — Fully relaxed. Letter length free, syllable structure ignored, only 1/2
    # overlap required. Last resort.
    WuggyKwargs(
        match_letter_length=False,
        match_subsyllabic_segment_length=False,
        subsyllabic_segment_overlap_ratio=Fraction(1, 2),
        max_search_time_per_sequence=30,
    ),
]


class CustomLoadingWuggyGenerator(_WuggyGenerator):
    """`WuggyGenerator.load` that accepts a local plugin + lexicon with no network access.

    When `local_language_plugin` is given, the data dir is taken from the plugin's
    `root_data_dir` (set by `WuggyGenerator` below to our lexicon's folder) instead of
    wuggy's download cache.
    """

    def load(
        self,
        language_plugin_name: str,
        local_language_plugin: BaseLanguagePlugin | None = None,
    ) -> None:
        if local_language_plugin is not None:
            if hasattr(local_language_plugin, "root_data_dir"):
                self.language_plugin_data_path = local_language_plugin.root_data_dir  # pyright: ignore[reportAttributeAccessIssue]
            else:
                self.language_plugin_data_path = os.path.dirname(
                    inspect.getfile(local_language_plugin.__class__)
                )
            self.language_plugin_name = language_plugin_name
            language_plugin = local_language_plugin
        else:
            if (
                language_plugin_name
                not in self.supported_official_language_plugin_names
            ):
                raise ValueError(
                    f"{language_plugin_name!r} is not an official wuggy plugin; "
                    f"pass local_language_plugin for a local one"
                )
            self.language_plugin_name = language_plugin_name
            language_plugins_folder_dirname = os.path.join(
                Path(__file__).parents[1], "plugins", "language_data"
            )
            self.language_plugin_data_path = os.path.join(
                language_plugins_folder_dirname, language_plugin_name
            )
            if not os.path.exists(self.language_plugin_data_path):
                self.download_language_plugin(language_plugin_name)
            language_plugin = importlib.import_module(
                f".plugins.language_data.{language_plugin_name}.{language_plugin_name}",
                "wuggy",
            ).OfficialLanguagePlugin()

        if language_plugin_name not in self.bigramchains:
            default_data_path = os.path.join(
                self.language_plugin_data_path,
                language_plugin.default_data,  # pyright: ignore[reportAttributeAccessIssue]
            )
            data_file = codecs.open(default_data_path, "r", encoding="utf-8")
            self.bigramchains[self.language_plugin_name] = BigramChain(language_plugin)
            self.bigramchains[self.language_plugin_name].load(data_file)

        # The library calls its own name-mangled private method; reach it by mangled name.
        self._WuggyGenerator__activate(self.language_plugin_name)  # pyright: ignore[reportAttributeAccessIssue]


class WuggyGenerator:
    """Facade over official wuggy, bound to one local plugin + lexicon file.

    Offers strict generation, a laxer fallback chain, a timeout-safe single call, and a
    joblib batch. The plugin's `default_*` lexicon fields are repointed at `lexicon_path`
    so wuggy reads *our* words, not its shipped lexicon.
    """

    def __init__(
        self,
        lexicon_path: Path,
        wuggy_plugin: BaseLanguagePlugin,
        wuggy_kwargs: WuggyKwargs = WuggyKwargs(),
    ) -> None:
        self.wuggy_kwargs = wuggy_kwargs
        self.gen = CustomLoadingWuggyGenerator()

        lex_path = lexicon_path.resolve()
        wuggy_plugin.root_data_dir = str(lex_path.parent)  # type: ignore[attr-defined]

        lexicon_file_name = lex_path.name
        logger.debug(f"wuggy lexicon: {lex_path}")
        wuggy_plugin.default_data = lexicon_file_name  # type: ignore[attr-defined]
        wuggy_plugin.default_neighbor_lexicon = lexicon_file_name  # type: ignore[attr-defined]
        wuggy_plugin.default_word_lexicon = lexicon_file_name  # type: ignore[attr-defined]
        wuggy_plugin.default_lookup_lexicon = lexicon_file_name  # type: ignore[attr-defined]

        self.gen.load(wuggy_plugin.public_name, wuggy_plugin)  # type: ignore[attr-defined]

    def _generate_with_kwargs(self, *words: str, kwargs: WuggyKwargs) -> set[str]:
        """Run generation with explicit kwargs; no mutation of self."""
        call_kwargs = {"input_sequences": list(words), **kwargs.to_dict()}
        return {
            match["pseudoword"] for match in self.gen.generate_classic(**call_kwargs)
        }

    def generate_candidates(self, *words: str) -> set[str]:
        """Generate candidate non-words with the configured (strict) kwargs."""
        return self._generate_with_kwargs(*words, kwargs=self.wuggy_kwargs)

    def generate_candidates_with_fallback(self, *words: str) -> set[str]:
        """Accumulate candidates down the fallback chain until the target count is met."""
        target = self.wuggy_kwargs.ncandidates_per_sequence
        result: set[str] = set()
        for fallback_kwargs in FALLBACK_KWARGS_CHAIN:
            if len(result) >= target:
                break
            result |= self._generate_with_kwargs(*words, kwargs=fallback_kwargs)
        return result

    def generate_candidates_safe(self, *words: str) -> set[str]:
        """Strict generation with a hard wall-clock timeout; empty set on timeout."""
        kwargs = {"input_sequences": list(words), **self.wuggy_kwargs.to_dict()}

        def _collect() -> set[str]:
            return {
                match["pseudoword"] for match in self.gen.generate_classic(**kwargs)
            }

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_collect)
            try:
                return future.result(
                    timeout=self.wuggy_kwargs.max_search_time_per_sequence * len(words)
                    + 5
                )
            except FuturesTimeoutError:
                logger.warning(f"generate_candidates timed out for words: {words}")
                return set()
