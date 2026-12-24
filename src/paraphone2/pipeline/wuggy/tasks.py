import collections
import typing as t
from pathlib import Path

import polars as pl
import tqdm
from joblib import Parallel, delayed
from nltk.tokenize import SyllableTokenizer

from paraphone2.core import BaseTask, Workspace, WorkspaceCSV, WuggyForm
from paraphone2.core.utils import (
    check_syllabic,
    fmt_syllabic,
    logger,
    syllabic_to_phonetic,
)
from paraphone2.pipeline.filter.words.base import word_list_path
from paraphone2.pipeline.imports.language import (
    DictionaryCSV,
    installed_pack,
    require_orthographic,
)
from paraphone2.pipeline.syllabify.separator import Separator
from paraphone2.pipeline.syllabify.syllabification import Syllabifier
from paraphone2.pipeline.syllabify.tasks import (
    SyllabifiedOrthographicWordsCSV,
    SyllabifiedWordsCSV,
)
from paraphone2.pipeline.tokenize.tasks import TokenizedWordsCSV

from .generate import WuggyGenerator
from .plugin import OrthographicPlugin, ParaphoneLanguagePlugin, PhoneticPlugin

_DICT_ONLY_FREQUENCY = 1.0  # placeholder per-million for words absent from the corpus
_INFIX: dict[WuggyForm, str] = {"phonetic": "phon", "orthographic": "ortho"}


def _has_nucleus(segmental: str, vowels: set[str]) -> bool:
    """True if every '-'-separated syllable of `segmental` has at least one vowel phoneme."""
    return all(
        any(phoneme in vowels for phoneme in syllable.split(" ") if phoneme)
        for syllable in segmental.split("-")
    )


class WuggyLexiconCSV(WorkspaceCSV):
    """The wuggy base lexicon: key -> segmental (syllabified) + frequency.

    `key` is the generated surface form (phonetic form for phonetic, spelling for
    orthographic) — wuggy's "reference": its lookup key AND the real-word blocklist entry,
    matching what the plugin's `output_plain` emits, so rejection fires. Headerless: wuggy
    reads every line.
    """

    schema = pl.Schema(
        {"key": pl.String, "segmental": pl.String, "frequency": pl.Float64}
    )

    def __init__(self, file_path: Path) -> None:
        super().__init__(
            file_path, schema=self.schema, separator="\t", file_has_header=False
        )

    def __iter__(self) -> t.Iterator[tuple[str, str]]:
        with self.dict_reader as reader:
            for row in reader:
                yield row["key"], row["segmental"]

    def write_rows(self, rows: list[dict]) -> None:
        with self.dict_writer as writer:  # no header, by design
            for row in rows:
                writer.writerow(row)


class WuggyTargetsCSV(WorkspaceCSV):
    """Generation targets + surface map: one row per corpus word (`word`, its lexicon `key`)."""

    schema = pl.Schema({"word": pl.String, "key": pl.String})

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path, schema=self.schema, separator="\t")

    def __iter__(self) -> t.Iterator[tuple[str, str]]:
        with self.dict_reader as reader:
            for row in reader:
                yield row["word"], row["key"]

    def write_rows(self, rows: list[dict]) -> None:
        with self.dict_writer as writer:
            writer.writeheader()
            for row in rows:
                writer.writerow(row)


class PhoneticCandidatesCSV(WorkspaceCSV):
    """Phonetic non-words: source word + phonetic form + fake phonetic/syllabic."""

    schema = pl.Schema(
        {
            "word": pl.String,
            "phonetic": pl.String,
            "fake_phonetic": pl.String,
            "fake_syllabic": pl.String,
        }
    )

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path, schema=self.schema, separator="\t")

    def __iter__(self) -> t.Iterator[tuple[str, str, str, str]]:
        with self.dict_reader as reader:
            for row in reader:
                yield (
                    row["word"],
                    row["phonetic"],
                    row["fake_phonetic"],
                    row["fake_syllabic"],
                )


class OrthographicCandidatesCSV(WorkspaceCSV):
    """Orthographic non-words: source word + fake spelling + its orthographic syllabification."""

    schema = pl.Schema(
        {"word": pl.String, "fake_word": pl.String, "fake_syllabic": pl.String}
    )

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path, schema=self.schema, separator="\t")

    def __iter__(self) -> t.Iterator[tuple[str, str, str]]:
        with self.dict_reader as reader:
            for row in reader:
                yield row["word"], row["fake_word"], row["fake_syllabic"]


def _build_plugin(workspace: Workspace, form: WuggyForm) -> ParaphoneLanguagePlugin:
    pack = installed_pack(workspace)
    public_name = f"paraphone_{form}_{workspace.lang}"
    if form == "phonetic":
        return PhoneticPlugin(pack.phonetic.vowels, public_name)
    ortho = require_orthographic(workspace)
    graphemes = [
        *ortho.vowels.digraphs,
        *ortho.vowels.accented,
        *ortho.vowels.single,
    ]
    return OrthographicPlugin(graphemes, public_name)


def _build_generator(
    workspace: Workspace, form: WuggyForm, num_candidates: int, seed: int
) -> WuggyGenerator:
    """Load a wuggy generator for `form` from the workspace lexicon + pack plugin."""
    return WuggyGenerator(
        workspace.wuggy / f"lexicon.{_INFIX[form]}.csv",
        _build_plugin(workspace, form),
        num_candidates,
        seed,
    )


# A loaded wuggy generator is not picklable: wuggy's BigramChain subclasses defaultdict and
# drops its instance attributes on unpickle (language_plugin becomes `dict`). Each loky worker
# therefore builds its own generator once, cached by the run signature.
_WORKER_GENERATOR: WuggyGenerator | None = None
_WORKER_SIGNATURE: tuple[str, str, int, int] | None = None


def _worker_generate(
    key: str, root: str, form: WuggyForm, num_candidates: int, seed: int
) -> tuple[str, list[str]]:
    global _WORKER_GENERATOR, _WORKER_SIGNATURE
    signature = (root, form, num_candidates, seed)
    if _WORKER_GENERATOR is None or _WORKER_SIGNATURE != signature:
        _WORKER_GENERATOR = _build_generator(
            Workspace(Path(root)), form, num_candidates, seed
        )
        _WORKER_SIGNATURE = signature
    return key, _WORKER_GENERATOR.generate_candidates(key)


class WuggyPrepareTask(BaseTask):
    """Build the wuggy lexicon (base = full pack dict ∪ corpus words) + target list for a form.

    Keyed on the generated surface (phonetic form / spelling) so wuggy's real-word rejection
    works. Skips when both working files exist, unless `rebuild` is set.
    """

    requires = [
        "generated/syllabified/{form}.csv",
        "generated/tokenized/all.csv",
        "imported/language_pack/dict.csv",
        "imported/language_pack/*.yaml",
    ]
    creates = [
        "generated/wuggy/lexicon.{infix}.csv",
        "generated/wuggy/words.{infix}.csv",
    ]

    def __init__(
        self, form: WuggyForm, rebuild: bool = False, step: int | None = None
    ) -> None:
        super().__init__()
        self.form = form
        self.rebuild = rebuild
        self.step = step
        self._output_context = {"form": form, "infix": _INFIX[form]}
        self.stats_subpath = Path(f"wuggy_prepare_{form}.yaml")

    def _key(self, word: str, segmental: str) -> str:
        return word if self.form == "orthographic" else syllabic_to_phonetic(segmental)

    def run(self, workspace: Workspace) -> None:
        workspace.wuggy.mkdir(parents=True, exist_ok=True)
        infix = _INFIX[self.form]  # pyright: ignore[reportArgumentType]
        lexicon_csv = WuggyLexiconCSV(workspace.wuggy / f"lexicon.{infix}.csv")
        targets_csv = WuggyTargetsCSV(workspace.wuggy / f"words.{infix}.csv")
        if (
            lexicon_csv.file_path.exists()
            and targets_csv.file_path.exists()
            and not self.rebuild
        ):
            logger.info(
                "wuggy working files exist; skipping prep "
                "(use --rebuild-inputs to force)."
            )
            return
        lexicon_csv.file_path.unlink(missing_ok=True)
        targets_csv.file_path.unlink(missing_ok=True)

        frequencies = TokenizedWordsCSV(workspace.tokenized / "all.csv").as_frequencies(
            normalise_per_million=True
        )
        if self.form == "orthographic":
            segmental_by_word, corpus_words = self._collect_orthographic(workspace)
        else:
            segmental_by_word, corpus_words = self._collect_phonetic(workspace)

        segmental_by_key: dict[str, str] = {}
        frequency_by_key: dict[str, float] = {}
        for word, segmental in segmental_by_word.items():
            if self.form == "phonetic":
                check_syllabic(segmental)
            key = self._key(word, segmental)
            segmental_by_key.setdefault(key, segmental)
            frequency_by_key[key] = frequency_by_key.get(key, 0.0) + frequencies.get(
                word, 0.0
            )

        lexicon_csv.write_rows(
            [
                {
                    "key": key,
                    "segmental": seg,
                    "frequency": frequency_by_key[key] or _DICT_ONLY_FREQUENCY,
                }
                for key, seg in segmental_by_key.items()
            ]
        )
        targets_csv.write_rows(
            [
                {"word": word, "key": self._key(word, segmental_by_word[word])}
                for word in corpus_words
            ]
        )
        self.stats["lexicon_entries"] = len(segmental_by_key)
        logger.info(
            f"Wrote {len(segmental_by_key)} lexicon entries and {len(corpus_words)} "
            f"{self.form} targets to {workspace.wuggy}"
        )

    def _collect_phonetic(
        self, workspace: Workspace
    ) -> tuple[dict[str, str], list[str]]:
        pack = installed_pack(workspace)
        vowels = set(pack.phonetic.vowels)
        segmental: dict[str, str] = {}
        corpus_words: list[str] = []
        self.stats = {
            "corpus": 0,
            "dict_only": 0,
            "dropped": 0,
            "dropped_no_nucleus": 0,
        }

        for word, _phonetic, syllabic in SyllabifiedWordsCSV(
            word_list_path(workspace, "phonetic", self.step)
        ):
            form = fmt_syllabic(syllabic)
            if not _has_nucleus(form, vowels):
                self.stats["dropped_no_nucleus"] += 1
                continue
            segmental[word] = form
            corpus_words.append(word)
            self.stats["corpus"] += 1

        syllabifier = Syllabifier(
            pack.phonetic.onsets,
            pack.phonetic.vowels,
            Separator(phone=" ", syllable="/", word=";"),
            log=logger,
        )
        dictionary = DictionaryCSV(workspace.language_pack / "dict.csv")
        dict_syllabic = dictionary.syllabic_map()
        for word, phonemes, _syllabic in dictionary:
            if word in segmental:
                continue
            ready = dict_syllabic.get(word)
            if ready:
                form = ready
            else:
                try:
                    form = syllabifier.syllabify_word(" ".join(phonemes))
                except RuntimeError:
                    self.stats["dropped"] += 1
                    continue
            if not _has_nucleus(form, vowels):
                self.stats["dropped_no_nucleus"] += 1
                continue
            segmental[word] = form
            self.stats["dict_only"] += 1
        return segmental, corpus_words

    def _collect_orthographic(
        self, workspace: Workspace
    ) -> tuple[dict[str, str], list[str]]:
        segmental: dict[str, str] = {}
        corpus_words: list[str] = []
        for word, syllabic in SyllabifiedOrthographicWordsCSV(
            word_list_path(workspace, "orthographic", self.step)
        ):
            segmental[word] = syllabic
            corpus_words.append(word)

        dictionary = DictionaryCSV(workspace.language_pack / "dict.csv")
        ortho_syllabic = dictionary.ortho_syllabic_map()
        tokenizer = SyllableTokenizer(lang=workspace.lang)
        self.stats = {"corpus": len(segmental), "dict_only": 0, "dropped": 0}
        for word, _phonemes, _syllabic in dictionary:
            if word in segmental:
                continue
            segmental[word] = ortho_syllabic.get(word) or "-".join(
                tokenizer.tokenize(word)
            )
            self.stats["dict_only"] += 1
        return segmental, corpus_words


class WuggyGenerationTask(BaseTask):
    """Generate non-words for a form's corpus targets, over the prepared base lexicon."""

    requires = [
        "generated/wuggy/lexicon.{infix}.csv",
        "generated/wuggy/words.{infix}.csv",
    ]
    creates = ["generated/candidates/{form}.csv"]

    def __init__(
        self,
        form: WuggyForm,
        num_candidates: int = 10,
        num_workers: int = 1,
        seed: int = 4577,
    ) -> None:
        super().__init__()
        self.form = form
        self.num_candidates = num_candidates
        self.num_workers = num_workers
        self.seed = seed
        self._output_context = {"form": form, "infix": _INFIX[form]}
        self.stats_subpath = Path(f"wuggy_generate_{form}.yaml")

    def run(self, workspace: Workspace) -> None:
        infix = _INFIX[self.form]  # pyright: ignore[reportArgumentType]
        targets = list(WuggyTargetsCSV(workspace.wuggy / f"words.{infix}.csv"))
        words_by_key: dict[str, list[str]] = collections.defaultdict(list)
        for word, key in targets:
            words_by_key[key].append(word)
        keys = sorted(words_by_key)
        logger.info(f"Generating {self.form} non-words for {len(keys)} forms")

        results = self._generate(workspace, keys)

        workspace.candidates.mkdir(parents=True, exist_ok=True)
        if self.form == "orthographic":
            written = self._write_orthographic(workspace, results, words_by_key)
        else:
            written = self._write_phonetic(workspace, results, words_by_key)
        self.stats = {"forms": len(keys), "candidates": written}
        logger.info(f"Wrote {written} {self.form} candidates")

    def _write_phonetic(
        self,
        workspace: Workspace,
        results: list[tuple[str, list[str]]],
        words_by_key: dict[str, list[str]],
    ) -> int:
        out_csv = PhoneticCandidatesCSV(workspace.candidates / "phonetic.csv")
        written = 0
        with out_csv.dict_writer as writer:
            writer.writeheader()
            for key, fakes in results:
                if not fakes:
                    continue
                for word in words_by_key[key]:
                    for fake_syllabic in fakes:
                        writer.writerow(
                            {
                                "word": word,
                                "phonetic": key,
                                "fake_phonetic": syllabic_to_phonetic(fake_syllabic),
                                "fake_syllabic": fake_syllabic,
                            }
                        )
                        written += 1
        return written

    def _write_orthographic(
        self,
        workspace: Workspace,
        results: list[tuple[str, list[str]]],
        words_by_key: dict[str, list[str]],
    ) -> int:
        out_csv = OrthographicCandidatesCSV(workspace.candidates / "orthographic.csv")
        written = 0
        with out_csv.dict_writer as writer:
            writer.writeheader()
            for key, fakes in results:
                if not fakes:
                    continue
                for word in words_by_key[key]:
                    for fake_syllabic in fakes:
                        writer.writerow(
                            {
                                "word": word,
                                "fake_word": fake_syllabic.replace("-", ""),
                                "fake_syllabic": fake_syllabic,
                            }
                        )
                        written += 1
        return written

    def _generate(
        self, workspace: Workspace, keys: list[str]
    ) -> list[tuple[str, list[str]]]:
        """Serial in-process, or parallel with one generator built per worker.

        A loaded wuggy generator can't be pickled across processes, so the parallel path sends
        only picklable inputs and each worker constructs its own generator once.
        """
        if self.num_workers > 1:
            return t.cast(
                "list[tuple[str, list[str]]]",
                Parallel(n_jobs=self.num_workers, backend="loky")(
                    delayed(_worker_generate)(
                        key,
                        str(workspace.root_path),
                        self.form,
                        self.num_candidates,
                        self.seed,
                    )
                    for key in keys
                ),
            )
        generator = _build_generator(
            workspace, self.form, self.num_candidates, self.seed
        )  # pyright: ignore[reportArgumentType]
        return [(key, generator.generate_candidates(key)) for key in tqdm.tqdm(keys)]
