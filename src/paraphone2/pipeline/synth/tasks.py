import asyncio
import random
import typing as t
from asyncio import Semaphore
from pathlib import Path

import polars as pl
from aiolimiter import AsyncLimiter
from google.api_core import exceptions as google_exceptions
from google.cloud.texttospeech_v1 import SynthesisInput
from tqdm.asyncio import tqdm as async_tqdm

from paraphone2.core import BaseTask, Workspace, WorkspaceCSV
from paraphone2.core.exceptions import UnsupportedError
from paraphone2.core.utils import logger
from paraphone2.pipeline.filter.base import last_step, step_path
from paraphone2.pipeline.imports.language import installed_pack

from .payload import build_requests, request_text
from .synthesizer import (
    SILENCE_RMS,
    TTS_MODEL_TYPE,
    AudioFormat,
    ConfigurableSynthesizer,
    GoogleSpeakSynthesizer,
    audio_rms,
    full_voice_id,
    write_audio,
)

# API errors that concern one form and don't stop the run: a request Google rejects, or a transient
# error that outlasted the retries (GoogleSpeakSynthesizer.RETRY).
_PER_FORM_ERRORS = (google_exceptions.InvalidArgument, google_exceptions.RetryError)


def _warn_same_audio(requests: dict[str, SynthesisInput]) -> None:
    """Warn about distinct forms sent to Google as the same string: they get the same audio.

    Causes: phones merged by the pack's folding (de `ɛː`/`ɛ`), or boundaries lost when joining
    phones (`t s`/`ts`).
    """
    by_string: dict[str, list[str]] = {}
    for form, request in requests.items():
        by_string.setdefault(request_text(request), []).append(form)
    shared = [group for group in by_string.values() if len(group) > 1]
    if not shared:
        return
    examples = "; ".join(" = ".join(group) for group in shared[:5])
    logger.warning(
        f"{sum(len(g) for g in shared)} forms are sent to the TTS as the same string as another "
        f"form ({len(shared)} groups) and will get the same audio, e.g. {examples}"
    )


def _words_file(split: str | None) -> str:
    """Name of the list of forms to synthesise: one per split, else `words.csv`."""
    return f"words_{split}.csv" if split else "words.csv"


class WordsForSynthCSV(WorkspaceCSV):
    """Flat deduplicated list of phonetic forms to synthesise (phonetic -> filename stem)."""

    schema = pl.Schema({"phonetic": pl.String, "filename": pl.String})

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path, schema=self.schema, separator="\t")

    def __iter__(self) -> t.Iterator[tuple[str, str]]:
        with self.dict_reader as reader:
            for row in reader:
                yield row["phonetic"], row["filename"]


class GatherSynthWordsTask(BaseTask):
    """Collect unique phonetic forms (real + fake) from the filtered candidates -> words.csv."""

    requires = ["generated/filtered_candidates/phonetic/candidates_0.csv"]
    creates = ["generated/synth/{words_file}"]

    def __init__(self, step: int | None = None, split: str | None = None) -> None:
        super().__init__()
        self.step = step
        self.split = split
        self._output_context = {"words_file": _words_file(split)}

    def run(self, workspace: Workspace) -> None:
        filtered_dir = workspace.filtered_candidates_dir("phonetic")
        src = (
            step_path(filtered_dir, self.step)
            if self.step is not None
            else last_step(filtered_dir)[0]
        )
        df = pl.read_csv(src, separator="\t")
        if self.split is not None:
            splits = set(df["split"]) if "split" in df.columns else set()
            if self.split not in splits:
                raise UnsupportedError(
                    f"no split {self.split!r} in {src.name} (splits: "
                    f"{', '.join(sorted(splits)) or 'none, run `filter candidates split`'})"
                )
            df = df.filter(pl.col("split") == self.split)
        seen: set[str] = set()
        rows: list[dict[str, str]] = []
        for column in ("phonetic", "fake_phonetic"):
            for phonetic in df[column].drop_nulls():
                if phonetic not in seen:
                    seen.add(phonetic)
                    rows.append(
                        {"phonetic": phonetic, "filename": phonetic.replace(" ", "_")}
                    )
        rows.sort(key=lambda r: r["phonetic"])
        workspace.synth.mkdir(parents=True, exist_ok=True)
        words_path = workspace.synth / _words_file(self.split)
        WordsForSynthCSV(words_path).write(rows)
        logger.info(f"[synth/gather] {len(rows)} unique phonetic forms -> {words_path}")


class _SynthWordsBase(BaseTask):
    """Rate-limited async phoneme synthesis."""

    MAX_REQUEST_PER_SECOND = 12
    MAX_CONCURRENT_REQUEST = 10

    def __init__(self, audio_format: AudioFormat) -> None:
        super().__init__()
        self.audio_format: AudioFormat = audio_format
        self._output_context = {"ext": audio_format}
        self.rate_limiter = AsyncLimiter(self.MAX_REQUEST_PER_SECOND, time_period=1)
        self.semaphore = Semaphore(self.MAX_CONCURRENT_REQUEST)

    def audio_path(self, folder: Path, form: str, name_prepends: str = "") -> Path:
        return folder / f"{name_prepends}{form.replace(' ', '_')}.{self.audio_format}"

    async def _limited(self, coro):
        async with self.rate_limiter, self.semaphore:
            return await coro

    async def run_pho_synth(
        self,
        workspace: Workspace,
        requests: dict[str, SynthesisInput],
        synth: GoogleSpeakSynthesizer,
        folder: Path,
        name_prepends: str = "",
    ) -> None:
        """Synthesize `requests` (keyed by form), writing each file as soon as it is received.

        A form whose request is rejected, or still fails after the retries, is logged as an error.
        A silent result goes to `folder/silent` and is logged too. Neither is written to
        `folder`, so the next `synth words` run retries them.

        Raises:
            google.api_core.exceptions.GoogleAPICallError: any other API error (credentials,
                permissions, unknown voice...), which would fail every request: the run stops.
        """
        silent_folder = folder / "silent"
        n_silent = n_failed = 0

        async def _one(form: str, request: SynthesisInput) -> None:
            nonlocal n_silent, n_failed
            try:
                audio_bytes = await self._limited(synth.synthesize(request))
            except _PER_FORM_ERRORS as err:
                n_failed += 1
                self.record_error(
                    f"TTS failed for {form} with {synth.voice_id}: {err}",
                    workspace,
                    exc=err,
                )
                return

            output_folder = folder
            rms = audio_rms(audio_bytes)
            if rms < SILENCE_RMS:
                n_silent += 1
                output_folder = silent_folder
                output_folder.mkdir(exist_ok=True)
                self.record_error(
                    f"TTS returned silence for {form} with {synth.voice_id} "
                    f"(rms={rms:.4f}); saved in {silent_folder}",
                    workspace,
                )
            path = self.audio_path(output_folder, form, name_prepends)
            write_audio(audio_bytes, path, self.audio_format)

        await async_tqdm.gather(*(_one(form, req) for form, req in requests.items()))
        if n_silent or n_failed:
            logger.warning(
                f"{synth.voice_id}: {n_failed} of {len(requests)} forms failed and {n_silent} came "
                f"back silent; see {workspace.logs / 'errors'}"
            )


class SynthWordsTask(_SynthWordsBase):
    """Synthesize the forms of synth/words.csv (or of one split) with `voices`, else the pack's."""

    requires = ["imported/credentials/credentials.json", "generated/synth/{words_file}"]
    creates = ["generated/synth/audio/*/*.{ext}"]

    def __init__(
        self,
        no_confirmation: bool = False,
        model: TTS_MODEL_TYPE = "chirp3",
        audio_format: AudioFormat = "flac",
        split: str | None = None,
        voices: t.Sequence[str] = (),
    ) -> None:
        super().__init__(audio_format)
        self.no_confirmation = no_confirmation
        self.model: TTS_MODEL_TYPE = model
        self.split = split
        self.voices = tuple(voices)
        self._output_context["words_file"] = _words_file(split)

    def outputs_exist(self, workspace: Workspace) -> bool:
        """Incremental skip is handled per-voice in run(); don't pre-skip the task"""
        return False

    def _missing_forms(self, folder: Path, forms: t.Iterable[str]) -> list[str]:
        """The forms with no audio file in `folder` yet."""
        return [f for f in forms if not self.audio_path(folder, f).exists()]

    def run(self, workspace: Workspace) -> None:
        df = WordsForSynthCSV(workspace.synth / _words_file(self.split)).to_polars()
        phonetic_forms: list[str] = df["phonetic"].to_list()

        pack = installed_pack(workspace)
        language_code = pack.synth.language_code
        voice_ids = pack.synth.voices.get(self.model)
        if self.voices and language_code:
            voice_ids = [
                full_voice_id(name, language_code, self.model) for name in self.voices
            ]
        if not language_code or not voice_ids:
            raise UnsupportedError(
                f"the {workspace.lang!r} pack has no TTS voices for model {self.model!r}; "
                f"add synth.language_code + synth.voices to the pack (see paraphone_languages / PL13)"
            )
        credentials_path = workspace.credentials / "credentials.json"

        requests = build_requests(phonetic_forms, pack.synth)
        _warn_same_audio(requests)

        audio_root = workspace.synth / "audio"
        remaining: dict[str, list[str]] = {}
        for voice_id in voice_ids:
            remaining[voice_id] = self._missing_forms(audio_root / voice_id, requests)
            skipped = len(requests) - len(remaining[voice_id])
            if skipped:
                logger.info(f"{skipped} already synthesized for {voice_id}, skipping")

        total_chars = sum(
            len(request_text(requests[f]))
            for forms in remaining.values()
            for f in forms
        )
        total_cost = (
            total_chars * GoogleSpeakSynthesizer.TTS_PRICING_PER_CHAR[self.model]
        )
        logger.info(
            f"{sum(len(f) for f in remaining.values())} requests ({len(requests)} forms × "
            f"{len(voice_ids)} {self.model} voices, minus those already done), "
            f"{total_chars:,} billed characters: estimated cost ${total_cost:.2f}, "
            f"or less if the monthly free tier isn't used up"
        )
        if not self.no_confirmation:
            if input("Proceed? [y/N] ").lower() != "y":
                logger.info("Aborted.")
                return

        async def _run() -> None:
            for voice_id in voice_ids:
                synth = ConfigurableSynthesizer(
                    language_code,
                    voice_id,
                    credentials_path,
                    self.audio_format,
                )
                voice_folder = audio_root / voice_id
                todo = {form: requests[form] for form in remaining[voice_id]}
                logger.info(f"Synthesizing {len(todo)} forms for {voice_id}")
                voice_folder.mkdir(parents=True, exist_ok=True)
                await self.run_pho_synth(workspace, todo, synth, voice_folder)

        asyncio.run(_run())


class TestSynthWordsTask(_SynthWordsBase):
    """Synthesise a sample of words + their non-words, with every configured voice, to validate TTS."""

    requires = [
        "imported/credentials/credentials.json",
        "generated/filtered_candidates/phonetic/candidates_0.csv",
    ]
    creates = ["generated/synth/tests/*.{ext}"]

    def __init__(
        self,
        number_of_words: int = 5,
        step: int | None = None,
        model: TTS_MODEL_TYPE | None = None,
        audio_format: AudioFormat = "flac",
        voices: t.Sequence[str] = (),
    ) -> None:
        super().__init__(audio_format)
        if voices and model is None:
            raise UnsupportedError("--voices needs --model")
        self.number_of_words = number_of_words
        self.step = step
        self.model: TTS_MODEL_TYPE | None = model
        self.voices = tuple(voices)

    def outputs_exist(self, workspace: Workspace) -> bool:
        """Always re-run the test sample; don't pre-skip on the glob."""
        return False

    def run(self, workspace: Workspace) -> None:
        pack = installed_pack(workspace)
        language_code = pack.synth.language_code
        if not language_code or not (pack.synth.voices or self.voices):
            raise UnsupportedError(
                f"the {workspace.lang!r} pack has no TTS voices; add synth.language_code + "
                f"synth.voices to the pack (see paraphone_languages / PL13)"
            )

        if self.model is not None and self.voices:
            voice_ids = [
                full_voice_id(name, language_code, self.model) for name in self.voices
            ]
        elif self.model is not None:
            voice_ids = pack.synth.voices.get(self.model, [])
            if not voice_ids:
                raise UnsupportedError(
                    f"the {workspace.lang!r} pack has no {self.model!r} voices; "
                    f"available models: {', '.join(pack.synth.voices) or '(none)'}"
                )
        else:
            # every voice across every model
            voice_ids = [v for voices in pack.synth.voices.values() for v in voices]

        credentials_path = workspace.credentials / "credentials.json"

        filtered_dir = workspace.filtered_candidates_dir("phonetic")
        src = (
            step_path(filtered_dir, self.step)
            if self.step is not None
            else last_step(filtered_dir)[0]
        )
        df = pl.read_csv(
            src, separator="\t", columns=["word", "phonetic", "fake_phonetic"]
        )

        rng = random.Random()
        words = df["word"].unique().to_list()
        sampled = rng.sample(words, min(self.number_of_words, len(words)))
        real_forms: list[str] = []
        fake_forms: list[str] = []
        for word in sampled:
            rows = df.filter(pl.col("word") == word)
            real_forms.append(rows["phonetic"][0])
            fake_forms.append(rng.choice(rows["fake_phonetic"].drop_nulls().to_list()))

        real_requests = build_requests(real_forms, pack.synth)
        fake_requests = build_requests(fake_forms, pack.synth)

        logger.info(
            f"Synthesizing {len(real_forms)} words + {len(fake_forms)} non-words "
            f"with {len(voice_ids)} voices"
        )
        tests_folder = workspace.synth / "tests"
        tests_folder.mkdir(parents=True, exist_ok=True)

        async def _run() -> None:
            for voice_id in voice_ids:
                synth = ConfigurableSynthesizer(
                    language_code,
                    voice_id,
                    credentials_path,
                    self.audio_format,
                )
                await self.run_pho_synth(
                    workspace,
                    real_requests,
                    synth,
                    tests_folder,
                    name_prepends=f"{voice_id}_word_",
                )
                await self.run_pho_synth(
                    workspace,
                    fake_requests,
                    synth,
                    tests_folder,
                    name_prepends=f"{voice_id}_nonword_",
                )

        asyncio.run(_run())
