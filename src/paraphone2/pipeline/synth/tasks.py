import asyncio
import random
import typing as t
from asyncio import Semaphore
from pathlib import Path

import polars as pl
from aiolimiter import AsyncLimiter
from tqdm.asyncio import tqdm as async_tqdm

from paraphone2.core import BaseTask, Workspace, WorkspaceCSV
from paraphone2.core.exceptions import UnsupportedError
from paraphone2.core.utils import logger
from paraphone2.pipeline.filter.base import last_step, step_path
from paraphone2.pipeline.imports.language import installed_pack

from .synthesizer import (
    TTS_MODEL_TYPE,
    AudioFormat,
    ConfigurableSynthesizer,
    GoogleSpeakSynthesizer,
    write_audio,
)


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
    creates = ["generated/synth/words.csv"]

    def __init__(self, step: int | None = None) -> None:
        super().__init__()
        self.step = step

    def run(self, workspace: Workspace) -> None:
        filtered_dir = workspace.filtered_candidates_dir("phonetic")
        src = (
            step_path(filtered_dir, self.step)
            if self.step is not None
            else last_step(filtered_dir)[0]
        )
        df = pl.read_csv(src, separator="\t", columns=["phonetic", "fake_phonetic"])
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
        WordsForSynthCSV(workspace.synth / "words.csv").write(rows)
        logger.info(
            f"[synth/gather] {len(rows)} unique phonetic forms -> {workspace.synth}/words.csv"
        )


class _SynthWordsBase(BaseTask):
    """Rate-limited async phoneme synthesis."""

    MAX_REQUEST_PER_SECOND = 12
    MAX_CONCURRENT_REQUEST = 10

    def __init__(self) -> None:
        super().__init__()
        self.rate_limiter = AsyncLimiter(self.MAX_REQUEST_PER_SECOND, time_period=1)
        self.semaphore = Semaphore(self.MAX_CONCURRENT_REQUEST)

    def store_output(
        self,
        audio_bytes: bytes,
        phonetic: str,
        folder: Path,
        name_prepends: str = "",
        name_appends: str = "",
    ) -> None:
        raise NotImplementedError

    async def _limited(self, coro):
        async with self.rate_limiter, self.semaphore:
            return await coro

    async def run_pho_synth(
        self,
        workspace: Workspace,
        forms: list[str],
        synth: GoogleSpeakSynthesizer,
        folder: Path,
        name_prepends: str = "",
    ) -> None:
        tasks = [self._limited(synth.synth_form(f.split(" "))) for f in forms]
        for audio_bytes, phonemes in await async_tqdm.gather(*tasks):
            if audio_bytes is None:
                self.record_error(
                    f"TTS returned no audio for {' '.join(phonemes)}", workspace
                )
                continue
            self.store_output(
                audio_bytes, " ".join(phonemes), folder, name_prepends=name_prepends
            )


class SynthWordsTask(_SynthWordsBase):
    """Synthesize all phonetic forms in synth/words.csv with every configured voice."""

    requires = ["imported/credentials/credentials.json", "generated/synth/words.csv"]
    creates = ["generated/synth/audio/*/*.{ext}"]

    def __init__(
        self,
        no_confirmation: bool = False,
        model: TTS_MODEL_TYPE = "chirp3",
        audio_format: AudioFormat = "flac",
    ) -> None:
        super().__init__()
        self.no_confirmation = no_confirmation
        self.model = model
        self.audio_format = audio_format
        self._output_context = {"ext": audio_format}

    def outputs_exist(self, workspace: Workspace) -> bool:
        """Incremental skip is handled per-voice in run(); don't pre-skip the task"""
        return False

    def store_output(
        self,
        audio_bytes: bytes,
        phonetic: str,
        folder: Path,
        name_prepends: str = "",
        name_appends: str = "",
    ) -> None:
        path = (
            folder
            / f"{name_prepends}{phonetic.replace(' ', '_')}{name_appends}.{self.audio_format}"
        )
        write_audio(audio_bytes, path, self.audio_format)  # pyright: ignore[reportArgumentType]

    def run(self, workspace: Workspace) -> None:
        df = WordsForSynthCSV(workspace.synth / "words.csv").to_polars()
        phonetic_forms: list[str] = df["phonetic"].to_list()

        pack = installed_pack(workspace)
        language_code = pack.synth.language_code
        tts_alphabet = pack.synth.tts_alphabet
        voice_ids = pack.synth.voices.get(self.model)
        if not language_code or not voice_ids:
            raise UnsupportedError(
                f"the {workspace.lang!r} pack has no TTS voices for model {self.model!r}; "
                f"add synth.language_code + synth.voices to the pack (see paraphone_languages / PL13)"
            )
        credentials_path = workspace.credentials / "credentials.json"

        ssml_len = len(GoogleSpeakSynthesizer.SSML_TEMPLATE.format(phonemes=""))
        total_chars = ssml_len + sum(len(p) for p in phonetic_forms)
        total_cost = (
            total_chars
            * GoogleSpeakSynthesizer.TTS_PRICING_PER_CHAR[self.model]
            * len(voice_ids)
        )
        logger.info(
            f"{len(phonetic_forms)} forms × {len(voice_ids)} voices — "
            f"estimated cost: ${total_cost:.4f} using ({self.model})"
        )
        if not self.no_confirmation:
            if input("Proceed? [Y/n] ").lower() != "y":
                logger.info("Aborted.")
                return

        audio_root = workspace.synth / "audio"
        ext = self.audio_format

        async def _run() -> None:
            for voice_id in voice_ids:
                synth = ConfigurableSynthesizer(
                    language_code,
                    voice_id,
                    credentials_path,
                    ext,  # pyright: ignore[reportArgumentType]
                    tts_alphabet=tts_alphabet,
                    folding=pack.synth.folding,
                    supported=pack.synth.supported,
                )
                voice_folder = audio_root / voice_id
                remaining = [
                    p
                    for p in phonetic_forms
                    if not (voice_folder / f"{p.replace(' ', '_')}.{ext}").exists()
                ]
                skipped = len(phonetic_forms) - len(remaining)
                if skipped:
                    logger.info(
                        f"{skipped} already synthesized for {voice_id}, skipping"
                    )
                logger.info(f"Synthesizing {len(remaining)} forms for {voice_id}")
                voice_folder.mkdir(parents=True, exist_ok=True)
                await self.run_pho_synth(workspace, remaining, synth, voice_folder)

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
        model: str | None = None,
        audio_format: AudioFormat = "flac",
    ) -> None:
        super().__init__()
        self.number_of_words = number_of_words
        self.step = step
        self.model = model
        self.audio_format = audio_format
        self._output_context = {"ext": audio_format}

    def outputs_exist(self, workspace: Workspace) -> bool:
        """Always re-run the test sample; don't pre-skip on the glob."""
        return False

    def store_output(
        self,
        audio_bytes: bytes,
        phonetic: str,
        folder: Path,
        name_prepends: str = "",
        name_appends: str = "",
    ) -> None:
        path = (
            folder
            / f"{name_prepends}{phonetic.replace(' ', '_')}{name_appends}.{self.audio_format}"
        )
        write_audio(audio_bytes, path, self.audio_format)  # pyright: ignore[reportArgumentType]

    def run(self, workspace: Workspace) -> None:
        pack = installed_pack(workspace)
        language_code = pack.synth.language_code
        tts_alphabet = pack.synth.tts_alphabet
        if not language_code or not pack.synth.voices:
            raise UnsupportedError(
                f"the {workspace.lang!r} pack has no TTS voices; add synth.language_code + "
                f"synth.voices to the pack (see paraphone_languages / PL13)"
            )

        # every voice across every model (not one per model)
        if self.model is not None:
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

        logger.info(
            f"Synthesizing {len(real_forms)} words + {len(fake_forms)} non-words "
            f"with {len(voice_ids)} voices"
        )
        tests_folder = workspace.synth / "tests"
        tests_folder.mkdir(parents=True, exist_ok=True)
        ext = self.audio_format

        async def _run() -> None:
            for voice_id in voice_ids:
                synth = ConfigurableSynthesizer(
                    language_code,
                    voice_id,
                    credentials_path,
                    ext,  # pyright: ignore[reportArgumentType]
                    tts_alphabet=tts_alphabet,
                    folding=pack.synth.folding,
                    supported=pack.synth.supported,
                )
                await self.run_pho_synth(
                    workspace,
                    real_forms,
                    synth,
                    tests_folder,
                    name_prepends=f"{voice_id}_word_",
                )
                await self.run_pho_synth(
                    workspace,
                    fake_forms,
                    synth,
                    tests_folder,
                    name_prepends=f"{voice_id}_nonword_",
                )

        asyncio.run(_run())
