import asyncio
import io
import random
import typing as t
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from google.api_core.exceptions import GoogleAPICallError
from google.cloud import texttospeech
from google.cloud.texttospeech_v1 import SynthesisInput

from paraphone2.core import UnsupportedError, logger

VOICES = {
    "wavenet": {
        "fr": [
            "fr-FR-Wavenet-A",
            "fr-FR-Wavenet-B",
            "fr-FR-Wavenet-C",
            "fr-FR-Wavenet-D",
        ],
        "en": [
            "en-US-Wavenet-A",
            "en-US-Wavenet-B",
            "en-US-Wavenet-C",
            "en-US-Wavenet-F",
        ],
    },
    "neural2": {
        "fr": [
            "fr-FR-Neural2-A",
            "fr-FR-Neural2-B",
            "fr-FR-Neural2-C",
            "fr-FR-Neural2-D",
        ],
        "en": [
            "en-US-Neural2-A",
            "en-US-Neural2-B",
            "en-US-Neural2-C",
            "en-US-Neural2-F",
        ],
    },
    "chirp3": {
        "fr": [
            "fr-FR-Chirp3-HD-Aoede",  # Female
            "fr-FR-Chirp3-HD-Kore",  # Female
            "fr-FR-Chirp3-HD-Achird",  # Male
            "fr-FR-Chirp3-HD-Algenib",  # Male
        ],
        "en": [
            "en-US-Chirp3-HD-Aoede",  # Female
            "en-US-Chirp3-HD-Kore",  # Female
            "en-US-Chirp3-HD-Achird",  # Male
            "en-US-Chirp3-HD-Algenib",  # Male
        ],
    },
}
TTS_MODEL_TYPE = t.Literal["wavenet", "neural2", "chirp3"]
AudioFormat = t.Literal["ogg", "wav", "flac"]
_WAV_SAMPLE_RATE = 24000
_API_ENCODING: dict[AudioFormat, texttospeech.AudioEncoding] = {
    "ogg": texttospeech.AudioEncoding.OGG_OPUS,
    "wav": texttospeech.AudioEncoding.LINEAR16,
    # PCM (AudioEncoding.PCM) would avoid the header stripping below but causes
    # silent failures on some voice types (e.g. Chirp3-HD) with an unknown API
    # error — the upstream _synth_worker swallows the exception so the cause is
    # not diagnosable without patching it.
    # --> TODO(paraphone2): expose the GoogleAPICallError message in _synth_worker,
    # --> then re-evaluate PCM once the failure mode is understood.
    "flac": texttospeech.AudioEncoding.LINEAR16,
}


def write_audio(audio_bytes: bytes, path: Path, audio_format: AudioFormat) -> None:
    if audio_format in ("wav", "ogg"):
        path.write_bytes(audio_bytes)
    elif audio_format == "flac":
        with wave.open(io.BytesIO(audio_bytes)) as wf:
            raw_frames = wf.readframes(wf.getnframes())
            sample_rate = wf.getframerate()
            data = np.frombuffer(raw_frames, dtype=np.int16)
            sf.write(str(path), data, samplerate=sample_rate, subtype="PCM_16")
    else:
        raise UnsupportedError(f"This {audio_format} is not supported")


class GoogleSpeakSynthesizer:
    SSML_TEMPLATE = (
        """<speak><phoneme alphabet="ipa" ph="{phonemes}"></phoneme></speak>"""
    )
    TTS_PRICING_PER_CHAR = {
        "standard": 0.000004,  # $4.00 per 1 million characters
        "wavenet": 0.000016,  # $16.00 per 1 million characters
        "neural2": 0.000016,  # $16.00 per 1 million characters (Same tier as WaveNet)
        "chirp3": 0.000030,  # $30.00 per 1 million characters
    }
    NUMBER_RETRIES = 4
    RETRY_WAIT_TIME = 10.0

    def __init__(self, language_code: str, voice_id: str, credentials_path: Path):
        self.lang = language_code
        self.credentials_file = credentials_path
        self.voice_id = voice_id
        self.credentials_file = credentials_path
        self.voice = texttospeech.VoiceSelectionParams(
            language_code=self.lang,
            name=self.voice_id,
        )
        self.audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.OGG_OPUS
        )
        self.client = texttospeech.TextToSpeechAsyncClient.from_service_account_file(
            str(credentials_path)
        )

    async def _synth_worker(self, synth_input: SynthesisInput) -> bytes | None:
        for _ in range(self.NUMBER_RETRIES):
            try:
                response = await self.client.synthesize_speech(
                    input=synth_input, voice=self.voice, audio_config=self.audio_config
                )
            except GoogleAPICallError:
                wait_time = random.random() * self.RETRY_WAIT_TIME
                logger.debug(f"Error in synth, retrying in {wait_time}s")
                await asyncio.sleep(wait_time)
                continue
            else:
                return response.audio_content
        else:
            return None

    async def synth_ssml(self, ssml: str) -> bytes | None:
        response = await self._synth_worker(texttospeech.SynthesisInput(ssml=ssml))
        return response

    async def synth_phonemes(
        self, phonemes: list[str]
    ) -> tuple[bytes | None, list[str]]:
        ssml = self.SSML_TEMPLATE.format(phonemes="".join(phonemes))
        response = await self.synth_ssml(ssml)
        return response, phonemes

    async def synth_text(self, text: str) -> bytes | None:
        response = await self._synth_worker(texttospeech.SynthesisInput(text=text))
        return response

    async def synth_word(self, word: str) -> tuple[bytes | None, str]:
        response = await self.synth_text(word)
        return response, word


class ConfigurableSynthesizer(GoogleSpeakSynthesizer):
    def __init__(
        self,
        lang: str,
        voice_id: str,
        credentials_path: Path,
        audio_format: AudioFormat,
    ) -> None:
        super().__init__(lang, voice_id, credentials_path)
        encoding = _API_ENCODING[audio_format]
        if audio_format in ("wav", "flac"):
            self.audio_config = texttospeech.AudioConfig(
                audio_encoding=encoding,
                sample_rate_hertz=_WAV_SAMPLE_RATE,
            )
        else:
            self.audio_config = texttospeech.AudioConfig(audio_encoding=encoding)
