import io
import typing as t
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from google.api_core import exceptions as google_exceptions
from google.api_core.retry import AsyncRetry, if_exception_type
from google.cloud import texttospeech
from google.cloud.texttospeech_v1 import SynthesisInput

from paraphone2.core import UnsupportedError

TTS_MODEL_TYPE = t.Literal["wavenet", "neural2", "chirp3"]
AudioFormat = t.Literal["ogg", "wav", "flac"]
_WAV_SAMPLE_RATE = 24000
_API_ENCODING: dict[AudioFormat, texttospeech.AudioEncoding] = {
    "ogg": texttospeech.AudioEncoding.OGG_OPUS,
    "wav": texttospeech.AudioEncoding.LINEAR16,
    # PCM (AudioEncoding.PCM) would avoid the header stripping below but failed on
    # some voice types (e.g. Chirp3-HD) with an unknown API error.
    # --> TODO(paraphone2): re-test PCM with one synth test call and read the error in logs/errors/.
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
        # Encode FLAC in memory, then write the bytes with Python: libsndfile's C open() fails
        # with "System error" on non-ASCII paths (the IPA phonemes in the filename, e.g.
        # "…_p_ɔ_t_ə.flac"). Python's path.write_bytes handles the unicode filename fine.
        buffer = io.BytesIO()
        sf.write(buffer, data, samplerate=sample_rate, format="FLAC", subtype="PCM_16")
        path.write_bytes(buffer.getvalue())
    else:
        raise UnsupportedError(f"This {audio_format} is not supported")


# Whole-file RMS below this means Google returned silence (it does so, without an error, when it
# rejects the `ph` string). Measured on test samples: silent files <= 0.0043, speech >= 0.035.
SILENCE_RMS = 0.01


def audio_rms(audio_bytes: bytes) -> float:
    """RMS of the decoded audio (WAV or Ogg Opus bytes), in full-scale units (0 to 1)."""
    samples, _ = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))))


# how each model is written in Google's voice names, <language>-<model>-<voice>
_MODEL_IN_VOICE_ID: dict[TTS_MODEL_TYPE, str] = {
    "wavenet": "Wavenet",
    "neural2": "Neural2",
    "chirp3": "Chirp3-HD",
}


def full_voice_id(name: str, language_code: str, model: TTS_MODEL_TYPE) -> str:
    """`Kore` -> `en-US-Chirp3-HD-Kore`; a full name for that language and model is kept.

    Raises:
        UnsupportedError: if it is the full name of a voice of another language or model.
    """
    prefix = f"{language_code}-{_MODEL_IN_VOICE_ID[model]}-"
    if name.startswith(prefix):
        return name
    if "-" in name:
        raise UnsupportedError(f"{name!r} isn't a {model} voice for {language_code}")
    return prefix + name


class GoogleSpeakSynthesizer:
    # USD per billed character, after the monthly free tier. Every SSML character is billed, tags
    # included: https://cloud.google.com/text-to-speech/pricing
    TTS_PRICING_PER_CHAR = {
        "standard": 0.000004,  # $4.00 per 1 million characters
        "wavenet": 0.000004,  # $4.00 per 1 million characters (same SKU as Standard)
        "neural2": 0.000016,  # $16.00 per 1 million characters
        "chirp3": 0.000030,  # $30.00 per 1 million characters
    }
    # Only rate limiting and transient server errors are retried, with exponential backoff and
    # jitter, for at most `timeout` seconds; any other API error is raised at once.
    RETRY = AsyncRetry(
        predicate=if_exception_type(
            google_exceptions.ResourceExhausted,
            google_exceptions.ServiceUnavailable,
            google_exceptions.DeadlineExceeded,
            google_exceptions.InternalServerError,
        ),
        initial=1.0,
        multiplier=2.0,
        maximum=30.0,
        timeout=120.0,
    )
    REQUEST_TIMEOUT = 60.0

    def __init__(
        self,
        language_code: str,
        voice_id: str,
        credentials_path: Path,
    ):
        self.lang = language_code
        self.voice_id = voice_id
        self.voice = texttospeech.VoiceSelectionParams(
            language_code=self.lang, name=self.voice_id
        )
        self.audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.OGG_OPUS
        )
        self.client = texttospeech.TextToSpeechAsyncClient.from_service_account_file(
            str(credentials_path)
        )

    async def synthesize(self, request: SynthesisInput) -> bytes:
        """Send one request and return its audio.

        Raises:
            google.api_core.exceptions.GoogleAPICallError: a non-transient API error.
            google.api_core.exceptions.RetryError: transient errors until the retry timeout.
        """
        response = await self.client.synthesize_speech(
            input=request,
            voice=self.voice,
            audio_config=self.audio_config,
            retry=self.RETRY,
            timeout=self.REQUEST_TIMEOUT,
        )
        return response.audio_content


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
                audio_encoding=encoding, sample_rate_hertz=_WAV_SAMPLE_RATE
            )
        else:
            self.audio_config = texttospeech.AudioConfig(audio_encoding=encoding)
