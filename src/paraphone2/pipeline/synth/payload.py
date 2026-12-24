"""Phonetic forms -> Google TTS requests, using the language pack's `synth` settings.

Google returns silence, with no error, for a whole `ph` string that contains a phone it doesn't
accept, so a phone missing from the pack's `supported` list raises here, before any API call.
"""

from google.cloud.texttospeech_v1 import SynthesisInput

from paraphone2.core import UnsupportedError
from paraphone2.pipeline.imports.language import SynthConfig

from .japanese import UnconvertibleError, phonemes_to_katakana

SSML_TEMPLATE = """<speak><phoneme alphabet="ipa" ph="{phonemes}"></phoneme></speak>"""


def _fold(phones: list[str], config: SynthConfig) -> str:
    """Apply the pack's folding and join; checked against `supported` unless it is empty."""
    # a phone can be folded to several, separated by spaces
    folded = [out for p in phones for out in config.folding.get(p, p).split()]
    missing = sorted(set(folded) - set(config.supported)) if config.supported else []
    if missing:
        raise UnconvertibleError(
            f"phones not supported by the TTS: {', '.join(missing)} in {phones}"
        )
    return "".join(folded)


def build_request(form: str, config: SynthConfig) -> SynthesisInput:
    """The request for one space-separated form.

    Raises:
        UnconvertibleError: if the form can't be written in the TTS alphabet.
        UnsupportedError: if the pack's `tts_alphabet` is unknown.
    """
    phones = form.split(" ")
    if config.tts_alphabet == "ipa":
        return SynthesisInput(ssml=SSML_TEMPLATE.format(phonemes=_fold(phones, config)))
    if config.tts_alphabet == "yomigana":
        # Plain text, not SSML <phoneme alphabet="yomigana">: with Chirp3-HD, SSML dropped vowels
        # (バアイ -> "bai"). Accent is therefore uncontrolled.
        return SynthesisInput(text=phonemes_to_katakana(phones))
    raise UnsupportedError(
        f"unsupported TTS alphabet {config.tts_alphabet!r} (supported: ipa, yomigana)"
    )


def build_requests(forms: list[str], config: SynthConfig) -> dict[str, SynthesisInput]:
    """Map each space-separated form to its request, so bad forms fail before any API call.

    Raises:
        UnsupportedError: if the pack's `tts_alphabet` is unknown, or if any form can't be
            converted; the message gives the first few.
    """
    requests: dict[str, SynthesisInput] = {}
    errors: list[str] = []
    for form in forms:
        try:
            requests[form] = build_request(form, config)
        except UnconvertibleError as err:
            errors.append(str(err))
    if errors:
        fix = "drop them"
        if config.tts_alphabet == "ipa":
            fix = f"fix the pack's synth.folding / synth.supported or {fix}"
        raise UnsupportedError(
            f"{len(errors)} of {len(forms)} forms can't be sent to the TTS; {fix}, "
            f"e.g. {'; '.join(errors[:5])}"
        )
    return requests


def request_text(request: SynthesisInput) -> str:
    """The text or SSML string sent to Google, which bills every character, tags included."""
    return request.ssml or request.text


def tts_inputs(forms: list[str], config: SynthConfig) -> dict[str, str]:
    """Map each form to the string sent to Google: forms with the same one get the same audio.

    Raises:
        UnsupportedError: as `build_requests`.
    """
    return {f: request_text(r) for f, r in build_requests(forms, config).items()}
