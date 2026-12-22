"""Kunrei phonemes -> katakana, for the Japanese YOMIGANA synth path (handoff §4, inverse)."""

_VOWELS = "aiueo"
_ROWS: dict[str, str] = {
    "": "アイウエオ",
    "k": "カキクケコ",
    "g": "ガギグゲゴ",
    "s": "サシスセソ",
    "z": "ザジズゼゾ",
    "t": "タチツテト",
    "d": "ダ__デド",
    "n": "ナニヌネノ",
    "h": "ハヒフヘホ",
    "b": "バビブベボ",
    "p": "パピプペポ",
    "m": "マミムメモ",
    "r": "ラリルレロ",
}
_KANA2MORA: dict[str, tuple[str, str]] = {}
for _onset, _row in _ROWS.items():
    for _kana, _vowel in zip(_row, _VOWELS, strict=True):
        if _kana != "_":
            _KANA2MORA[_kana] = (_onset, _vowel)
_KANA2MORA |= {
    "ヤ": ("y", "a"),
    "ユ": ("y", "u"),
    "ヨ": ("y", "o"),
    "ワ": ("w", "a"),
    "ヲ": ("", "o"),
    "ヂ": ("z", "i"),
    "ヅ": ("z", "u"),
}
for _base in "キギシジチヂニヒビピミリ":
    _o = _KANA2MORA[_base][0]
    for _small, _vowel in zip("ャュョ", "auo", strict=True):
        _KANA2MORA[_base + _small] = (_o + "y", _vowel)

# Inverse: (onset, short-vowel) -> kana. First-wins, then fix the ambiguous ones (ジ over ヂ, etc.).
_MORA2KANA: dict[tuple[str, str], str] = {}
for _kana, _mora in _KANA2MORA.items():
    _MORA2KANA.setdefault(_mora, _kana)
_MORA2KANA[("z", "i")], _MORA2KANA[("z", "u")] = "ジ", "ズ"
_MORA2KANA[("", "o")] = "オ"
_MORA2KANA[("zy", "a")], _MORA2KANA[("zy", "u")], _MORA2KANA[("zy", "o")] = (
    "ジャ",
    "ジュ",
    "ジョ",
)

_CODA_KANA = {"N": "ン", "Q": "ッ", "": ""}


class UnconvertibleError(ValueError):
    """A phoneme sequence that can't be mapped back to katakana."""


def phonemes_to_katakana(phonemes: list[str]) -> str:
    """Group kunrei phonemes (onset/nucleus/coda) into morae and render katakana.

    Raises:
        UnconvertibleError: consonant cluster, dangling onset, stray N/Q, or no kana for a mora.
    """
    sylls: list[tuple[str, str, str]] = []  # (onset, nucleus, coda)
    onset = ""
    for pho in phonemes:
        base = pho.rstrip(":")
        if len(base) == 1 and base in _VOWELS:  # nucleus (short or long vowel)
            sylls.append((onset, pho, ""))
            onset = ""
        elif pho in ("N", "Q"):  # coda mora
            if not sylls or sylls[-1][2]:
                raise UnconvertibleError(f"stray {pho} in {phonemes}")
            syl_onset, nucleus, _ = sylls[-1]
            sylls[-1] = (syl_onset, nucleus, pho)
        else:  # onset consonant (no clusters in Japanese)
            if onset:
                raise UnconvertibleError(
                    f"consonant cluster {onset}{pho} in {phonemes}"
                )
            onset = pho
    if onset:
        raise UnconvertibleError(f"dangling onset {onset!r} in {phonemes}")

    out: list[str] = []
    for syl_onset, nucleus, coda in sylls:
        key = (syl_onset, nucleus.rstrip(":"))
        if key not in _MORA2KANA:
            raise UnconvertibleError(f"no kana for {key} in {phonemes}")
        out.append(_MORA2KANA[key])
        if nucleus.endswith(":"):
            out.append("ー")
        out.append(_CODA_KANA[coda])
    return "".join(out)


def yomigana(katakana: str) -> str:
    """Google TTS YOMIGANA string. `^` starts the pitch phrase; no `!` = flat (v1, no accent)."""
    return "^" + katakana
