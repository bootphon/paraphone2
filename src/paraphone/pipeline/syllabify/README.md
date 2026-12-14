# Syllabification

The `syllabify` stage adds syllable boundaries to words. It has two independent modes, selected by a flag:

```bash
paraphone <ws> syllabify --phonetic      # on phonemic forms   (default)
paraphone <ws> syllabify --orthographic  # on spelled forms
```

Boundaries are written with `-` in both outputs.

---

## Phonetic — Maximal Onset Principle

Input: the phonemized words (`generated/phonemized/all.csv`).
Output: `generated/syllabified/phonetic.csv` (`word`, `phonetic`, `syllabic`).

**Inputs from the language pack** (per language):
- **vowels** — `imported/dictionaries/vowels.txt`, the set of vowel phonemes (syllable nuclei).
- **onsets** — `imported/dictionaries/<dict>/onsets.txt` (lexique for fr, celex for en): the list of
  consonant clusters that may legally *begin* a syllable, pre-computed from that dictionary.

**Algorithm.** The phoneme string is scanned **right-to-left**. Each vowel opens a new syllable
nucleus; the algorithm then greedily pulls the immediately preceding consonants into that syllable's
**onset**, one at a time, for as long as the growing cluster is still a member of the legal-onsets set.
Consonants that can't legally join the onset stay as the **coda** of the previous syllable. This is the
*maximal onset principle*: give the following syllable as large an onset as the language allows, rather
than leaving the consonants on the preceding coda.

**Errors** (the word is dropped and counted in `stats/syllabify_phonetic.yaml`):
- `NoVowelError` — the form has no vowel (nothing to build a syllable around).
- `UnknownSymbolError` — a phone appears that is in neither the vowels nor the onsets inventory.
- `NoOnsetError` — reconstruction failed (an onset couldn't be placed).

*Credit: Phillips & Pearl (2013), adapted by Cristia (2015), ported into `wordseg` by Bernard (2017).
The engine lives in `separator.py` + `syllabification.py`.*

---

## Orthographic — dictionary lookup, then Sonority Sequencing

Input: the tokenized word list (`generated/tokenized/all.csv`).
Output: `generated/syllabified/orthographic.csv` (`word`, `syllabic`).

Works on the **spelling** of each word, in two tiers:

1. **Dictionary lookup (authoritative).** If an orthographic dictionary is installed
   (`imported/dictionaries/orthographic/celex.txt`, columns `OF` → `Syl`) and the word is in it, its
   precomputed syllabification is used directly.
2. **Fallback — nltk `SyllableTokenizer`.** For any word not in a dictionary, nltk's tokenizer applies
   the **Sonority Sequencing Principle** (with the Legality Principle): it assigns each character a
   sonority value and places syllable boundaries at the sonority *minima* (the troughs between sonority
   peaks), tuned by language.
