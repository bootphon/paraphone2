# paraphone2

Build word / non-word benchmarks (wuggy / swuggy) from a text corpus, optionally down to
synthesised audio.

Given a corpus and a language pack, paraphone tokenises the text, phonemises and syllabifies the
words, generates fake words with [wuggy](https://github.com/WuggyCode/wuggy), filters them to a
usable set, and (if you want) synthesises audio with Google TTS. Everything for one project lives
in a *workspace* directory.

## Requirements

- Python ≥ 3.12
- [uv](https://docs.astral.sh/uv/)
- A language pack — dictionaries, foldings, vowel/onset inventories, POS, etc. are **not**
  bundled here. They're built separately (some sources like CELEX are licensed) and live in
  `paraphone_languages`. English and French packs exist.

## Install

```sh
git clone <repo> && cd paraphone
uv sync
uv run paraphone --help
```

## Usage

Commands take the workspace path first, then the step. A typical English run:

```sh
WS=workspaces/my_en

uv run paraphone $WS init -l en
uv run paraphone $WS import language /path/to/paraphone_languages/en

# Datasets are named. corpus = a folder of text; jsonl = {fileid, transcript} lines;
# words = a precomputed word+count csv. Compressed files (.zst/.gz/.bz2/.xz) are read as-is.
uv run paraphone $WS import jsonl train /path/to/train.jsonl.zst

uv run paraphone $WS tokenize
uv run paraphone $WS phonemize            # add --fallback to phonemise dict-misses with espeak
uv run paraphone $WS syllabify --phonetic

uv run paraphone $WS wuggy --phonetic -n 20   # about 30 fake words per real word
```

### Filtering

There are two filtering stages. Trim the **word list before generation**:

```sh
uv run paraphone $WS filter words phonetic init
uv run paraphone $WS filter words phonetic length -n 3
uv run paraphone $WS filter words phonetic pos               # needs pos.allowed in config.yml
uv run paraphone $WS filter words phonetic frequency --drop-lowest 0.1
```

and the **generated pairs after**:

```sh
uv run paraphone $WS filter candidates phonetic init
uv run paraphone $WS filter candidates phonetic equals
uv run paraphone $WS filter candidates phonetic levenshtein --threshold 2
uv run paraphone $WS filter candidates phonetic ngram -n 5     # the 5 closest in ngram statistics
# others: random, random-pairs, homophones, wuggy-homophones, remove-duplicates, min-candidates
```

For a word/non-word benchmark, `ngram` isn't enough: the real word is still more probable than its
fakes in most pairs, so ngram statistics alone can tell them apart. Instead:

```sh
uv run paraphone $WS filter candidates phonetic score            # add length, frequency, ngram scores
uv run paraphone $WS filter candidates phonetic balance -n 1     # fakes per word, 50% on each score
uv run paraphone $WS filter candidates phonetic subsample -n 15000 \
    --group-by length frequency:1,5,20 --balance type_bigram type_trigram
uv run paraphone $WS filter candidates phonetic split dev=3000 test=12000 \
    --group-by length frequency:1,5,20 --balance type_bigram type_trigram
```

`subsample` keeps whole words, with all their fakes. It works with any column of the candidates:
`--group-by` keeps the share of each group, `--balance`, `--lowest` or `--highest` choose the words
(at random without them). `split` adds a `split` column, with the same groups and balance in each.

Before synthesis, use `--tts` with `wuggy-homophones`, `homophones` and `balance`: forms that Google
would say the same way then count as the same form.

Each filter reads the previous step and writes the next (`words_N_*.csv` / `candidates_N_*.csv`),
logging how many it kept. Downstream reads the last step, or pick one with `--step N`.

### Synthesis (optional)

Needs Google Cloud TTS credentials:

```sh
uv run paraphone $WS import tts-credentials /path/to/creds.json
uv run paraphone $WS synth test     # a handful of samples, to check the voices render
uv run paraphone $WS synth words    # everything (asks for confirmation with a cost estimate)
# or each split with its own voices:
uv run paraphone $WS synth words -m chirp3 --split dev --voices Aoede Kore Charon Puck
```

## The pipeline

```
init → import → tokenize → phonemize → syllabify → wuggy → filter (words, candidates) → synth
```

A couple of things worth knowing:

- **phonetic vs orthographic** — `syllabify` / `wuggy` / `filter` take `--phonetic` (default) or
  `--orthographic`, depending on what the language pack provides.
- **dict-only** — `phonemize` and `syllabify` drop words the dictionary doesn't cover by default;
  pass `--fallback` to use espeak / the algorithmic syllabifier instead. Both report how many
  words were dropped (use `-v` to see which).

## Plugins

Project-specific one-offs stay out of this repo and are installed separately; they register
themselves when present:

- `paraphone_childlex` — CDI reference import + frequency-match annealing.
- `paraphone_inftrain` — InfTrain families.

To add your own, expose a command under one of the `paraphone.extras`, `paraphone.import`, or
`paraphone.filter.*` entry-point groups.

## Workspace layout

```
<workspace>/
  config.yml
  imported/    datasets/  language_pack/  credentials/
  generated/   tokenized/ phonemized/ syllabified/ wuggy/ candidates/
               filtered_words/ filtered_candidates/ synth/
  logs/  stats/
```
