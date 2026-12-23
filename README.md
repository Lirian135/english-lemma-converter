# English lemma converter

Converts English words and sentences to lemmas followed by grammatical tags.
Sentence analysis uses spaCy; LemmInflect provides a lemmatization fallback.
Optional SymSpell correction applies to lowercase words with a clear suggestion,
including words in sentences. Capitalized words are skipped to avoid changing
proper names.

## Installation

From this directory, install the Python packages and spaCy model:

```powershell
py -m pip install -r requirements.txt
py -m spacy download en_core_web_sm
```

Run the interactive terminal:

```powershell
py main.py
```

Optional spelling correction and diagnostic output:

```powershell
py main.py --spellcheck --debug
```

Decode lemma-and-tag text back to inflected English:

```powershell
py main.py --decode
```

Unknown tags and tags that conflict with the lemma's grammatical role raise
`ValueError` instead of producing an invalid inflection. The converter keeps
pronouns, hyphenated compounds, and forms without a verified inverse unchanged
so conversion followed by decoding can preserve the original text.

The maximum spelling edit distance defaults to 1 and can be set with
`--max-edit-distance`. Run the unit tests with:

```powershell
py -m unittest tests
```

Grammatical tags and their mappings can be adjusted in `config.py`.

## Convert TinyStories

Convert both TinyStories splits into lemma-tag JSONL shards:

```powershell
py convert_tinystories.py --workers 4
```

The first run downloads and caches the dataset locally. Output is written under
`data/tinystories_tagged/train` and `data/tinystories_tagged/validation` in
10,000-story shards. Each JSONL row contains an `id` and converted `text`.
Completed shards are saved atomically, so rerunning the command resumes after
the last completed shard; an interrupted shard is redone. The default process
priority is below normal to leave more CPU time for other applications.

For a small test run, use `--limit 10` and a separate `--output-dir`.
