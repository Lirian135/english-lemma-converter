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

The maximum spelling edit distance defaults to 1 and can be set with
`--max-edit-distance`. Run the unit tests with:

```powershell
py -m unittest tests
```

Grammatical tags and their mappings can be adjusted in `config.py`.
