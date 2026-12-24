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

## Train the English and lemma-tag language models

This experiment uses one 11.5M-parameter GPT-2-style architecture, initialized
from random weights separately for each condition with the same seed. Both use
the cached `roneneldan/TinyStories-1M` tokenizer at revision
`77f1b168e219585646439073245fe87e56b3023e`. The seven grammar tags are added as
atomic special tokens in both conditions. No pretrained weights are loaded.

The training script reads the original Arrow cache and the existing tagged JSONL
shards. It checks the split counts, shard ranges, and the IDs it reads. It uses
the same seeded shard order, story IDs, and batch sizes for both conditions.
Every story contributes all of its tokens. Longer stories use additional
512-token windows with one token of overlap to predict the first target in each
new window. The two conditions use the same padded tensor shapes and optimizer
steps. The number of real target tokens can differ. The default is eight
stories per optimizer step, BF16 on CUDA, and AdamW with 100 steps of linear
warmup to a learning rate of `3e-4`.

### Environment

The tested Windows setup used Python 3.14, PyTorch `2.9.1+cu128`, and an RTX
5060 Ti. In PowerShell, set `$basePython` to your Python executable. This
example uses the path on the project machine.

```powershell
$basePython = "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe"
& $basePython -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-training.txt
& $python -m pip install 'torch==2.9.1+cu128' --index-url https://download.pytorch.org/whl/cu128
& $python -m spacy download en_core_web_sm
& $python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Use the same Hugging Face cache location that was used for conversion. If
automatic discovery finds zero or multiple Arrow caches, pass `--source-cache`
with the directory containing the original TinyStories `dataset_info.json`.
Training and evaluation only read local data and tokenizer files.

### Benchmark, train, and resume

A 40-step benchmark trains on 320 matched stories per condition. The per-run
`last_train.json` records throughput, peak PyTorch VRAM, and an extrapolation to
20,000 steps and one pass. The extrapolation excludes checkpoint and evaluation
time and can vary with story lengths across shards.

```powershell
& $python train_tinystories.py train --condition english --run benchmark-english --steps 40
& $python train_tinystories.py train --condition tagged --run benchmark-tagged --steps 40
```

For the first comparison, use fresh run names and 20,000 steps per condition
(160,000 matched training stories). A pass over the full split takes 264,965
steps at the default batch size. Run the conditions sequentially on one GPU.

```powershell
& $python train_tinystories.py train --condition english --run english-seed42 --steps 20000
& $python train_tinystories.py train --condition tagged --run tagged-seed42 --steps 20000
```

To resume, repeat the command with `--resume`. The value of `--steps` is the
target step count for the whole run. Keep the original condition, seed,
context, learning rate, and source cache. The script loads `latest.pt`
and continues from the saved story count. It uses the saved batch size unless
you supply a new `--batch-size`. Use `--full-pass` instead of `--steps` to finish
all remaining stories, including after a batch-size change. On CUDA, you can use
`--vram-limit-gib` to cap PyTorch's allocator and leave room for other processes.
The cap carries over when you resume. Changing batch size changes how many
optimizer updates the model gets for the remaining stories. The script overwrites the
checkpoint atomically every 500 steps and at the end by default. Work after
the last checkpoint is replayed. Use one process per run name. Checkpoints,
benchmark summaries, and evaluation reports live in the Git-ignored `runs/`
directory. The source data and conversion files remain under the existing
Git ignore rules.

### Evaluate and compare

```powershell
& $python train_tinystories.py evaluate --run english-seed42
& $python train_tinystories.py evaluate --run tagged-seed42
```

These commands score all 21,990 validation stories. For a smoke test, select
the benchmark run names and add `--eval-stories 80` to both. The per-run
`evaluation.json` reports average loss in nats per target token, perplexity,
and bits per original source character. The last metric divides the total
negative log-likelihood in bits by the number of Unicode characters in the
matched original English stories. All metrics include one end-of-story target
per story. Use bits per source character for the main cross-condition
comparison, since perplexity is per token and token counts can differ.

Each report saves samples from the same four plain-English prompts, sampling
settings, and seed. The tagged pipeline encodes the prompt with `EnglishConverter`,
generates a continuation in the tagged representation, and runs `EnglishDecoder`
on the combined text. The report saves the original prompt, the exact input
given to the model, and the raw and decoded output. It counts decoder successes
and valid tags emitted by the model. A tag is valid if the decoder can attach
it to a lemma and expand it. Bare or malformed angle brackets make a sample fail
the decode check. These checks measure structural validity. They do not score
whether the inflection fits its surrounding sentence.

To prompt the trained tagged model from the terminal, run:

```powershell
& $python main.py --prompt 'The children walked to the park and saw' --new-tokens 160
```

This prints the decoded story. Add `--debug` to see the encoded prompt and raw
model output. If the decoder rejects a tag, the CLI prints the error and the
raw output. The default checkpoint is `runs/tagged-seed42/latest.pt`. Use
`--run` to select a different run or `--device cpu` to generate on the CPU.

The `generate` command also saves a JSON report without rerunning validation.

```powershell
& $python train_tinystories.py generate --run tagged-seed42 --prompt 'The children walked to the park and saw' --new-tokens 160
```

### Resume the tagged model on Modal

`modal_tinystories.py` continues the step-20,000 tagged checkpoint on an H100.
It stages the tagged shards, the exact cached public English data and tokenizer,
and the starting checkpoint in the private `tinystories-tagged-private` Volume
in the `main` environment. The remote run writes separate checkpoints under
`tagged-modal-full`. Use this workflow only when cloud storage of the tagged
data is authorized and the Modal workspace has a payment method and enough
available credit or budget for the GPU run.

```powershell
$env:MODAL_CONFIG_PATH = Join-Path (Get-Location).Path 'runs\modal-auth.toml'
$env:PYTHONUTF8 = '1'
& $python -m pip install modal==1.7.1
& $python -m modal token new --expires-in 24h
& $python modal_tinystories.py upload
& $python -m modal run --env main --detach modal_tinystories.py --steps 20500
& $python -m modal run --env main --detach modal_tinystories.py --steps 264965 --evaluate
& $python modal_tinystories.py download
```

The second run resumes from the short benchmark checkpoint and evaluates the
full validation split after completing the training pass. Download once the
run finishes. To prompt the downloaded model, use
`main.py --run tagged-modal-full --prompt 'The children walked to the park and saw'`.
