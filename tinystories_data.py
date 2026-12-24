"""Read matched TinyStories rows locally and tokenize the two representations."""

from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path
import random
import re

from datasets import Dataset, concatenate_datasets
from datasets.config import HF_DATASETS_CACHE
from transformers import AddedToken, AutoTokenizer

from config import TAG_LABELS


ROOT = Path(__file__).resolve().parent
TAGGED_ROOT = ROOT / "data" / "tinystories_tagged"
DATASET_ID = "roneneldan/TinyStories"
ROWS = {"train": 2_119_719, "validation": 21_990}
TOKENIZER_ID = "roneneldan/TinyStories-1M"
TOKENIZER_REVISION = "77f1b168e219585646439073245fe87e56b3023e"
TAGS = tuple(TAG_LABELS.values())
SHARD_NAME = re.compile(r"part-(\d{9})-(\d+)\.jsonl")


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_ID, revision=TOKENIZER_REVISION, local_files_only=True, use_fast=True
    )
    tokenizer.add_special_tokens({
        "additional_special_tokens": [
            AddedToken(tag, special=True, normalized=False) for tag in TAGS
        ]
    })
    for tag in TAGS:
        tag_id = tokenizer.convert_tokens_to_ids(tag)
        example = f"word {tag}."
        ids = tokenizer.encode(example, add_special_tokens=False)
        if (
            tokenizer.encode(tag, add_special_tokens=False) != [tag_id]
            or ids.count(tag_id) != 1
            or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != example
        ):
            raise RuntimeError(f"Tokenizer did not preserve atomic tag {tag}")
    return tokenizer


def find_source_cache(path: Path | None) -> Path:
    if path is not None:
        candidates = [path.resolve()]
    else:
        dataset_cache = Path(HF_DATASETS_CACHE) / "roneneldan___tiny_stories"
        candidates = [info.parent for info in dataset_cache.glob("*/*/*/dataset_info.json")]
    candidates = [path for path in candidates if (path / "dataset_info.json").is_file()]
    if len(candidates) != 1:
        raise ValueError("Select the TinyStories Arrow cache with --source-cache (the directory containing dataset_info.json).")
    return candidates[0]


@dataclass(frozen=True)
class Shard:
    file: Path
    start: int
    count: int


class TinyStories:
    def __init__(self, source_cache: Path, split: str):
        arrow_files = sorted(source_cache.glob(f"tiny_stories-{split}*.arrow"))
        if not arrow_files:
            raise FileNotFoundError(f"No {split} Arrow files in {source_cache}")
        self.source = concatenate_datasets([Dataset.from_file(str(file)) for file in arrow_files])
        directory = TAGGED_ROOT / split
        marker = json.loads((directory / "_SUCCESS.json").read_text(encoding="utf-8"))
        if marker != {"dataset": DATASET_ID, "rows": ROWS[split]} or len(self.source) != ROWS[split]:
            raise ValueError(f"Unexpected row count or dataset in the {split} split")

        self.shards = []
        expected_start = 0
        for file in sorted(directory.glob("part-*.jsonl")):
            match = SHARD_NAME.fullmatch(file.name)
            if match is None:
                raise ValueError(f"Invalid shard filename: {file.name}")
            start, count = map(int, match.groups())
            if start != expected_start or count < 1:
                raise ValueError(f"Unexpected shard range: {file.name}")
            self.shards.append(Shard(file, start, count))
            expected_start += count
        if expected_start != len(self.source):
            raise ValueError(f"Tagged shard ranges do not cover the {split} split")

    def paired_rows(self, *, offset: int = 0, shuffle_seed: int | None = None):
        shards = self.shards.copy()
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(shards)
        for shard in shards:
            if offset >= shard.count:
                offset -= shard.count
                continue
            with shard.file.open(encoding="utf-8") as source:
                row_id = shard.start + offset
                for line in islice(source, offset, None):
                    row = json.loads(line)
                    if row_id >= shard.start + shard.count or row["id"] != row_id:
                        raise ValueError(f"Unexpected row ID in {shard.file.name}, expected {row_id}")
                    yield self.source[row_id]["text"], row["text"]
                    row_id += 1
                if row_id != shard.start + shard.count:
                    raise ValueError(f"Incomplete shard: {shard.file.name}")
            offset = 0


def story_windows(stories, tokenizer, context: int):
    # The BOS is an input and the EOS is a target. Each later window carries
    # one previous token so that every target is scored exactly once.
    encoded = tokenizer(list(stories), add_special_tokens=False, verbose=False)["input_ids"]
    windows = []
    for token_ids in encoded:
        story = [tokenizer.bos_token_id, *token_ids, tokenizer.eos_token_id]
        windows.extend(story[start : start + context + 1] for start in range(0, len(story) - 1, context))
    return windows
