"""Resume the tagged TinyStories run on a private Modal Volume."""

import argparse
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import time

import modal


LOCAL = Path(__file__).resolve().parent
PROJECT = PurePosixPath("/opt/tinystories")
STORAGE = PurePosixPath("/tinystories")
VOLUME_NAME = "tinystories-tagged-private"
RUN_NAME = "tagged-modal-full"
INITIAL_STEP = 20_000
FULL_STEPS = 264_965
GPU = "H100!"

app = modal.App("tinystories-tagged-training")
volume = modal.Volume.from_name(VOLUME_NAME, environment_name="main", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.14")
    .pip_install("torch==2.9.1+cu128", index_url="https://download.pytorch.org/whl/cu128")
    .add_local_file(LOCAL / "requirements.txt", "/tmp/requirements.txt", copy=True)
    .add_local_file(LOCAL / "requirements-training.txt", "/tmp/requirements-training.txt", copy=True)
    .run_commands(
        "python -m pip install -r /tmp/requirements-training.txt",
        "python -m spacy download en_core_web_sm",
    )
    .env({"HF_HUB_CACHE": str(STORAGE / "hub"), "HF_HUB_OFFLINE": "1"})
)
for filename in ("config.py", "converter.py", "spellchecker.py", "tinystories_data.py", "train_tinystories.py"):
    image = image.add_local_file(LOCAL / filename, str(PROJECT / filename))


def save_relocated_checkpoint(checkpoint, target: Path, source_cache: Path):
    import torch

    checkpoint["settings"]["source_cache"] = str(source_cache)
    temporary = target.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(target)


@app.function(image=image, gpu=GPU, cpu=6, memory=8192, timeout=3 * 3600, volumes={str(STORAGE): volume})
def train_remote(steps: int, evaluate: bool, deadline: float | None = None):
    if deadline is not None and deadline - time() <= 15:
        print("The time cap expired before training could start.", flush=True)
        return

    import torch

    project = Path(PROJECT)
    storage = Path(STORAGE)
    source_cache = storage / "source"
    for directory in ("data", "runs"):
        link = project / directory
        if not link.is_symlink():
            link.symlink_to(storage / directory, target_is_directory=True)

    run = storage / "runs" / RUN_NAME
    run.mkdir(parents=True, exist_ok=True)
    latest = run / "latest.pt"
    if latest.is_file():
        step = torch.load(latest, map_location="cpu", weights_only=True)["step"]
    else:
        checkpoint = torch.load(storage / "start.pt", map_location="cpu", weights_only=True)
        step = checkpoint["step"]
        if step != INITIAL_STEP or checkpoint["settings"]["condition"] != "tagged":
            raise ValueError("Expected the tagged checkpoint at step 20,000")
        save_relocated_checkpoint(checkpoint, latest, source_cache)
        del checkpoint
        volume.commit()

    command = [sys.executable, "-u", str(project / "train_tinystories.py")]
    try:
        if step < steps:
            subprocess.run([
                *command, "train", "--condition", "tagged", "--run", RUN_NAME, "--resume",
                "--source-cache", str(source_cache), "--steps", str(steps), "--log-every", "500",
            ], check=True, timeout=None if deadline is None else max(0, deadline - time() - 15))
        if evaluate:
            subprocess.run([
                *command, "evaluate", "--run", RUN_NAME, "--samples-per-prompt", "4", "--new-tokens", "192",
            ], check=True, timeout=None if deadline is None else max(0, deadline - time() - 15))
    except subprocess.TimeoutExpired:
        step = torch.load(latest, map_location="cpu", weights_only=True)["step"]
        print(f"Reached the time cap. Latest saved checkpoint: step {step:,}.", flush=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(steps: int = 20_500, evaluate: bool = False, time_limit: int = 0):
    if not INITIAL_STEP < steps <= FULL_STEPS:
        raise ValueError(f"Steps must be between {INITIAL_STEP + 1:,} and {FULL_STEPS:,}")
    if time_limit and not 30 <= time_limit <= 3 * 3600:
        raise ValueError("--time-limit must be between 30 and 10800 seconds; 0 uses the default")
    if time_limit:
        trial = train_remote.with_options(timeout=time_limit, volumes={str(STORAGE): volume})
        trial.spawn(steps, evaluate, time() + time_limit).get()
    else:
        train_remote.spawn(steps, evaluate).get()


def upload_inputs():
    import torch
    from huggingface_hub import try_to_load_from_cache
    from tinystories_data import SHARD_NAME, TOKENIZER_ID, TOKENIZER_REVISION

    initial = LOCAL / "runs" / "tagged-seed42" / "latest.pt"
    checkpoint = torch.load(initial, map_location="cpu", weights_only=True)
    if checkpoint["step"] != INITIAL_STEP or checkpoint["settings"]["condition"] != "tagged":
        raise ValueError("Expected the tagged checkpoint at step 20,000")
    source_cache = Path(checkpoint["settings"]["source_cache"])
    inputs = [(initial, "start.pt"), (source_cache / "dataset_info.json", "source/dataset_info.json")]
    inputs += [(file, f"source/{file.name}") for file in sorted(source_cache.glob("tiny_stories-*.arrow"))]

    for split in ("train", "validation"):
        directory = LOCAL / "data" / "tinystories_tagged" / split
        destination = f"data/tinystories_tagged/{split}"
        inputs.append((directory / "_SUCCESS.json", f"{destination}/_SUCCESS.json"))
        inputs += [
            (file, f"{destination}/{file.name}") for file in sorted(directory.glob("part-*.jsonl"))
            if SHARD_NAME.fullmatch(file.name)
        ]

    repo = f"hub/models--{TOKENIZER_ID.replace('/', '--')}/snapshots/{TOKENIZER_REVISION}"
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json"):
        cached = try_to_load_from_cache(TOKENIZER_ID, name, revision=TOKENIZER_REVISION)
        if not isinstance(cached, str):
            raise FileNotFoundError(f"Missing cached tokenizer file {name}")
        inputs.append((Path(cached), f"{repo}/{name}"))

    size = sum(file.stat().st_size for file, _ in inputs)
    print(f"Uploading {len(inputs)} files ({size / 10**9:.2f} GB) to {VOLUME_NAME}", flush=True)
    with volume.batch_upload() as batch:
        for file, remote in inputs:
            batch.put_file(file, f"/{remote}")


def download_results():
    import torch

    initial = LOCAL / "runs" / "tagged-seed42" / "latest.pt"
    settings = torch.load(initial, map_location="cpu", weights_only=True)["settings"]
    source_cache = Path(settings["source_cache"])
    destination = LOCAL / "runs" / RUN_NAME
    destination.mkdir(parents=True, exist_ok=True)
    remote = f"/runs/{RUN_NAME}"
    downloaded = destination / "modal-checkpoint.pt"
    try:
        with downloaded.open("wb") as output:
            for chunk in volume.read_file(f"{remote}/latest.pt"):
                output.write(chunk)
        checkpoint = torch.load(downloaded, map_location="cpu", weights_only=True)
        if checkpoint["step"] != FULL_STEPS:
            raise ValueError(f"Full run is still incomplete at step {checkpoint['step']:,}")
        save_relocated_checkpoint(checkpoint, destination / "latest.pt", source_cache)
    finally:
        downloaded.unlink(missing_ok=True)

    for filename in ("evaluation.json", "last_train.json"):
        temporary = destination / f"{filename}.tmp"
        with temporary.open("wb") as output:
            for chunk in volume.read_file(f"{remote}/{filename}"):
                output.write(chunk)
        temporary.replace(destination / filename)
    print(f"Saved the full checkpoint and evaluation to {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("upload", "download"))
    if parser.parse_args().action == "upload":
        upload_inputs()
    else:
        download_results()
