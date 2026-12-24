"""Train and evaluate the matched TinyStories language models locally."""

import argparse
from collections import Counter
from itertools import batched, islice
import json
import math
from pathlib import Path
import re
from time import perf_counter

import torch
import torch.nn.functional as F
from filelock import FileLock
from transformers import GPT2Config, GPT2LMHeadModel

from tinystories_data import (
    ROOT, ROWS, TAGS, TOKENIZER_ID, TOKENIZER_REVISION, TinyStories,
    find_source_cache, load_tokenizer, story_windows,
)


PRESET_STEPS = 20_000
FORMAT_VERSION = 1
IGNORE = -100
PROMPTS = (
    "The children walked to the park and saw",
    "One day, Lily opened a box and found",
    '"Can I go outside?" asked Sam.',
    "Two little birds were sitting in a tree.",
)


def new_model(tokenizer, context: int):
    # Constructing from config initializes all weights randomly.
    return GPT2LMHeadModel(GPT2Config(
        vocab_size=len(tokenizer), n_positions=context, n_embd=192, n_layer=4,
        n_head=3, bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
    ))


def padded_batch(windows, rows: int, width: int, eos: int, device):
    inputs = torch.full((rows, width), eos, dtype=torch.long)
    targets = torch.full((rows, width), IGNORE, dtype=torch.long)
    for index, window in enumerate(windows):
        ids = torch.tensor(window, dtype=torch.long)
        inputs[index, :len(ids) - 1] = ids[:-1]
        targets[index, :len(ids) - 1] = ids[1:]
    return inputs.to(device), targets.to(device)


def loss_sum(model, inputs, targets):
    with torch.autocast(inputs.device.type, dtype=torch.bfloat16, enabled=inputs.is_cuda):
        logits = model(input_ids=inputs, use_cache=False).logits
        return F.cross_entropy(logits.flatten(end_dim=1), targets.flatten(), reduction="sum")


def train_step(model, optimizer, tokenizer, examples, settings: dict, step: int, device):
    context = settings["context"]
    batch_size = settings["batch_size"]
    plain, tagged = zip(*examples)
    english_windows = story_windows(plain, tokenizer, context)
    tagged_windows = story_windows(tagged, tokenizer, context)
    windows = english_windows if settings["condition"] == "english" else tagged_windows
    token_count = sum(len(window) - 1 for window in windows)
    optimizer.param_groups[0]["lr"] = settings["learning_rate"] * min(1.0, step / 100)
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device)
    for start in range(0, max(len(english_windows), len(tagged_windows)), batch_size):
        stop = start + batch_size
        longest = max(map(len, english_windows[start:stop] + tagged_windows[start:stop])) - 1
        width = min(context, math.ceil(longest / 32) * 32)
        # Both conditions execute the same padded shapes, including continuations
        # of long stories. Padding contributes neither targets nor loss.
        inputs, targets = padded_batch(windows[start:stop], batch_size, width, tokenizer.eos_token_id, device)
        loss = loss_sum(model, inputs, targets)
        (loss / token_count).backward()
        total_loss += loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return total_loss, token_count


def write_report(path: Path, report: dict):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path: Path, model, optimizer, settings: dict, step: int, stories_seen: int, vram_limit_gib):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "settings": settings, "step": step, "stories_seen": stories_seen, "vram_limit_gib": vram_limit_gib,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, temporary)
    temporary.replace(path)


def train(args, run: Path, tokenizer, device):
    source_cache = find_source_cache(args.source_cache)
    checkpoint_path = run / "latest.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True) if args.resume else None
    previous_batch_size = checkpoint["settings"]["batch_size"] if checkpoint else 8
    batch_size = args.batch_size if args.batch_size is not None else previous_batch_size
    previous_vram_limit = checkpoint.get("vram_limit_gib") if checkpoint else None
    vram_limit_gib = args.vram_limit_gib if args.vram_limit_gib is not None else previous_vram_limit
    settings = {
        "version": FORMAT_VERSION, "condition": args.condition, "seed": args.seed,
        "batch_size": batch_size, "context": args.context, "learning_rate": args.learning_rate,
        "source_cache": str(source_cache), "tokenizer": TOKENIZER_ID, "revision": TOKENIZER_REVISION,
        "vocab_size": len(tokenizer), "tag_ids": tokenizer.convert_tokens_to_ids(list(TAGS)),
    }
    total_stories = ROWS["train"]
    completed = 0
    stories_seen = 0
    if checkpoint:
        if settings != {**checkpoint["settings"], "batch_size": batch_size}:
            raise ValueError("Resume requires the same condition, seed, context, learning rate, data and tokenizer.")
        completed = checkpoint["step"]
        # Older checkpoints used a fixed batch size for the entire run.
        stories_seen = checkpoint.get("stories_seen", min(total_stories, completed * previous_batch_size))
    max_steps = completed + math.ceil((total_stories - stories_seen) / batch_size)
    target_steps = max_steps if args.full_pass else args.steps
    if target_steps > max_steps:
        raise ValueError(f"One pass ends at step {max_steps:,} with this batch size")
    if target_steps <= completed:
        raise ValueError(f"Training already reached step {completed:,}; no new steps requested.")
    if vram_limit_gib is not None and device.type == "cuda":
        limit = int(vram_limit_gib * 2**30)
        capacity = torch.cuda.get_device_properties(device).total_memory
        if limit > capacity:
            raise ValueError("--vram-limit-gib must fit within the GPU's memory capacity")
        index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(limit / capacity, index)

    torch.manual_seed(args.seed)
    model = new_model(tokenizer, args.context).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.1, fused=device.type == "cuda")
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        del checkpoint

    dataset = TinyStories(source_cache, "train")
    rows = dataset.paired_rows(offset=stories_seen, shuffle_seed=args.seed)
    batches = batched(rows, batch_size)
    if not args.resume:
        run.mkdir(parents=True)
    if not args.resume or batch_size != previous_batch_size or vram_limit_gib != previous_vram_limit:
        save_checkpoint(checkpoint_path, model, optimizer, settings, completed, stories_seen, vram_limit_gib)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"{args.condition}: {parameters:,} parameters on {device}; "
        f"batch size {batch_size}; {stories_seen:,}/{total_stories:,} stories already seen; "
        f"steps {completed + 1:,} to {target_steps:,}", flush=True,
    )

    total_seconds = 0.0
    timed_steps = 0
    timed_stories = 0
    measured_loss = 0.0
    measured_tokens = 0
    warmup_steps = min(5, (target_steps - completed) // 2)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(completed + 1, target_steps + 1):
        start = perf_counter()
        examples = next(batches)
        loss, token_count = train_step(model, optimizer, tokenizer, examples, settings, step, device)
        loss_value = loss.item()
        stories_seen += len(examples)
        if step > completed + warmup_steps:
            total_seconds += perf_counter() - start
            timed_steps += 1
            timed_stories += len(examples)
            measured_loss += loss_value
            measured_tokens += token_count
        if step % args.save_every == 0 or step == target_steps:
            save_checkpoint(checkpoint_path, model, optimizer, settings, step, stories_seen, vram_limit_gib)
        if step % args.log_every == 0 or step == target_steps:
            rate = f"; {timed_stories / total_seconds:.1f} stories/s" if total_seconds else ""
            print(
                f"step {step:,}: {stories_seen:,}/{total_stories:,} stories; "
                f"batch loss {loss_value / token_count:.4f}{rate}", flush=True,
            )

    seconds_per_step = total_seconds / timed_steps
    report = {
        "condition": args.condition, "device": str(device), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "batch_size": batch_size, "context": args.context,
        "parameters": parameters, "seed": args.seed, "vram_limit_gib": vram_limit_gib,
        "completed_steps": target_steps, "stories_seen": stories_seen, "warmup_steps_excluded": warmup_steps,
        "timed_steps": timed_steps, "seconds_per_step": seconds_per_step,
        "stories_per_second": timed_stories / total_seconds,
        "target_tokens_per_second": measured_tokens / total_seconds,
        "mean_training_loss": measured_loss / measured_tokens,
        "estimated_hours_20000_steps": seconds_per_step * PRESET_STEPS / 3600,
        "estimated_hours_one_pass": total_seconds / timed_stories * total_stories / 3600,
    }
    if device.type == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
        report["peak_pytorch_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        report["peak_pytorch_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    write_report(run / "last_train.json", report)
    print(json.dumps(report, indent=2), flush=True)


def validate(model, tokenizer, settings, device, limit):
    dataset = TinyStories(Path(settings["source_cache"]), "validation")
    selection = islice(dataset.paired_rows(), limit)
    context = settings["context"]
    batch_size = settings["batch_size"]
    total_loss = 0.0
    total_tokens = 0
    source_chars = 0
    story_count = 0
    for examples in batched(selection, batch_size):
        plain, tagged = zip(*examples)
        source_chars += sum(map(len, plain))
        story_count += len(examples)
        text = plain if settings["condition"] == "english" else tagged
        for windows in batched(story_windows(text, tokenizer, context), batch_size):
            width = max(map(len, windows)) - 1
            inputs, targets = padded_batch(windows, len(windows), width, tokenizer.eos_token_id, device)
            total_loss += loss_sum(model, inputs, targets).item()
            total_tokens += sum(len(window) - 1 for window in windows)
    loss = total_loss / total_tokens
    return {
        "stories": story_count, "original_characters": source_chars,
        "target_tokens_including_eos": total_tokens, "loss_nats_per_token": loss,
        "perplexity": math.exp(loss), "bits_per_original_character": total_loss / (math.log(2) * source_chars),
    }


def check_generation(text: str, prompt_length: int = 0):
    from converter import EnglishDecoder

    tag_pattern = re.compile(r"<[^<>\r\n]+>")
    tags = [match.group() for match in tag_pattern.finditer(text) if match.end() > prompt_length]
    accepted = []
    for match in EnglishDecoder._TAG_PATTERN.finditer(text):
        if match.end() <= prompt_length:
            continue
        try:
            decoded = EnglishDecoder.decode(match.group())
        except ValueError:
            continue
        if "<" not in decoded and ">" not in decoded:
            accepted.extend(
                tag.group() for tag in tag_pattern.finditer(text, *match.span("tags"))
                if tag.end() > prompt_length
            )
    error = None
    try:
        decoded = EnglishDecoder.decode(text)
    except ValueError as failure:
        decoded = None
        error = str(failure)
    if decoded is not None and ("<" in decoded or ">" in decoded):
        error = "Some angle-bracket text was left unexpanded."
    return {
        "decoded": decoded if error is None else None, "decode_success": error is None,
        "decode_error": error, "recognized_tags": sum(tag in TAGS for tag in tags),
        "tag_candidates": len(tags), "valid_tags": len(accepted),
        "valid_by_tag": dict(Counter(accepted)),
    }


def sample(model, tokenizer, settings, device, count, new_tokens, prompts=PROMPTS):
    from converter import EnglishConverter, EnglishDecoder

    converter = EnglishConverter() if settings["condition"] == "tagged" else None
    torch.manual_seed(settings["seed"] + 1)
    samples = []
    for prompt in prompts:
        model_prompt = converter.convert(prompt) if converter else prompt
        if not prompt.strip() or (converter and EnglishDecoder.decode(model_prompt) != prompt):
            raise ValueError("Provide a nonempty prompt that the encoder can represent reversibly.")
        ids = tokenizer.encode(model_prompt, add_special_tokens=False)
        inputs = torch.tensor([[tokenizer.bos_token_id, *ids]], device=device)
        available = settings["context"] - inputs.size(1)
        if available < 1:
            raise ValueError("The encoded prompt is too long for the model's context.")
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            results = model.generate(
                inputs, attention_mask=torch.ones_like(inputs), do_sample=True, top_p=0.9,
                temperature=0.85, num_return_sequences=count,
                max_new_tokens=min(new_tokens, available),
                pad_token_id=tokenizer.eos_token_id,
            )
        for result in results.tolist():
            continuation = result[inputs.size(1):]
            if tokenizer.eos_token_id in continuation:
                continuation = continuation[:continuation.index(tokenizer.eos_token_id)]
            text = tokenizer.decode([*ids, *continuation], clean_up_tokenization_spaces=False)
            example = {"prompt": prompt, "model_prompt": model_prompt, "text": text}
            if converter:
                example.update(check_generation(text, len(model_prompt)))
            samples.append(example)
    return samples


def load_model(run: Path, tokenizer, device):
    checkpoint = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    step = checkpoint["step"]
    if (
        settings["version"] != FORMAT_VERSION
        or settings["tokenizer"] != TOKENIZER_ID
        or settings["revision"] != TOKENIZER_REVISION
        or settings["vocab_size"] != len(tokenizer)
        or settings["tag_ids"] != tokenizer.convert_tokens_to_ids(list(TAGS))
    ):
        raise ValueError("Checkpoint format or tokenizer revision does not match this script")
    model = new_model(tokenizer, settings["context"]).to(device)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.eval()
    return model, settings, step


@torch.inference_mode()
def generate_samples(run: Path, tokenizer, device, prompts, *, count: int, new_tokens: int):
    model, settings, step = load_model(run, tokenizer, device)
    samples = sample(model, tokenizer, settings, device, count, new_tokens, prompts)
    return {"condition": settings["condition"], "step": step, "samples": samples}


@torch.inference_mode()
def evaluate(args, run: Path, tokenizer, device):
    model, settings, step = load_model(run, tokenizer, device)
    stats = validate(model, tokenizer, settings, device, args.eval_stories)
    samples = sample(model, tokenizer, settings, device, args.samples_per_prompt, args.new_tokens)
    report = {
        "condition": settings["condition"], "step": step, "seed": settings["seed"],
        "validation": stats, "samples": samples,
    }
    if settings["condition"] == "tagged":
        with_tags = [row for row in samples if row["tag_candidates"]]
        candidates = sum(row["tag_candidates"] for row in samples)
        valid_tags = sum(row["valid_tags"] for row in samples)
        report["generation"] = {
            "samples": len(samples), "decode_successes": sum(row["decode_success"] for row in samples),
            "samples_with_tag_candidates": len(with_tags),
            "decode_successes_with_tag_candidates": sum(row["decode_success"] for row in with_tags),
            "tag_candidates": candidates, "valid_tags": valid_tags,
            "valid_tag_fraction": valid_tags / candidates if candidates else None,
        }
    write_report(run / "evaluation.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2), flush=True)


def positive_int(value: str) -> int:
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return integer


def run_path(name: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("--run may contain letters, numbers, underscores, and hyphens")
    return ROOT / "runs" / name


def select_device(name: str) -> torch.device:
    if name == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise ValueError("CUDA with BF16 support is required on this device; try --device cpu")
    return torch.device(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    assessment = commands.add_parser("evaluate")
    generation = commands.add_parser("generate")
    for command in (training, assessment, generation):
        command.add_argument("--run", required=True, help="Directory name under the ignored runs folder")
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    training.add_argument("--condition", choices=("english", "tagged"), required=True)
    training_target = training.add_mutually_exclusive_group(required=True)
    training_target.add_argument("--steps", type=positive_int, help="Total optimizer steps, including any already completed")
    training_target.add_argument("--full-pass", action="store_true", help="Train on the remaining stories in this pass")
    training.add_argument("--batch-size", type=positive_int, help="Stories per step (default: saved batch size when resuming, otherwise 8)")
    training.add_argument("--vram-limit-gib", type=float, help="Limit PyTorch CUDA allocations to this many GiB")
    training.add_argument("--context", type=positive_int, choices=(128, 256, 512, 1024), default=512)
    training.add_argument("--learning-rate", type=float, default=3e-4)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--source-cache", type=Path)
    training.add_argument("--save-every", type=positive_int, default=500)
    training.add_argument("--log-every", type=positive_int, default=50)
    training.add_argument("--resume", action="store_true")
    assessment.add_argument("--eval-stories", type=positive_int, help="Evaluate the first N validation stories")
    generation.add_argument("--prompt", action="append", required=True, help="Plain-English prompt; repeat for multiple prompts")
    for command in (assessment, generation):
        command.add_argument("--samples-per-prompt", type=positive_int, default=2)
        command.add_argument("--new-tokens", type=positive_int, default=100)
    args = parser.parse_args()
    try:
        run = run_path(args.run)
        device = select_device(args.device)
    except ValueError as error:
        parser.error(str(error))
    if args.command == "train" and not (0 < args.learning_rate < math.inf):
        parser.error("--learning-rate must be finite and positive")
    if args.command == "train" and not 0 <= args.seed < 2**63 - 1:
        parser.error("--seed must be a nonnegative integer below 2**63 - 1")
    if args.command == "train" and args.vram_limit_gib is not None:
        if args.device != "cuda" or not 0 < args.vram_limit_gib < math.inf:
            parser.error("--vram-limit-gib requires CUDA and a finite, positive limit")
    tokenizer = load_tokenizer()
    run.parent.mkdir(exist_ok=True)
    with FileLock(str(run.with_suffix(".lock")), timeout=0):
        if args.command == "train":
            train(args, run, tokenizer, device)
        elif args.command == "generate":
            report = generate_samples(
                run, tokenizer, device, args.prompt,
                count=args.samples_per_prompt, new_tokens=args.new_tokens,
            )
            write_report(run / "generation.json", report)
            print(json.dumps(report, indent=2), flush=True)
        else:
            evaluate(args, run, tokenizer, device)


if __name__ == "__main__":
    main()
