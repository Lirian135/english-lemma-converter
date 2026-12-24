"""Interactive English lemma conversion and TinyStories generation."""

import argparse

from converter import EnglishConverter, EnglishDecoder


def generate_stories(args: argparse.Namespace) -> int:
    from tinystories_data import load_tokenizer
    from train_tinystories import generate_samples, run_path, select_device

    run = run_path(args.run)
    report = generate_samples(
        run, load_tokenizer(), select_device(args.device), args.prompt,
        count=1, new_tokens=args.new_tokens,
    )
    status = 0
    for index, story in enumerate(report["samples"]):
        if index:
            print()
        if args.debug:
            print(f"Model prompt: {story['model_prompt']}")
            print(f"Raw output: {story['text']}")
        if story.get("decode_error"):
            print(f"Decoder error: {story['decode_error']}")
            if not args.debug:
                print(f"Raw output: {story['text']}")
            status = 1
        else:
            print(story.get("decoded", story["text"]))
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert English text or generate a TinyStories continuation.")
    parser.add_argument(
        "--spellcheck",
        action="store_true",
        help="Enable optional word-level spelling correction.",
    )
    parser.add_argument(
        "--max-edit-distance",
        type=int,
        default=1,
        help="Maximum SymSpell edit distance (default: 1).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Display token analysis or show the model prompt and raw generated text.",
    )
    mode_args = parser.add_mutually_exclusive_group()
    mode_args.add_argument(
        "--decode",
        action="store_true",
        help="Decode lemma-and-tag text back to inflected English.",
    )
    mode_args.add_argument(
        "--prompt", action="append",
        help="Generate from a plain-English prompt. Repeat for multiple prompts.",
    )
    parser.add_argument("--run", default="tagged-seed42", help="Checkpoint run for --prompt (default: tagged-seed42).")
    parser.add_argument("--new-tokens", type=int, default=160, help="Maximum continuation length for --prompt (default: 160).")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Device for --prompt (default: cuda).")
    args = parser.parse_args()
    if args.prompt is not None:
        if args.new_tokens < 1:
            parser.error("--new-tokens must be positive")
        try:
            status = generate_stories(args)
        except (ImportError, OSError, ValueError) as error:
            parser.exit(1, f"Error: {error}\n")
        if status:
            parser.exit(status)
        return

    converter = EnglishConverter(
        spellcheck=args.spellcheck,
        max_edit_distance=args.max_edit_distance,
    )
    decoder = EnglishDecoder()
    mode = "decode" if args.decode else "convert"
    print(
        f"Enter words or sentences ({mode} mode; type 'quit' or 'exit' to stop)."
    )
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.strip().lower() in {"quit", "exit"}:
            break

        if args.decode:
            try:
                output = decoder.decode(text)
            except ValueError as error:
                print(f"Error: {error}")
                continue
            details = []
        else:
            output, details = converter.convert_with_debug(text)
        print(output)
        if args.debug:
            for item in details:
                print(
                    f"  Original: {item.original}; corrected: {item.corrected}; "
                    f"lemma: {item.lemma}; POS: {item.part_of_speech}; "
                    f"morph: {item.morphological_features}; tags: {item.tags}; "
                    f"output: {item.final_output}"
                )


if __name__ == "__main__":
    main()
