"""Interactive terminal for English lemma conversion."""

import argparse

from converter import EnglishConverter


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert English words to lemmas.")
    parser.add_argument(
        "--spellcheck",
        action="store_true",
        help="Enable optional single-word spelling correction.",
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
        help="Display token analysis details for each input.",
    )
    args = parser.parse_args()

    converter = EnglishConverter(
        spellcheck=args.spellcheck,
        max_edit_distance=args.max_edit_distance,
    )
    print("Enter words or sentences (type 'quit' or 'exit' to stop).")
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.strip().lower() in {"quit", "exit"}:
            break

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
