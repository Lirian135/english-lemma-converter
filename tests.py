"""Basic unit tests for the English lemma converter."""

import unittest

from converter import EnglishConverter


class ConverterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.converter = EnglishConverter()

    def test_expected_individual_words(self) -> None:
        examples = {
            "bunny": "bunny",
            "bunnies": "bunny <PL>",
            "children": "child <PL>",
            "mice": "mouse <PL>",
            "running": "run <ING>",
            "ran": "run <PAST>",
            "walked": "walk <PAST>",
            "went": "go <PAST>",
            "eaten": "eat <PP>",
            "plays": "play <3SG>",
            "bigger": "big <COMP>",
            "happiest": "happy <SUP>",
        }
        for word, expected in examples.items():
            with self.subTest(word=word):
                self.assertEqual(self.converter.convert(word), expected)

    def test_sentence_preserves_punctuation_and_tags(self) -> None:
        self.assertEqual(
            self.converter.convert(
                "The little bunnies ate carrots and jumped over fences."
            ),
            "The little bunny <PL> eat <PAST> carrot <PL> and jump <PAST> "
            "over fence <PL>.",
        )

    def test_base_form_and_proper_name(self) -> None:
        self.assertEqual(self.converter.convert("bunny"), "bunny")
        self.assertEqual(self.converter.convert("Alice"), "Alice")

    def test_capitalization_and_debug_output(self) -> None:
        output, debug = self.converter.convert_with_debug("Bunnies!")
        self.assertEqual(output, "Bunny <PL>!")
        self.assertEqual(debug[0].original, "Bunnies")
        self.assertEqual(debug[0].tags, ["PL"])

    def test_ambiguous_individual_word(self) -> None:
        self.assertEqual(self.converter.convert("saw"), "see <PAST> | saw")

    def test_optional_spellchecking(self) -> None:
        converter = EnglishConverter(spellcheck=True)
        self.assertEqual(converter.convert("quikc"), "quick")
        _, debug = converter.convert_with_debug("quikc")
        self.assertEqual(debug[0].original, "quikc")
        self.assertEqual(debug[0].corrected, "quick")
        self.assertEqual(converter.convert("quick"), "quick")
        self.assertEqual(converter.convert("Alice"), "Alice")
        self.assertEqual(converter.convert("quikc cats"), "quick cat <PL>")

    def test_spellchecks_clear_typos_inside_sentences(self) -> None:
        converter = EnglishConverter(spellcheck=True)
        output, debug = converter.convert_with_debug("The quikc fox.")
        self.assertEqual(output, "The quick fox.")
        typo = next(item for item in debug if item.original == "quikc")
        self.assertEqual(typo.corrected, "quick")

    def test_empty_input(self) -> None:
        self.assertEqual(self.converter.convert(""), "")


if __name__ == "__main__":
    unittest.main()
