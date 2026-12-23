"""Basic unit tests for the English lemma converter."""

import unittest

from converter import EnglishConverter, EnglishDecoder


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

    def test_pronouns_keep_their_original_form(self) -> None:
        self.assertEqual(self.converter.convert("me"), "me")
        self.assertEqual(
            self.converter.convert("She shared it with me."),
            "She share <PAST> it with me.",
        )

    def test_sentences_round_trip_when_inflections_are_reversible(self) -> None:
        decoder = EnglishDecoder()
        examples = (
            "The cars were louder.",
            "The girl came back.",
            "Thanks, she loved pajamas.",
            "The clothes were new.",
            "She shared it with me.",
            "A dangerous-looking bee was scary.",
            "Once upon a time there was a little car named Beep.",
        )
        for sentence in examples:
            with self.subTest(sentence=sentence):
                encoded = self.converter.convert(sentence)
                self.assertEqual(decoder.decode(encoded), sentence)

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


class DecoderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.decoder = EnglishDecoder()

    def test_individual_words(self) -> None:
        examples = {
            "bunny <PL>": "bunnies",
            "child <PL>": "children",
            "mouse <PL>": "mice",
            "run <ING>": "running",
            "run <PAST>": "ran",
            "eat <PP>": "eaten",
            "play <3SG>": "plays",
            "big <COMP>": "bigger",
            "happy <SUP>": "happiest",
        }
        for encoded, expected in examples.items():
            with self.subTest(encoded=encoded):
                self.assertEqual(self.decoder.decode(encoded), expected)

    def test_sentence_and_capitalization(self) -> None:
        self.assertEqual(
            self.decoder.decode(
                "The little bunny <PL> eat <PAST> carrot <PL> "
                "and jump <PAST> over fence <PL>."
            ),
            "The little bunnies ate carrots and jumped over fences.",
        )
        self.assertEqual(self.decoder.decode("Bunny <PL>"), "Bunnies")
        self.assertEqual(
            self.decoder.decode("A girl name <PP> Lily."),
            "A girl named Lily.",
        )

    def test_impossible_lemma_tag_combinations_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "bunny.*<PP>"):
            self.decoder.decode("bunny <PP>")
        with self.assertRaisesRegex(ValueError, "bunny.*<PAST>"):
            self.decoder.decode("bunny <PAST>")

    def test_unknown_tags_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown grammatical tag <UNKNOWN>"):
            self.decoder.decode("word <UNKNOWN>")

    def test_inflected_lemma_requires_base_form(self) -> None:
        with self.assertRaisesRegex(ValueError, "best.*base form.*<SUP>"):
            self.decoder.decode("best <SUP>")
        with self.assertRaisesRegex(ValueError, "bigger.*base form.*<COMP>"):
            self.decoder.decode("bigger <COMP>")


if __name__ == "__main__":
    unittest.main()
