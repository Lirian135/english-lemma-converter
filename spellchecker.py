"""Optional single-word spelling correction using SymSpellPy."""

from functools import lru_cache
from importlib.resources import files

from symspellpy import SymSpell, Verbosity

from config import SPELLCHECK_MAX_EDIT_DISTANCE


class SpellChecker:
    def __init__(self, max_edit_distance: int = SPELLCHECK_MAX_EDIT_DISTANCE):
        if max_edit_distance < 0:
            raise ValueError("max_edit_distance must be zero or greater")

        self._sym_spell = SymSpell(
            max_dictionary_edit_distance=max_edit_distance,
            prefix_length=7,
        )
        dictionary = files("symspellpy").joinpath(
            "frequency_dictionary_en_82_765.txt"
        )
        if not dictionary.is_file():
            raise FileNotFoundError(
                "SymSpell's English frequency dictionary was not found. "
                "Reinstall symspellpy or provide its bundled dictionary."
            )
        if not self._sym_spell.load_dictionary(
            str(dictionary), term_index=0, count_index=1
        ):
            raise RuntimeError(f"Could not load SymSpell dictionary: {dictionary}")
        self._max_edit_distance = max_edit_distance

    @lru_cache(maxsize=2048)
    def _correct_lowercase(self, word: str) -> str:
        exact = self._sym_spell.lookup(word, Verbosity.TOP, max_edit_distance=0)
        if exact:
            return word

        suggestions = self._sym_spell.lookup(
            word,
            Verbosity.CLOSEST,
            max_edit_distance=self._max_edit_distance,
        )
        if len(suggestions) != 1:
            return word
        return suggestions[0].term

    def correct(self, word: str) -> str:
        if not word.isalpha() or word[:1].isupper():
            return word

        corrected = self._correct_lowercase(word.lower())
        if word.isupper():
            return corrected.upper()
        return corrected
