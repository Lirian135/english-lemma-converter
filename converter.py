"""English lemmatization and grammatical-tag conversion."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import spacy
from lemminflect import getInflection, getLemma
from spacy.language import Language

from config import SPACY_MODEL, TAG_LABELS, TAG_MAPPINGS
from spellchecker import SpellChecker


@lru_cache(maxsize=1)
def _load_nlp() -> Language:
    return spacy.load(SPACY_MODEL)


@dataclass
class WordDebug:
    original: str
    corrected: str
    lemma: str
    part_of_speech: str
    morphological_features: str
    tags: list[str]
    final_output: str


class EnglishConverter:
    def __init__(
        self,
        spellcheck: bool = False,
        max_edit_distance: int = 1,
    ):
        self.nlp = _load_nlp()
        self.spellchecker = (
            SpellChecker(max_edit_distance=max_edit_distance) if spellcheck else None
        )

    @staticmethod
    def _preserve_case(original: str, lemma: str) -> str:
        if original.isupper():
            return lemma.upper()
        if original[:1].isupper():
            return lemma.capitalize()
        return lemma

    @staticmethod
    def _tags_for(token: Any) -> list[str]:
        tags: list[str] = []
        tags.extend(TAG_MAPPINGS["tag"].get(token.tag_, []))
        features = set(str(token.morph).split("|"))
        for rule, rule_tags in TAG_MAPPINGS["morph"].items():
            pos, required_features = rule.split(":", maxsplit=1)
            if pos == token.pos_ and set(required_features.split("&")) <= features:
                tags.extend(rule_tags)
        if "ING" in tags:
            tags = [tag for tag in tags if tag != "PP"]
        return list(dict.fromkeys(tags))

    @staticmethod
    def _lemmainflect_lemmas(word: str, upos: str) -> tuple[str, ...]:
        candidates = getLemma(word, upos=upos)
        if isinstance(candidates, str):
            candidates = (candidates,)
        if not candidates:
            return ()
        return tuple(candidate for candidate in candidates if candidate)

    @classmethod
    def _lemmainflect_lemma(cls, word: str, upos: str) -> str | None:
        candidates = cls._lemmainflect_lemmas(word, upos)
        return candidates[0] if candidates else None

    def _lemma(self, token: Any, corrected: str) -> str:
        lemma = token.lemma_
        if lemma and lemma != "-PRON-":
            return lemma
        lemma = self._lemmainflect_lemma(corrected, token.pos_)
        return lemma or corrected

    @staticmethod
    def _formatted(lemma: str, tags: list[str]) -> str:
        labels = [TAG_LABELS[tag] for tag in tags if tag in TAG_LABELS]
        return " ".join([lemma, *labels])

    def _is_proper_name(self, token: Any) -> bool:
        return token.pos_ == "PROPN" or bool(token.ent_type_)

    def _convert_doc(
        self, doc: Any, original_words: list[str] | None = None
    ) -> tuple[str, list[WordDebug]]:
        pieces: list[str] = []
        debug: list[WordDebug] = []
        word_index = 0
        for token in doc:
            original = token.text
            corrected = token.text
            if token.is_alpha and original_words is not None:
                original = original_words[word_index]
            if token.is_alpha:
                word_index += 1
            if not token.is_alpha or self._is_proper_name(token):
                rendered = original
                lemma = original
                tags: list[str] = []
            else:
                token_lemma = self._lemma(token, corrected)
                lemma = self._preserve_case(corrected, token_lemma)
                tags = self._tags_for(token)
                rendered = self._formatted(lemma, tags)

            pieces.append(rendered + token.whitespace_)
            if token.is_alpha:
                debug.append(
                    WordDebug(
                        original=original,
                        corrected=corrected,
                        lemma=lemma,
                        part_of_speech=token.pos_,
                        morphological_features=str(token.morph),
                        tags=tags,
                        final_output=rendered,
                    )
                )
        return "".join(pieces), debug

    @staticmethod
    def _matching_tags(word: str, lemma: str, upos: str) -> list[str]:
        prefixes = {
            "NOUN": ("NN",),
            "VERB": ("VB",),
            "ADJ": ("JJ",),
            "ADV": ("RB",),
        }.get(upos, ())
        tags: list[str] = []
        for fine_tag, mapped_tags in TAG_MAPPINGS["tag"].items():
            if not fine_tag.startswith(prefixes):
                continue
            forms = getInflection(lemma, fine_tag)
            if forms and word.lower() in {form.lower() for form in forms}:
                tags.extend(mapped_tags)
        return list(dict.fromkeys(tags))

    def _single_word_analysis(
        self, word: str, token: Any
    ) -> tuple[str, list[str], str]:
        lemma = self._lemma(token, word)
        tags = self._tags_for(token)
        lemmas = self._lemmainflect_lemmas(word.lower(), token.pos_)

        if lemmas and lemma.lower() not in {item.lower() for item in lemmas}:
            for upos in ("NOUN", "VERB", "ADJ", "ADV"):
                candidates = self._lemmainflect_lemmas(word.lower(), upos)
                selected = False
                for candidate in candidates:
                    candidate_tags = self._matching_tags(word, candidate, upos)
                    if candidate_tags:
                        lemma, tags = candidate, candidate_tags
                        selected = True
                        break
                if selected:
                    break

        display_lemma = self._preserve_case(word, lemma)
        primary = self._formatted(display_lemma, tags)
        interpretations = [primary]

        if len(lemmas) > 1 and lemma.lower() in {item.lower() for item in lemmas}:
            for candidate in lemmas:
                if candidate.lower() == lemma.lower():
                    continue
                candidate_tags = self._matching_tags(word, candidate, token.pos_)
                if not candidate_tags:
                    candidate_tags = []
                interpretation = self._formatted(
                    self._preserve_case(word, candidate), candidate_tags
                )
                if interpretation not in interpretations:
                    interpretations.append(interpretation)

        return display_lemma, tags, " | ".join(interpretations)

    def _spellcheck_text(self, text: str, doc: Any) -> tuple[str, list[str]]:
        pieces: list[str] = []
        original_words: list[str] = []
        cursor = 0
        for token in doc:
            pieces.append(text[cursor : token.idx])
            corrected = token.text
            if token.is_alpha:
                original_words.append(token.text)
                if not self._is_proper_name(token):
                    corrected = self.spellchecker.correct(token.text)
            pieces.append(corrected)
            cursor = token.idx + len(token.text)
        pieces.append(text[cursor:])
        return "".join(pieces), original_words

    def convert_with_debug(self, text: str) -> tuple[str, list[WordDebug]]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            return "", []

        doc = self.nlp(text)
        original_words = None
        if self.spellchecker:
            corrected_text, original_words = self._spellcheck_text(text, doc)
            if corrected_text != text:
                doc = self.nlp(corrected_text)

        tokens = [token for token in doc if not token.is_space]
        converted, debug = self._convert_doc(doc, original_words)
        if len(tokens) == 1 and tokens[0].is_alpha:
            original_word = (
                original_words[0] if original_words is not None else tokens[0].text
            )
            corrected_word = tokens[0].text
            debug[0].original = original_word
            debug[0].corrected = corrected_word
            if not self._is_proper_name(tokens[0]):
                lemma, tags, converted = self._single_word_analysis(
                    corrected_word, tokens[0]
                )
                debug[0].lemma = lemma
                debug[0].tags = tags
                debug[0].final_output = converted
        return converted, debug

    def convert(self, text: str) -> str:
        converted, _ = self.convert_with_debug(text)
        return converted
