"""Configuration for grammatical tags and spaCy's English model."""

SPACY_MODEL = "en_core_web_sm"

# A word can receive more than one tag when multiple rules match.
TAG_MAPPINGS = {
    "tag": {
        "NNS": ["PL"],
        "NNPS": ["PL"],
        "VBD": ["PAST"],
        "VBN": ["PP"],
        "VBG": ["ING"],
        "VBZ": ["3SG"],
        "JJR": ["COMP"],
        "JJS": ["SUP"],
    },
    "morph": {
        "NOUN:Number=Plur": ["PL"],
        "PROPN:Number=Plur": ["PL"],
        "VERB:Tense=Past&VerbForm=Fin": ["PAST"],
        "VERB:VerbForm=Ger": ["ING"],
        "VERB:VerbForm=Part": ["PP"],
        "VERB:Tense=Pres&Number=Sing": ["3SG"],
        "ADJ:Degree=Cmp": ["COMP"],
        "ADJ:Degree=Sup": ["SUP"],
        "ADV:Degree=Cmp": ["COMP"],
        "ADV:Degree=Sup": ["SUP"],
    },
}

TAG_LABELS = {
    "PL": "<PL>",
    "PAST": "<PAST>",
    "ING": "<ING>",
    "PP": "<PP>",
    "3SG": "<3SG>",
    "COMP": "<COMP>",
    "SUP": "<SUP>",
}

TAG_INFLECTIONS = {
    "PL": ("NNS",),
    "PAST": ("VBD",),
    "ING": ("VBG",),
    "PP": ("VBN",),
    "3SG": ("VBZ",),
    "COMP": ("JJR", "RBR"),
    "SUP": ("JJS", "RBS"),
}

SPELLCHECK_MAX_EDIT_DISTANCE = 1
