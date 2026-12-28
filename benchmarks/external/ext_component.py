"""A custom component in an importable module, for the stress tests."""

from spacy.language import Language
from spacy.tokens import Doc

if not Doc.has_extension("n_long"):
    Doc.set_extension("n_long", default=None)


@Language.component("count_long")
def count_long(doc):
    doc._.n_long = sum(len(t) > 6 for t in doc)
    return doc
