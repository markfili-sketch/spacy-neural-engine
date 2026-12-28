"""What pipeline components read from the ones before them, and which ones are custom code."""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, List, Sequence, Set, Tuple

from spacy.language import Language

#: Annotations a component cannot work without, by factory. spaCy declares them only for the
#: components that link or merge entities and phrases; those are read from its metadata.
#: Lemmatizers depend on their mode and rulers on their patterns, see :func:`needs`.
REQUIRED: Dict[str, FrozenSet[str]] = {
    "attribute_ruler": frozenset({"tag", "pos", "morph"}),
}
#: Annotations that only influence a component when they are there: the parser keeps sentence starts
#: that are already set, and an entity recognizer neither crosses them nor overwrites entities.
INFLUENCED_BY: Dict[str, FrozenSet[str]] = {
    "parser": frozenset({"sents"}),
    "beam_parser": frozenset({"sents"}),
    "ner": frozenset({"sents", "ents"}),
    "beam_ner": frozenset({"sents", "ents"}),
}
_RULERS = ("attribute_ruler", "entity_ruler", "span_ruler", "future_entity_ruler")
_SENTENCES = ("sents", "sent_start", "is_sent_start", "is_sent_end")
#: Packages of the spaCy project: their components serialize everything they use.
_SPACY_PACKAGES = ("spacy", "spacy_transformers", "spacy_curated_transformers", "spacy_llm")


def _annotation(attribute: str) -> str:
    """``token.pos_`` / ``doc.ents`` / ``POS`` -> the name used in the tables above."""
    name = attribute.lower().rsplit(".", 1)[-1].rstrip("_")
    if name in _SENTENCES:
        return "sents"
    if name == "head":
        return "dep"
    return "ents" if name.startswith("ent_") else name


def _pattern_keys(patterns: Iterable[Any]) -> Set[str]:
    """Attributes used by token patterns (an empty value asks for a missing annotation)."""
    return {
        _annotation(key)
        for pattern in patterns
        if isinstance(pattern, (list, tuple))
        for token in pattern
        for key, value in token.items()
        if isinstance(key, str) and value != ""
    }


def needs(nlp: Language, name: str) -> Set[str]:
    """Annotations the component must find on the ``Doc``."""
    component, meta = nlp.get_pipe(name), nlp.get_pipe_meta(name)
    found = {_annotation(attribute) for attribute in meta.requires} | REQUIRED.get(meta.factory, frozenset())
    if meta.factory == "lemmatizer":
        mode = str(getattr(component, "mode", "lookup"))
        if mode == "pos_lookup":
            found.add("pos")
        elif not mode.endswith("lookup"):  # "rule" and the language-specific analysers
            found |= {"pos", "morph"}
    elif meta.factory in _RULERS:
        for entry in getattr(component, "patterns", None) or []:
            found |= _pattern_keys(entry["patterns"] if "patterns" in entry else [entry.get("pattern")])
    return found


def provides(nlp: Language, name: str) -> Set[str]:
    """Annotations the component writes on the ``Doc``."""
    component, meta = nlp.get_pipe(name), nlp.get_pipe_meta(name)
    found = {_annotation(attribute) for attribute in meta.assigns}
    if meta.factory == "attribute_ruler":
        found |= {_annotation(key) for entry in component.patterns for key in entry.get("attrs", {})}
    elif meta.factory in ("span_ruler", "future_entity_ruler"):
        found.add("ents")
    return found


def is_custom(nlp: Language, name: str) -> bool:
    """``True`` for components that are not part of spaCy or of its own plugins."""
    component = nlp.get_pipe(name)
    module = getattr(component, "__module__", None) or type(component).__module__
    return str(module).split(".")[0] not in _SPACY_PACKAGES


def resolve(nlp: Language, wanted: Sequence[str]) -> Tuple[Set[str], List[str]]:
    """Adds to ``wanted`` the active components it cannot work without.

    Args:
        nlp: The pipeline.
        wanted: Active component names.

    Returns:
        ``(components to run, warnings about components left out that can change the results)``.
    """
    active = list(nlp.pipe_names)
    written = {name: provides(nlp, name) for name in active}
    keep: Set[str] = set()
    todo = list(wanted)
    while todo:
        name = todo.pop()
        if name in keep:
            continue
        keep.add(name)
        required = needs(nlp, name)
        todo += [other for other in active[: active.index(name)] if written[other] & required]
        # embedding layers (tok2vec, transformer) shared with this component
        todo += [
            other for other in active if name in (getattr(nlp.get_pipe(other), "listening_components", None) or [])
        ]
    notes = []
    for name in active:
        if name not in keep:
            continue
        dropped = [other for other in active[: active.index(name)] if other not in keep]
        meta = nlp.get_pipe_meta(name)
        influence = INFLUENCED_BY.get(meta.factory, frozenset())
        missing = [other for other in dropped if written[other] & influence]
        if missing:
            notes.append(f"{name!r} can give slightly different results without {missing}")
        elif dropped and is_custom(nlp, name) and not meta.requires:
            notes.append(f"{name!r} is a custom component that does not declare what it requires: "
                         f"check that it does not read anything from {dropped}")
    return keep, notes
