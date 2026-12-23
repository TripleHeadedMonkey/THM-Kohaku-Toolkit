"""Conservative named-region identity rules shared by preparation and the vision worker."""
from __future__ import annotations

import re
import unicodedata

TAG = re.compile(r"/@([^/\r\n]{1,100})/")
SECTION = re.compile(r"^\s*(?:#{1,6}\s*)?(?:\*\*)?(?P<key>[\w][\w &/-]{0,36})(?:\*\*)?\s*:(?:\*\*)?\s*(?P<value>.*)$")
VERBS = r"(?:is|are|has|have|wears?|stands?|sits?|lies?|crouches?|leans?|turns?|looks?|raises?|shows?|appears?|moves?|squats?|bends?|climbs?|resembles?|forms?|wades?|tilts?|faces?|fills?|advances?|lunges?|spreads?|arches?|rises?|rears?|emerges?|roars?|floats?|hovers?|creeps?|walks?|presents?|holds?|extends?|towers?|looms?|stretches?|occupies?|hangs?|bows?|kneels?|reaches?|grips?|emits?|wraps?)"
COMMON = {
    "a", "an", "the", "there", "one", "two", "three", "four", "he", "she", "it", "they",
    "figure", "man", "woman", "person", "subject", "humanoid", "creature",
    "central figure", "main figure", "unknown", "unnamed", "anonymous",
}


def normalized(value):
    return " ".join(re.sub(r"[_-]+", " ", unicodedata.normalize("NFKC", value)).strip().split()).casefold()


def subject_text(caption):
    chunks = []
    active = False
    for line in caption.splitlines():
        if re.match(r"^\s*[-*]\s+", line):
            if active:
                chunks.append(line)
            continue
        match = SECTION.match(line)
        if match:
            key = match["key"].casefold()
            if key in {"name", "identity", "subject name", "character name", "creature name"} and active:
                chunks.append(line)
                continue
            active = key in {"subject", "subjects", "character", "characters"}
            if active:
                chunks.append(match["value"])
        elif active:
            chunks.append(line)
    return "\n".join(chunks).strip()


def name_in(name, text):
    return bool(re.search(r"(?<![\w-])" + re.escape(normalized(name)) + r"(?:s)?(?![\w-])", normalized(text)))


def _valid_name(value):
    return (
        1 <= len(value) <= 80
        and normalized(value) not in COMMON
        and any(c.isalpha() for c in value)
        and all(c.isalnum() or c in " -'’_" for c in value)
    )


def verified_names(caption):
    """Accept explicit name tags, or identity-like declarations in the Subjects field only."""
    subject = subject_text(caption)
    tags = TAG.findall(subject)
    if not subject:
        # A sidecar consisting solely of one or more name tags is also unambiguous.
        residue = TAG.sub("", caption).strip(" \r\n\t,;")
        if not residue:
            tags = TAG.findall(caption)
    names = [value.strip() for value in tags]
    explicit = re.compile(r"(?im)(?:^|\n)\s*(?:[-*]\s*)?(?:name|identity|subject name|character name|creature name)\s*:\s*([^\r\n,;:—]+)")
    names.extend(match[1].strip() for match in explicit.finditer(subject))
    for part in re.split(r"(?<=[.!?])\s+|\n", subject):
        # One title-cased name immediately before a subject verb or structured separator.
        # Lowercase descriptors may precede it; never extract names from Action, Scene or Prompt.
        head = re.split(r"\s+(?:" + VERBS + r")\b|[—:;,]", part, maxsplit=1, flags=re.I)
        if len(head) < 2:
            continue
        title = re.sub(r"[’\x27]s$", "", head[0].strip())
        title = re.sub(r"\s+(?:figure|creature|mass|miniature|statue|sculpture|model|bust|render)(?:\s+(?:figure|sculpture|model))?$", "", title)
        end = re.search(r"((?:[A-ZÀ-Þ][\w’'-]*)(?:\s+(?:[A-ZÀ-Þ][\w’'-]*|of|the|and)){0,4})\s*$", title)
        if not end:
            continue
        words = end[1].split()
        while words and words[0].casefold() in COMMON:
            words.pop(0)
        value = " ".join(words)
        if _valid_name(value) and not normalized(value).endswith((" figure", " humanoid", " creature", " person", " head", " eyes", " body")):
            names.append(value)
    return list({normalized(n): n for n in names if _valid_name(n)}.values())


def grounded(approved_names, chosen, quote, text):
    """The candidate must bind one approved label to an exact, short verified quote."""
    if not isinstance(chosen, str) or not isinstance(quote, str):
        return None
    if not quote or len(quote) > 200 or quote not in text:
        return None
    matching = [name for name in approved_names if normalized(name) == normalized(chosen)]
    if len(matching) != 1 or not name_in(matching[0], quote):
        return None
    if any(normalized(other) != normalized(matching[0]) and name_in(other, quote) for other in approved_names):
        return None
    return matching[0]


def identity_input(caption, name_caption=None):
    """Return permitted names and locator evidence; an explicit reviewed cut is authoritative."""
    if name_caption is None:
        return verified_names(caption), subject_text(caption) or caption
    tagged = TAG.findall(name_caption)
    if TAG.sub("", name_caption).strip(" \r\n\t,;") or any(not _valid_name(tag.strip()) for tag in tagged):
        raise ValueError("Name-only sidecar must consist solely of /@name/ tags.")
    if not tagged:
        return [], subject_text(caption) or caption
    unsupported = [tag for tag in tagged if not name_in(tag, caption)]
    if unsupported:
        raise ValueError("Name-only identity is not present in the master caption: " + ", ".join(unsupported))
    master = verified_names(caption)
    names = list({normalized(tag): next((n for n in master if normalized(n)==normalized(tag)), tag.strip().replace("_", " "))
                  for tag in tagged}.values())
    wording = subject_text(caption) or caption
    return names, (wording + "\nVerified name-only caption: " + name_caption.strip()).strip()
