"""Conservative English direction substitutions for flipped target captions."""
import re

_PAIRS = {
    'x': (('left','right'),('leftmost','rightmost'),('leftward','rightward')),
    'y': (('top','bottom'),('upper','lower'),('topmost','bottommost')),
}
_BEFORE = re.compile(r"\b(?:on|at|to|toward|towards|from|in|near|along)\s+(?:the\s+)?$|"
                     r"\b(?:facing|looking|pointing|leaning|turned|moves?|shifts?)\s+$",re.I)
_AFTER_X = re.compile(r"^(?:\s+of\b|[-\s]+(?:side|hand|arm|leg|foot|eye|cheek|shoulder|ear|edge|corner|half)\b)",re.I)
_COMPOUND_Y = re.compile(r"^[-\s]+(?:left|right)(?:[-\s]+(?:corner|edge|quadrant)\b|\s*[,;\n]|\s*$)",re.I)
_COMPOUND_X = re.compile(r"\b(?:top|bottom|upper|lower)-$",re.I)
_UPSIDE_DOWN = re.compile(r"\bupside[-\s]+down\b",re.I)
_AFTER_Y = re.compile(r"^(?:\s+of\b|[-\s]+(?:edge|corner|half|row|section|side|quadrant|part|border)\b)",re.I)
# Do not match a direction embedded in a trigger, identifier, path or URL.
_DIRECTIONS = re.compile(r"(?<![\w/\\:@.])(?:leftmost|rightmost|leftward|rightward|topmost|bottommost|left|right|top|bottom|upper|lower)(?![\w/\\@])",re.I)
_TAG_LEFT = re.compile(r"(?:^|[,;\n])\s*$")
_TAG_RIGHT = re.compile(r"^\s*(?:[,;\n]|$)")


# Keep literal spelling under pixel transforms; reversing codepoints does not
# mirror the glyphs. With caption rewriting on, quotes denote visible text.
_QUOTES = re.compile(
    r"""(?<!\w)"(?:\\.|[^"\\\n])+"|“[^”\n]+”|‘[^’\n]+’(?!\w)|(?<!\w)'(?:[^'\n]|(?<=\w)'(?=\w))+'(?!\w)"""
)
_REFERENCE = re.compile(r"\b(?:reference|source|control)\s+(?:image|photo|picture|sign|label)\b", re.I)
_LETTERING_PREFIX = re.compile(r"\b(?:backwards|vertically mirrored|upside[-\s]+down)\s*$", re.I)
_LETTERING = {'x': 'backwards', 'y': 'vertically mirrored', 'xy': 'upside down'}


def flip_caption(text, kind):
    if not text or not kind:
        return text
    pairs={a:b for axis in kind for left,right in _PAIRS[axis] for a,b in ((left,right),(right,left))}
    protected = {i for q in _QUOTES.finditer(text) for i in range(q.start(), q.end())}
    def rewrite(match):
        word=match.group(); token=word.lower()
        other=pairs.get(token)
        if match.start() in protected or other is None or not (word.islower() or word.isupper() or word.istitle()):
            return word
        pre,post=text[:match.start()],text[match.end():]
        if (pre.endswith('-') and not _COMPOUND_X.search(pre)) or (
                post.startswith('-') and not (_AFTER_X.match(post) or _AFTER_Y.match(post)
                                              or _COMPOUND_Y.match(post))):
            return word
        axis='x' if token in {'left','right','leftmost','rightmost','leftward','rightward'} else 'y'
        if token in {'left','right','top','bottom','upper','lower'}:
            direction=_BEFORE.search(pre) or (_AFTER_X if axis=='x' else _AFTER_Y).match(post)
            tag=(_TAG_LEFT.search(pre) and _TAG_RIGHT.match(post)) or (
                axis=='y' and _COMPOUND_Y.match(post))
            if not (direction or tag):
                return word
        return other.upper() if word.isupper() else other.title() if word.istitle() else other
    rewritten = _DIRECTIONS.sub(rewrite,text)

    def annotate(match):
        prefix = rewritten[:match.start()]
        clause = re.split(r'[.;,!?\n]', prefix)[-1]
        if (not _REFERENCE.search(clause)
                and not _LETTERING_PREFIX.search(prefix)):
            return f"{_LETTERING[kind]} {match.group()}"
        return match.group()

    return _QUOTES.sub(annotate, rewritten)


def label_upside_down(text):
    # A quote's lettering orientation is not a scene-level orientation.
    unquoted = ''
    tail = 0
    for quote in _QUOTES.finditer(text or ''):
        unquoted += _LETTERING_PREFIX.sub('', text[tail:quote.start()]) + ' '
        tail = quote.end()
    unquoted += (text or '')[tail:]
    if _UPSIDE_DOWN.search(unquoted):
        return text
    original=(text or '').rstrip()
    return f'{original}, upside down' if original else 'upside down'
