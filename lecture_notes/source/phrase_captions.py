"""
Closed-caption-style narration: one short phrase on screen at a time,
timed across the length of the narration beat.

    chunk(text, max_words)      split narration into phrases
    parse_markup(text)          **bold**, *italic*, {color|words} -> plain text + styles
    PhraseCaption(text, dur)    a mobject that shows phrase k during its slice
                                of `dur` seconds (via an updater -- no extra
                                animations needed, it runs during play() and wait())
"""
import re
from manim import *

HANGERS = {"a", "an", "the", "to", "of", "and", "or", "in", "on", "at", "by", "for",
           "with", "from", "as", "is", "are", "that", "which", "so", "but", "if",
           "our", "its", "their", "each", "every", "we", "it"}


def chunk(text, max_words=7, min_words=3):
    """Split at punctuation first, then break any long piece into near-equal
    parts of at most `max_words`; merge tiny fragments ("Of course,") forward."""
    pieces = re.split(r"(?<=[,;:.?!])\s+", text.strip())
    out = []
    for p in pieces:
        w = p.split()
        if not w:
            continue
        n = -(-len(w) // max_words)            # ceil: how many parts
        k = -(-len(w) // n)                    # words per part
        groups = [w[i:i + k] for i in range(0, len(w), k)]
        # never end a phrase on a function word: carry it to the next phrase
        for g, nxt in zip(groups, groups[1:]):
            while len(g) > 1 and g[-1].lower() in HANGERS:
                nxt.insert(0, g.pop())
        out.extend(" ".join(g) for g in groups)
    merged = []
    for p in out:
        if merged and len(merged[-1].split()) < min_words \
                and len((merged[-1] + " " + p).split()) <= max_words + 2:
            merged[-1] += " " + p
        else:
            merged.append(p)
    return merged


def parse_markup(text, colors=None):
    """Caption markup  ->  (plain_text, styles).

        **bold**         bold
        *italic*         italic
        {name|words}     colored; name is a key of `colors`, a Manim color
                         name (red, BLUE_C) or a hex code (#ff6b6b)

    They can be nested: {err|the **squared** residuals}.
    styles[i] = (bold, italic, hex_color_or_None) for plain[i].  The plain text
    is what gets spoken, counted, chunked into phrases and written to the .srt.
    """
    colors = colors or {}
    chars, styles = [], []
    bold = ital = False
    stack = []
    i = 0
    while i < len(text):
        c = text[i]
        if text.startswith("**", i):
            bold = not bold
            i += 2
            continue
        if c == "*":
            ital = not ital
            i += 1
            continue
        if c == "{" and "|" in text[i:]:
            j = text.index("|", i)
            name = text[i + 1:j]
            if name and " " not in name and len(name) <= 16:
                col = colors.get(name, name)
                try:
                    col = ManimColor(col).to_hex()
                except Exception:
                    raise ValueError(f"caption color {name!r} is not a known name, "
                                     f"hex code or CAPTION_COLORS key")
                stack.append(col)
                i = j + 1
                continue
        if c == "}" and stack:
            stack.pop()
            i += 1
            continue
        chars.append(c)
        styles.append((bold, ital, stack[-1] if stack else None))
        i += 1
    # collapse runs of whitespace (chunk() does the same) and trim the ends
    out_c, out_s = [], []
    for ch, st in zip(chars, styles):
        if ch.isspace():
            if not out_c or out_c[-1] == " ":
                continue
            ch = " "
        out_c.append(ch)
        out_s.append(st)
    while out_c and out_c[-1] == " ":
        out_c.pop()
        out_s.pop()
    return "".join(out_c), out_s


def _pango(phrase, styles):
    """Pango markup for one phrase, given the per-character styles."""
    esc = {"&": "&amp;", "<": "&lt;", ">": "&gt;"}
    out, k = [], 0
    while k < len(phrase):
        m = k
        while m < len(phrase) and styles[m] == styles[k]:
            m += 1
        seg = "".join(esc.get(ch, ch) for ch in phrase[k:m])
        bold, ital, col = styles[k]
        attrs = (' weight="bold"' if bold else "") + (' style="italic"' if ital else "") \
            + (f' foreground="{col}"' if col else "")
        out.append(f"<span{attrs}>{seg}</span>" if attrs else seg)
        k = m
    return "".join(out)


class PhraseCaption(VGroup):
    def __init__(self, text, duration, max_words=7, font_size=26, color=WHITE,
                 center=None, colors=None):
        """`center` is the point the caption line is centred on (the middle of
        the reserved caption strip); None = old behaviour, bottom of the frame.
        `colors` maps names used in {name|words} markup to colors."""
        super().__init__()
        plain, styles = parse_markup(text, colors)
        self.phrases = chunk(plain, max_words)
        weights = [max(len(p), 1) for p in self.phrases]     # time ~ characters
        total = sum(weights)
        self.starts, t = [], 0.0
        for w in weights:
            self.starts.append(t)
            t += duration * w / total
        self.items, cur = [], 0
        for p in self.phrases:
            a = plain.find(p, cur)
            assert a >= 0, f"phrase {p!r} not found in {plain!r}"
            cur = a + len(p)
            self.items.append(self._line(_pango(p, styles[a:cur]), font_size, color, center))
        self.add(*self.items)
        self._clock, self._i = 0.0, -1
        self._show(0)
        self.add_updater(lambda m, dt: m._tick(dt))

    @staticmethod
    def _line(markup, font_size, color, center):
        """One phrase as a MarkupText (`markup` is Pango markup from _pango())."""
        if center is None:
            return MarkupText(markup, font_size=font_size, color=color).to_edge(DOWN, buff=0.2)
        # Centre on a fixed strut ("Hg": cap height + descender) rather than on
        # each phrase's own bounding box, so the baseline doesn't jump between
        # phrases with and without descenders.
        t = MarkupText(markup + " Hg", font_size=font_size, color=color)
        strut = t[-2:]
        t.shift(center[1] * UP - strut.get_center()[1] * UP)
        t.remove(*strut)
        t.set_x(center[0])
        return t

    def _show(self, i):
        if i == self._i:
            return
        self._i = i
        for j, it in enumerate(self.items):
            it.set_opacity(1 if j == i else 0)

    def _tick(self, dt):
        self._clock += dt
        i = max(k for k, s in enumerate(self.starts) if s <= self._clock + 1e-9)
        self._show(i)

    def cues(self, t0, duration):
        """(start, end, phrase) tuples in absolute seconds, for the .srt file."""
        ends = self.starts[1:] + [duration]
        return [(t0 + s, t0 + e, p) for s, e, p in zip(self.starts, ends, self.phrases)]
