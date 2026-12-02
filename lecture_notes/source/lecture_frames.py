"""
Title card and end card for every lecture video.

    self.opening(title, author, caption=None, logo="logo.png",
                    unit="Unit 2: Gravity", chapter="4.2",
                    key_points=[("Set up the problem", "First we set up the problem ..."), ...])
    ...  the lecture  ...
    self.recap([("Key idea", "narration ..."), (["text", MathTex(...)], "narration ...")])
    self.closing(logo="logo.png")      # voice credit filled in automatically
    self.finish("part1")

Both are methods of Lecture (see the three lines to add in lecture_base.py).
They keep the SRT timing right: the title card's duration is added to the clock
that beat() uses for caption cues.
"""
import datetime
import os
import textwrap

from manim import *

ACCENT = "#5aa9ff"
LOGO = "latex/au-logo-white-horizontal.svg"     # default logo (path from the repo root)


def _fit(mob, maxw):
    if mob.width > maxw:
        mob.scale_to_fit_width(maxw)
    return mob


def _logo(path, height, plate):
    """The logo as a mobject (optionally on a light rounded plate, for logos
    drawn in dark colors that would vanish on the dark background)."""
    if not os.path.exists(path):
        # relative paths may also be given from the repo root (e.g. "latex/logo.png")
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        alt = os.path.join(repo, path)
        if not os.path.exists(alt):
            raise FileNotFoundError(f"logo file not found: {path!r} (looked in the current "
                                    f"directory and in {repo})")
        path = alt
    if path.lower().endswith(".svg"):
        # vector logo: stays sharp at any resolution and keeps the SVG's colors
        img = SVGMobject(path, height=height, stroke_width=0)
    else:
        img = ImageMobject(path).set_height(height)
    if not plate:
        return img
    pad = 0.18
    back = RoundedRectangle(corner_radius=0.12, width=img.width + 2 * pad,
                            height=img.height + 2 * pad, fill_color="#f4f4f2",
                            fill_opacity=1, stroke_width=0).move_to(img)
    return Group(back, img)


def _chapter_text(chapter):
    """'4.2' -> 'Chapter 4 · Section 4.2';  '4' -> 'Chapter 4'."""
    ch = str(chapter).strip()
    if "." in ch:
        return f"Chapter {ch.split('.')[0]}  ·  Section {ch}"
    return f"Chapter {ch}"


def _lines(text, chars, size, color=WHITE, weight=NORMAL, align=LEFT):
    """Wrapped text as one Text per line (so alignment is exact)."""
    rows = textwrap.wrap(text, chars) or [""]
    g = VGroup(*[Text(r, font_size=size, color=color, weight=weight) for r in rows])
    return g.arrange(DOWN, aligned_edge=align, buff=0.12)


def _content(show, chars, size):
    """A key point's display part: str -> wrapped text; Mobject as is;
    list -> its items stacked (e.g. a sentence over an equation)."""
    if isinstance(show, str):
        return _lines(show, chars, size)
    if isinstance(show, (list, tuple)):
        return VGroup(*[_content(x, chars, size) for x in show]
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
    return show


def _point(show, chars, size, accent):
    c = _content(show, chars, size)
    dot = Dot(radius=0.07, color=accent)
    p = VGroup(dot, c).arrange(RIGHT, aligned_edge=UP, buff=0.28)
    dot.shift(DOWN * 0.1)
    return p


def _norm(items):
    """items: 'text' | (show, say) | (show,)  ->  [(show, say)]"""
    out = []
    for it in items:
        if isinstance(it, tuple) and len(it) == 2:
            out.append(it)
        else:
            out.append((it, it if isinstance(it, str) else None))
    return out


def _panel(heading, shows, chars, size, accent, dim, maxh, maxw, head_color=None):
    """Heading + key points stacked (left aligned).  Returns (panel, heading, points).
    All points start dimmed."""
    pts = VGroup(*[_point(s, chars, size, accent) for s in shows])
    pts.arrange(DOWN, aligned_edge=LEFT, buff=0.5)
    head = None
    parts = [pts]
    if heading:
        head = Text(heading, font_size=30, weight=BOLD, color=head_color or accent)
        parts = [head, pts]
    panel = VGroup(*parts).arrange(DOWN, aligned_edge=LEFT, buff=0.6)
    if panel.height > maxh:
        panel.scale_to_fit_height(maxh)
    if panel.width > maxw:
        panel.scale_to_fit_width(maxw)
    for p in pts:
        p.set_opacity(dim)
    return panel, head, pts


def _walk(self, pts, items, dim, settle=0.4):
    """One beat per key point: point k goes solid while its narration plays; the
    previous one dims again as the next begins; the last dims at the end."""
    hi = lambda k: pts[k].animate.set_opacity(1.0)
    lo = lambda k: pts[k].animate.set_opacity(dim)
    for k, (_, say) in enumerate(items):
        anims = [hi(k)] + ([lo(k - 1)] if k else [])
        if say:
            self.beat(say, *anims)
        else:
            self.play(*anims, run_time=0.6)
    self.play(lo(len(items) - 1), run_time=settle)
    if hasattr(self, "_t"):
        self._t += settle

def clear_all(self):
    """Clear the screen of all mobjects, but keep the caption off."""
    if hasattr(self, "caption_off"):
        self.caption_off()
    if self.mobjects:
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        if hasattr(self, "_t"):
            self._t += 0.8

def opening(self, title, author, caption=None, logo=LOGO, unit=None,
            chapter=None, key_points=None, key_heading="In this video", dim=0.4, logo_height=0.6, logo_plate=False, fade_in=1.4, hold=None, fade_out=0.8, accent=ACCENT):
    """Title screen: fades in, (narrates the key points), holds, fades out.

    title       big title text           author   shown at the bottom
    caption     one line under the title (what this video is about)
    logo        path to an SVG or PNG (top left); default LOGO, None for no logo;
                logo_plate=True puts it on a light plate
    unit        e.g. "Unit 2: Gravity"   chapter  "4.2" -> "Chapter 4 · Section 4.2"
    key_points  list of (shown text, narration) for the right-hand panel; all
                are visible but dimmed, and each goes solid white while its
                narration plays.  A plain string is both shown and spoken.
    hold        seconds to hold at the end (default 3 s, or 0.8 s with key points)
    """
    fw, fh = config.frame_width, config.frame_height
    kp = _norm(key_points) if key_points else []
    if hold is None:
        hold = 0.8 if kp else 3.0
    cx = -fw / 4 if kp else 0.0                    # centre of the left block
    items = []

    lg = None
    if logo:
        lg = _logo(logo, logo_height, logo_plate).to_corner(UL, buff=0.5)
        items.append(lg)

    meta = []
    if unit:
        meta.append(Text(unit, font_size=26, color=GREY_A))
    if chapter:
        meta.append(Text(_chapter_text(chapter), font_size=24, color=GREY_B))
    if meta:
        mg = VGroup(*meta).arrange(DOWN, aligned_edge=RIGHT, buff=0.12)
        if kp:
            mg.move_to([-0.7 - mg.width / 2, 3.2, 0])
            if lg is not None and mg.get_left()[0] < lg.get_right()[0] + 0.3:
                # not enough room beside the logo: put the lines under it instead
                mg.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
                mg.next_to(lg, DOWN, aligned_edge=LEFT, buff=0.2)
        else:
            mg.to_corner(UR, buff=0.5)
        items.append(mg)

    wrap = 20 if kp else 34
    t = _lines(title, wrap, 54, weight=BOLD, align=ORIGIN)
    block = [_fit(t, fw / 2 - 1.4 if kp else fw - 2.4),
             Line(LEFT * 1.3, RIGHT * 1.3, color=accent, stroke_width=4)]
    if caption:
        block.append(_fit(_lines(caption, 30 if kp else 60, 28, GREY_B, align=ORIGIN),
                          fw / 2 - 1.4 if kp else fw - 3.0))
    mid = VGroup(*block).arrange(DOWN, buff=0.4).move_to([cx, 0.3, 0])
    items.append(mid)
    if author:
        items.append(Text(author, font_size=32, color=WHITE).move_to([cx, -3.0, 0]))

    pts = None
    if kp:
        items.append(Line([0, -3.2, 0], [0, 3.2, 0], color=GREY_D, stroke_width=1.5))
        panel, head, pts = _panel(key_heading, [s for s, _ in kp], 26, 28, accent, dim,
                                  maxh=6.2, maxw=fw / 2 - 1.1)
        panel.move_to([0, 0, 0]).align_to([0.8, 0, 0], LEFT)
        items.append(panel)

    start = getattr(self, "_t", 0.0)
    self.play(LaggedStart(*[FadeIn(m, shift=0.12 * UP) for m in items], lag_ratio=0.2,
                          run_time=fade_in))
    if hasattr(self, "_t"):
        self._t = start + fade_in
    if kp:
        _walk(self, pts, kp, dim)
    self.wait(hold)
    if hasattr(self, "_t"):
        self._t += hold
    self.clear_all()


def recap(self, items, heading="Key points", dim=0.4, fade=0.8,
            hold=1.0, accent=ACCENT):
    """Closing key-points slide, same grey / solid behavior as the title card.

    items   [(shown, narration), ...]  `shown` can be text, an equation
            (MathTex with your colors), or a list such as ["text", MathTex(...)]
            to stack a sentence over an equation.  Colors in equations are kept:
            dimming changes opacity, not color.
    """
    kp = _norm(items)
    if hasattr(self, "caption_off"):
        self.caption_off()

    self.clear_all()

    panel, head, pts = _panel(heading, [s for s, _ in kp], 62, 32, accent, dim,
                              maxh=6.2, maxw=config.frame_width - 1.6)
    panel.move_to([0, 0.15, 0])
    self.play(FadeIn(panel, shift=0.1 * UP), run_time=fade)
    if hasattr(self, "_t"):
        self._t += fade
    _walk(self, pts, kp, dim)
    self.wait(hold)
    if hasattr(self, "_t"):
        self._t += hold
    self.caption_off()
    self.play(FadeOut(panel), run_time=fade)
    if hasattr(self, "_t"):
        self._t += fade


def closing(self, logo=None, voice="auto", year=None,
            owner="Adelaide University", extra_credits=(),
            logo_height=1.6, logo_plate=False,
            credit_hold=4.0, logo_hold=3.0, fade=1.0):
    """Credits, then the logo with a copyright line, then fade to black.

    voice          the narration service named in the credits.  "auto" (default)
                   = the service actually used for this render (no line if it
                   was rendered silent); a string names it yourself; None omits it
    year           copyright year; None = this year (pass it explicitly so a
                   re-render next year does not change it)
    owner          copyright holder
    extra_credits  more lines of text, shown under the standard credits
    """
    if year is None:
        year = datetime.date.today().year
    if voice == "auto":
        voice = self.voice_credit() if hasattr(self, "voice_credit") else None
    if hasattr(self, "caption_off"):
        self.caption_off()
    if self.mobjects:
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)

    lines = [MarkupText("This video was created using <i>manim</i>, a Python package "
                        "for mathematical animation.", font_size=28, color=GREY_A)]
    if voice:
        lines.append(Text(f"Narration was created using {voice}.", font_size=28,
                          color=GREY_A))
    for s in extra_credits:
        lines.append(Text(s, font_size=26, color=GREY_B))
    credits = VGroup(*[_fit(l, config.frame_width - 2.4) for l in lines]
                     ).arrange(DOWN, buff=0.35)
    self.play(FadeIn(credits, shift=0.1 * UP), run_time=fade)
    self.wait(credit_hold)
    self.play(FadeOut(credits), run_time=fade)

    closing = []
    if logo:
        closing.append(_logo(logo, logo_height, logo_plate))
    closing.append(Text(f"© {year} {owner}", font_size=26, color=GREY_B))
    cg = Group(*closing).arrange(DOWN, buff=0.4)
    self.play(FadeIn(cg), run_time=fade)
    self.wait(logo_hold)

    black = Rectangle(width=config.frame_width + 1, height=config.frame_height + 1,
                      fill_color=BLACK, fill_opacity=1, stroke_width=0).set_z_index(100)
    self.play(FadeIn(black), run_time=1.5)
    self.wait(0.5)
