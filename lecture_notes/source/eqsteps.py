"""
Algebra the way it is done on a board: nothing dissolves into something else.

    Rearr(a, b, slides=[(i, j), ...], copies=[([m, ...], [j, ...]), ...], defer=[j, ...])

takes equation `a` (a MathTex built from parts) to equation `b`:

  slides   a[i] SLIDES to the place of b[j]  (the two parts must be the same TeX, so it
           is literally the same symbol moving; the size is matched if the fit differs)
  copies   copies of the mobjects `m` (e.g. parts of a definition elsewhere on screen)
           SLIDE into the places b[j]  -> substitution
  defer    parts of b that stay invisible for now; show them later with
           b[j].animate.set_opacity(1)  (or reveal(b, j))
  anything in `a` that is not slid fades out; anything in `b` that was not slid/copied/
  deferred fades in.

When the animation finishes `a` has been replaced by `b` on stage, so the next Rearr
can start from `b`.

Helpers:  label(text)   yellow operation label,   op_under(part, text)  the operation
written under a term (both sides of an equation),   cross(m)   cross something out.
"""
from manim import *
from gp3a_colors import P


def _same(x, y):
    return getattr(x, "tex_string", None) == getattr(y, "tex_string", None)


class Rearr(AnimationGroup):
    def __init__(self, a, b, slides=(), copies=(), defer=(), run_time=1.5, **kw):
        a = a if a is not None else VGroup()
        anims, used_a, used_b = [], set(), set()
        self._copies = []
        for i, j in slides:
            if not _same(a[i], b[j]):
                raise ValueError(f"slide {i}->{j}: '{a[i].tex_string}' is not '{b[j].tex_string}'; "
                                 "use fade out / fade in for a different expression")
            used_a.add(i); used_b.add(j)
            r = b[j].width / max(a[i].width, 1e-6)
            tgt = b[j].get_center()
            anims.append(a[i].animate.scale(r).move_to(tgt).build() if abs(r - 1) > 0.01
                         else a[i].animate.move_to(tgt).build())
        for srcs, dsts in copies:
            for m, j in zip(srcs, dsts):
                c = m.copy()
                self._copies.append(c)
                used_b.add(j)
                r = b[j].width / max(m.width, 1e-6)
                anims.append(c.animate.scale(r).move_to(b[j].get_center()).build())
        for j in defer:
            used_b.add(j)
            b[j].set_opacity(0)
        for i in range(len(a)):
            if i not in used_a:
                anims.append(FadeOut(a[i]))
        for j in range(len(b)):
            if j not in used_b:
                anims.append(FadeIn(b[j]))
        self._a, self._b = a, b
        super().__init__(*anims, run_time=run_time, **kw)

    def _setup_scene(self, scene):
        scene.add(*self._copies)
        super()._setup_scene(scene)

    def clean_up_from_scene(self, scene):
        super().clean_up_from_scene(scene)
        scene.remove(self._a, *self._a.submobjects, *self._b.submobjects, *self._copies)
        scene.add(self._b)


def reveal(b, *js, run_time=None):
    """Animations that show deferred parts b[j]."""
    return [b[j].animate.set_opacity(1) for j in js]


def label(text, y=2.2, x=2.5, color=None, size=30):
    return Tex(text, color=color or P.a[0], font_size=size).move_to([x, y, 0])


def op_under(part, text, color=None, size=30, buff=0.35):
    return MathTex(text, color=color or P.a[0], font_size=size).next_to(part, DOWN, buff=buff)


def cross(m, color=None, w=5):
    return Cross(m, stroke_color=color or P.a[0], stroke_width=w, scale_factor=1.0)


def glyph_cross(g, color=None, w=4):
    return Line(g.get_corner(DL), g.get_corner(UR), color=color or P.a[0], stroke_width=w)


def sub_arrow(src, dst, color=None, angle=-PI / 2.6, from_dir=UP, to_dir=DOWN):
    color = color or P.a[0]
    p, q = src.get_critical_point(from_dir), dst.get_critical_point(to_dir)
    return CurvedArrow(p + from_dir * 0.08, q + to_dir * 0.08, angle=angle, color=color,
                       stroke_width=3, tip_length=0.18)
