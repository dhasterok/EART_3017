"""
Reveal an equation term by term, in an order you choose.

    reveal(eq, order=[...], rest="first")        ONE animation (staggered fade-in)
    reveal_steps(eq, order=[...], rest="first")  a list of steps for beat_seq()

`eq` must be split into parts, because each part is one "term":

    eq = MathTex(r"\\phi^2", r"=", r"\\sum", r"(", r"y_i", r"-", r"\\hat y_i", r")", r"^2")

`order` lists what to reveal, in the order it should appear.  Each entry is

    4                an index into eq (negative counts from the end)
    r"\\hat y_i"      the part whose tex is exactly this string (all matches)
    slice(2, 4)      a range of parts, shown together
    (2, 3)           a tuple/list = these appear TOGETHER, as one step

Terms you do not list ("the rest": equals signs, brackets, operators ...) are
shown together as ONE step, first (rest="first", the default) or last
(rest="last").

Each term fades in while sliding a short distance from the left, like writing
left to right.  shift=None turns the slide off; shift=UP*0.15 slides from below.
"""
from manim import *


def _indices(eq, key):
    parts = list(eq)
    n = len(parts)
    if isinstance(key, bool):
        raise TypeError("order entries must be int, str, slice or a group of those")
    if isinstance(key, int):
        if not -n <= key < n:
            raise IndexError(f"part {key} out of range: eq has {n} parts")
        return [key % n]
    if isinstance(key, slice):
        return list(range(n))[key]
    if isinstance(key, str):
        hit = [i for i, p in enumerate(parts) if getattr(p, "tex_string", None) == key]
        if not hit:
            have = [getattr(p, "tex_string", "?") for p in parts]
            raise ValueError(f"no part of eq has tex {key!r}.  Parts are: {have}")
        return hit
    if isinstance(key, (list, tuple)):
        out = []
        for k in key:
            out.extend(_indices(eq, k))
        return out
    raise TypeError(f"cannot use {key!r} in order")


def _groups(eq, order, rest):
    n = len(eq)
    if n < 2:
        raise ValueError("eq has only one part.  Split it, e.g. "
                         "MathTex(r'a', r'=', r'b'), so terms can be revealed separately.")
    groups, used = [], set()
    for key in (order or []):
        g = _indices(eq, key)
        dup = used.intersection(g)
        if dup:
            raise ValueError(f"part(s) {sorted(dup)} listed twice in order")
        used.update(g)
        groups.append(g)
    left = [i for i in range(n) if i not in used]
    if left:
        if rest == "first":
            groups.insert(0, left)
        elif rest == "last":
            groups.append(left)
        else:
            raise ValueError("rest must be 'first' or 'last'")
    return groups


class _Reveal(AnimationGroup):
    """AnimationGroup that hands the parts back to `eq` when it finishes, so
    that FadeOut(eq), eq.animate..., etc. work on the whole equation afterwards."""

    def __init__(self, *anims, regroup=None, **kw):
        super().__init__(*anims, **kw)
        self._regroup = regroup

    def clean_up_from_scene(self, scene):
        super().clean_up_from_scene(scene)
        if self._regroup is not None:
            for p in self._regroup:
                scene.remove(p)
            scene.add(self._regroup)


def _fade(eq, g, shift):
    return AnimationGroup(*[FadeIn(eq[i], shift=shift) for i in g])


def reveal(eq, order=None, rest="first", lag_ratio=0.6, shift=0.15 * RIGHT,
           run_time=None):
    """One animation: the groups fade in one after another.  lag_ratio sets the
    overlap (0 = strictly one after another, 1 = all together).  The duration is
    run_time, or whatever self.play / beat() gives it."""
    gs = _groups(eq, order, rest)
    kw = {} if run_time is None else {"run_time": run_time}
    return _Reveal(*[_fade(eq, g, shift) for g in gs], lag_ratio=lag_ratio,
                   regroup=eq, **kw)


def reveal_steps(eq, order=None, rest="first", shift=0.15 * RIGHT):
    """A list of single-animation steps (one per group) for beat_seq(), so the
    narration can be shared out between the terms:

        self.beat_seq("text ...", reveal_steps(eq, order=[...]))
    """
    gs = _groups(eq, order, rest)
    steps = []
    for k, g in enumerate(gs):
        last = k == len(gs) - 1
        steps.append([_Reveal(_fade(eq, g, shift), regroup=eq if last else None)])
    return steps
