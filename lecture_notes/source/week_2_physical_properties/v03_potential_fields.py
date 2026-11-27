"""
Video 3 -- Potential fields: from a gradient to Poisson's equation
                                          (course notes: Chapter 3, Box 3.1, Table 3.1)

    PALETTE=kingfisher AUDIO=0 manim -ql week_1_basics/v03_potential_fields.py PotentialFields
    ACTS=3,4 PALETTE=kingfisher AUDIO=0 manim -ql ...      # render only some acts while editing
                                                           # (open, 1 ... 6, recap)

Story  (every derivation starts by saying what it is for)
-----
  1. hook      borehole through three rocks: where does T change fastest?  (the insulator)
  2. scalar -> vector     the gradient turns a potential map into a vector field
  3. why a gradient       path independence of work  ->  F = -grad(phi)  ->  J = -k grad(phi)
  4. conservation         bookkeeping on a small box  ->  dRho/dt = -div J + s  ->  div J = s
  5. combine              substitute, k out, Laplacian  ->  Poisson / Laplace
  6. Table 3.1            the same three equations wear different symbols in every field

Roles (kingfisher slots)
------------------------
    C_J   = P.ink[0]  blue     flux / force / field: the vector fields (J, F, g, B, E, q share it)
    C_PHI = P.ink[2]  magenta  the potential phi
    C_K   = P.ink[4]  orange   the material property k
    C_S   = P.ink[3]  coral    the source s
    C_RHO = P.ink[5]  tan      stored density of the conserved quantity
    C_HI  = P.a[0]    accent   one thing at a time that we want you to look at
Caution (kingfisher): c0/c1 and c4/accent[1] collapse for red-green color blindness.

Numbers quoted in the narration are checked below.
"""
import sys, os, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # lecture_notes/source
from lecture_base import *
from eqsteps import *
from scipy.interpolate import RegularGridInterpolator
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- roles ------------------------------------------------------------------
C_J = P.ink[0]
C_PHI = P.ink[2]
C_K = P.ink[4]
C_S = P.ink[3]
C_RHO = P.ink[5]
C_HI = P.a[0]
C_GEO = P.dim

W = lambda w: (None, w)                         # a pause of relative length w


# =============================================================================
# helpers
# =============================================================================
def recolor_frac(part, top=None, bottom=None):
    """Color the numerator / denominator of a \\frac part (the bar is left alone)."""
    subs = list(part.submobjects)
    if len(subs) < 3:
        return
    bar = max(subs, key=lambda m: m.width / max(m.height, 1e-6))
    yb = bar.get_center()[1]
    for m in subs:
        if m is bar:
            continue
        c = top if m.get_center()[1] > yb else bottom
        if c is not None:
            m.set_color(c)


class Eq(MathTex):
    """An equation built from named parts:  Eq([(key, tex, color), ...])
    `color` is a hex string, None, or (top, bottom) for a \\frac part."""
    def __init__(self, spec, size=32, x=None, y=None, maxw=None):
        texs, cols, keys = [], [], {}
        for n, it in enumerate(spec):
            k, t, *c = it
            if k:
                assert k not in keys, f"duplicate key {k!r}"
                keys[k] = n
            texs.append(t)
            cols.append(c[0] if c else None)
        super().__init__(*texs, font_size=size)
        self.k = keys
        for i, c in enumerate(cols):
            if c is None:
                continue
            if isinstance(c, tuple):
                recolor_frac(self[i], *c)
            else:
                self[i].set_color(c)
        if maxw:
            fit(self, maxw)
        if x is not None:
            self.move_to([x, y, 0])

    def p(self, *keys):
        """the parts `keys` as one group"""
        return VGroup(*[self[self.k[k]] for k in keys])

    def F(self, *keys):
        """FadeIn animations for the parts `keys`"""
        return [FadeIn(self[self.k[k]]) for k in keys]


def merge(**eqs):
    """Several equations as ONE group of parts, so a single Rearr can move parts of all of them.
    Keys become 'name.key'.  Put the result on stage with scene.add(...) after removing the originals."""
    parts, k = [], {}
    for n, e in eqs.items():
        for key, i in e.k.items():
            k[f"{n}.{key}"] = len(parts) + i
        parts += list(e.submobjects)
    g = VGroup(*parts)
    g.k = k
    g.p = lambda *keys: VGroup(*[g[g.k[q]] for q in keys])
    return g


def RR(a, b, s=(), c=(), d=(), rt=1.5):
    """Rearr by key.   s: key or (key_a, key_b) to slide;  c: ([mobjects], [keys in b]) copies that slide in;
    d: keys of b that stay hidden for now."""
    slides = []
    for it in s:
        ka, kb = (it, it) if isinstance(it, str) else it
        slides.append((a.k[ka], b.k[kb]))
    copies = [(list(src), [b.k[q] for q in keys]) for src, keys in c]
    return Rearr(a, b, slides=slides, copies=copies, defer=[b.k[q] for q in d], run_time=rt)


def clear(scene, t=0.8):
    scene.play(*scene.wipe(), run_time=t)
    scene._t += t


def note(t, y, x=0.0, size=28, color=None):
    return Tex(t, color=color or C_HI, font_size=size).move_to([x, y, 0])


def tag(text):
    return Text(text, font_size=22, color=P.dim).to_corner(UL, buff=0.25)


def goal(text, x=0.0, y=3.5, size=30):
    """The purpose of the derivation that follows, in the accent color."""
    return Tex(r"\textbf{Goal:} " + text, color=C_HI, font_size=size).move_to([x, y, 0])


def bold_sign(m):
    return m


# =============================================================================
# a scalar field to play with (potential), its gradient and its contours
# =============================================================================
def phi_fn(u, v):
    return (1.0 * np.exp(-((u + 0.38) ** 2 + (v - 0.32) ** 2) / 0.15)
            + 0.75 * np.exp(-((u - 0.48) ** 2 + (v + 0.38) ** 2) / 0.10)
            + 0.18 * (u + 1) / 2)


class FieldMap:
    """The potential on a square panel of half-size H centred at (cx, cy); (u, v) in [-1, 1]."""
    def __init__(self, cx, cy, H, n=241):
        self.cx, self.cy, self.H = cx, cy, H
        self.u = np.linspace(-1, 1, n)
        U, V = np.meshgrid(self.u, self.u)
        self.PHI = phi_fn(U, V)
        dPv, dPu = np.gradient(self.PHI, self.u, self.u)
        self._gu = RegularGridInterpolator((self.u, self.u), dPu)      # arrays are [v, u]
        self._gv = RegularGridInterpolator((self.u, self.u), dPv)
        self.U, self.V = U, V

    def pt(self, u, v):
        return np.array([self.cx + self.H * u, self.cy + self.H * v, 0.0])

    def phi(self, u, v):
        return float(phi_fn(u, v))

    def grad(self, u, v):
        return float(self._gu([[v, u]])[0]), float(self._gv([[v, u]])[0])

    def image(self):
        return heat_image(self.PHI, self.PHI.min(), self.PHI.max(), height=2 * self.H) \
            .move_to([self.cx, self.cy, 0])

    def frame(self):
        return Rectangle(width=2 * self.H, height=2 * self.H, stroke_color=P.dim, stroke_width=2) \
            .move_to([self.cx, self.cy, 0])

    def _segs(self, levels):
        fig = plt.figure()
        ax = fig.add_subplot(111)
        cs = ax.contour(self.U, self.V, self.PHI, levels=levels)
        out = [[np.array(s) for s in segs] for segs in cs.allsegs]
        plt.close(fig)
        return out

    def contours(self, levels=None, color=None, width=1.4, opacity=0.55):
        levels = np.linspace(0.08, 1.0, 13) if levels is None else levels
        g = VGroup()
        for segs in self._segs(levels):
            for s in segs:
                if len(s) < 3:
                    continue
                pts = np.column_stack([self.cx + self.H * s[:, 0], self.cy + self.H * s[:, 1],
                                       np.zeros(len(s))])
                g.add(VMobject(stroke_color=color or P.text, stroke_width=width, stroke_opacity=opacity)
                      .set_points_as_corners(pts))
        return g

    def level_curve(self, uv, color=None, width=5):
        """the contour of the potential that passes through (u, v)"""
        lev = self.phi(*uv)
        best, bd = None, 1e9
        for s in self._segs([lev])[0]:
            d = np.min(np.hypot(s[:, 0] - uv[0], s[:, 1] - uv[1]))
            if d < bd:
                best, bd = s, d
        pts = np.column_stack([self.cx + self.H * best[:, 0], self.cy + self.H * best[:, 1],
                               np.zeros(len(best))])
        return VMobject(stroke_color=color or C_HI, stroke_width=width).set_points_as_corners(pts)

    def arrows(self, n, scale, sign=+1, maxlen=0.5, color=None, margin=0.88, minlen=0.07):
        """arrows of sign * grad(phi) on an n x n grid; length = scale * |grad|, clipped at maxlen"""
        g = VGroup()
        for uu in np.linspace(-margin, margin, n):
            for vv in np.linspace(-margin, margin, n):
                gu, gv = self.grad(uu, vv)
                L = np.hypot(gu, gv)
                if L * scale < minlen:
                    continue
                ln = min(L * scale, maxlen)
                d = np.array([gu, gv, 0.0]) / L * sign
                c = self.pt(uu, vv)
                g.add(Arrow(c - d * ln / 2, c + d * ln / 2, buff=0, color=color or C_J, stroke_width=3.2,
                            tip_length=0.13, max_tip_length_to_length_ratio=0.5))
        return g

    def colorbar(self, x, height):
        bar = heat_image(np.tile(np.linspace(0, 1, 128)[:, None], (1, 10)), 0, 1, height=height)
        bar.move_to([x, self.cy, 0])
        lo = Tex("low", font_size=22, color=P.dim).next_to(bar, DOWN, buff=0.08)
        hi = Tex("high", font_size=22, color=P.dim).next_to(bar, UP, buff=0.08)
        return Group(bar, lo, hi)


def poisson_solve(sfun, n=81, k=1.0):
    """-k laplacian(phi) = s on the unit square, phi = 0 on the boundary (finite differences)."""
    h = 1.0 / (n - 1)
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x)
    S = sfun(X, Y)
    m = n - 2
    T = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(m, m))
    I = sp.identity(m)
    A = (sp.kron(I, T) + sp.kron(T, I)) / h ** 2 * k
    rhs = S[1:-1, 1:-1].ravel()
    ph = np.zeros((n, n))
    ph[1:-1, 1:-1] = spl.spsolve(A.tocsc(), rhs).reshape(m, m)
    return x, S, ph


# ---- checks (run every time the file is imported) -------------------------------
_Q = 0.060                                                  # W m^-2
_KS = [3.5, 1.5, 2.8]                                       # sandstone, shale, granite  [W m^-1 K^-1]
_GR = [1e3 * _Q / k for k in _KS]                           # K / km
assert [round(g) for g in _GR] == [17, 40, 21]              # "about seventeen, forty and twenty-one"
assert np.argmax(_GR) == 1                                  # steepest gradient: the shale, the worst conductor
_TB = np.cumsum([15.0] + _GR)                               # temperature at 0, 1, 2, 3 km

_fm = FieldMap(0, 0, 1)
_g0 = _fm.grad(0.0, 0.0)
assert abs(np.hypot(*_g0) - 1.0) < 0.02 and abs(_g0[0]) > 0.5 and abs(_g0[1]) > 0.5   # probe: both components matter
# the gradient is perpendicular to the contour through the probe (checked on the grid)
_t = np.array([-_g0[1], _g0[0]]) / np.hypot(*_g0) * 0.01
assert abs(_fm.phi(_t[0], _t[1]) - _fm.phi(0, 0)) < 5e-4
_xs, _S, _ph = poisson_solve(lambda X, Y: 60 * (np.exp(-((X - .3) ** 2 + (Y - .5) ** 2) / .004)
                                                  - np.exp(-((X - .7) ** 2 + (Y - .5) ** 2) / .004)))
_dx = _xs[1] - _xs[0]
_lap = (_ph[2:, 1:-1] + _ph[:-2, 1:-1] + _ph[1:-1, 2:] + _ph[1:-1, :-2] - 4 * _ph[1:-1, 1:-1]) / _dx ** 2
assert np.allclose(-_lap, _S[1:-1, 1:-1], atol=1e-6 * np.abs(_S).max())   # the solver does solve Poisson


# =============================================================================
class PotentialFields(Lecture):
    AUDIO = None          # None: follow the AUDIO env var (AUDIO=0 -> silent, timed from word count)

    def hold(self, s):
        """a pause for the student to think (counted in the narration clock)"""
        self.wait(s)
        self._t += s

    # =========================================================================
    def script(self):
        on = [a.strip() for a in os.environ.get("ACTS", "open,1,2,3,4,5,6,recap").split(",")]
        if "open" in on:
            self.opening("Potential fields", "Derrick Hasterok", caption="",
                         unit="Potential Fields: Foundations", chapter="3",
                         key_points=[("A potential holds a whole vector field",
                                      "The gradient of a scalar potential gives the flux or force "
                                      "at every point."),
                                     ("Conservation constrains the field",
                                      "Conservation of mass, energy or charge ties the divergence of "
                                      "that flux to the sources."),
                                     ("One equation, many fields",
                                      "Combine the two and we get Poisson's equation, which governs "
                                      "gravity, magnetics, electrostatics, heat flow and groundwater.")])
        for n, f in [("1", self.act1), ("2", self.act2), ("3", self.act3), ("4", self.act4),
                     ("5", self.act5), ("6", self.act6)]:
            if n in on:
                f()
        if "recap" in on:
            self.finale()
        self.finish("v03_PotentialFields", "Potential fields", "Derrick Hasterok")

    # =========================================================================
    # 1. hook: the borehole
    # =========================================================================
    def act1(self):
        Y0, U = 2.45, 1.55
        XC, WC, XB = -4.9, 2.6, -3.95
        names = [("Sandstone", P.c[5], 0.50), ("Shale", P.dim, 0.40), ("Granite", P.c[1], 0.45)]
        yz = lambda z: Y0 - U * z
        xT = lambda T: -2.2 + 0.08 * T
        T_of = lambda z: float(np.interp(z, [0, 1, 2, 3], _TB))

        rects, nm, kk, arrs = VGroup(), VGroup(), VGroup(), VGroup()
        for i, ((n_, col, op), k) in enumerate(zip(names, _KS)):
            ym = yz(i + 0.5)
            rects.add(Rectangle(width=WC, height=U, stroke_width=1.5, stroke_color=P.dim,
                                fill_color=col, fill_opacity=op).move_to([XC, ym, 0]))
            nm.add(Text(n_, font_size=22, color=P.text).move_to([XC - 0.1, ym + 0.2, 0]))
            kk.add(MathTex(rf"k={k:g}", font_size=28, color=C_K).move_to([XC - 0.1, ym - 0.2, 0]))
            arrs.add(Arrow([XC - 1.05, ym - 0.4, 0], [XC - 1.05, ym + 0.4, 0], buff=0, color=C_J,
                           stroke_width=6, tip_length=0.2))
        borehole = Line([XB, Y0 + 0.2, 0], [XB, yz(3), 0], color=P.emph, stroke_width=3)
        ticks = VGroup(*[Tex(str(z), font_size=22, color=P.dim).move_to([XC - WC / 2 - 0.3, yz(z), 0])
                         for z in range(4)])
        zlab = Tex("depth (km)", font_size=22, color=P.dim).move_to([XC - WC / 2 - 0.3, Y0 + 0.5, 0])
        qlab = MathTex(r"q = 60\ \mathrm{mW\,m^{-2}}", font_size=28, color=C_J).move_to([XC, Y0 + 1.0, 0])
        kunit = MathTex(r"k\ \text{in}\ \mathrm{W\,m^{-1}K^{-1}}", font_size=22, color=P.dim) \
            .move_to([XC, yz(3) - 0.35, 0])

        # the temperature plot
        ax = VGroup(Line([xT(0), Y0 + 0.12, 0], [xT(100), Y0 + 0.12, 0], color=P.dim, stroke_width=2),
                    Line([xT(0), Y0 + 0.12, 0], [xT(0), yz(3), 0], color=P.dim, stroke_width=2))
        for T in (0, 25, 50, 75, 100):
            ax.add(Line([xT(T), Y0 + 0.12, 0], [xT(T), Y0 + 0.2, 0], color=P.dim, stroke_width=2))
            ax.add(Tex(str(T), font_size=22, color=P.dim).move_to([xT(T), Y0 + 0.42, 0]))
        ax.add(Tex(r"temperature ($^\circ$C)", font_size=24, color=P.dim).move_to([xT(50), Y0 + 0.85, 0]))
        bounds = VGroup(*[DashedLine([XC + WC / 2, yz(z), 0], [xT(100), yz(z), 0], color=P.dim, stroke_width=1.5,
                                     dash_length=0.12) for z in (1, 2, 3)])
        prompt = Tex(r"Where does the temperature change fastest with depth?", font_size=30, color=C_HI) \
            .move_to([1.8, -3.0, 0])
        qm = Text("?", font_size=110, color=C_HI).move_to([1.4, 0.2, 0])

        zt = ValueTracker(0.0)

        def trace():
            z = max(zt.get_value(), 1e-3)
            zs = [0.0] + [q for q in (1, 2) if q < z] + [z]
            pts = [[xT(T_of(q)), yz(q), 0] for q in zs]
            return VMobject(stroke_color=C_PHI, stroke_width=5).set_points_as_corners(pts)

        tr = always_redraw(trace)
        dp = always_redraw(lambda: Dot([xT(T_of(zt.get_value())), yz(zt.get_value()), 0], radius=0.09, color=C_HI))
        dc = always_redraw(lambda: Dot([XB, yz(zt.get_value()), 0], radius=0.09, color=C_HI))

        slopes = VGroup()
        for i, g in enumerate(_GR):
            zm = i + 0.5
            slopes.add(MathTex(rf"{g:.0f}\ \mathrm{{K\,km^{{-1}}}}", font_size=26,
                               color=C_HI if i == 1 else P.text)
                       .move_to([xT(T_of(zm)) + 1.15, yz(zm), 0]))
        eq = Eq([("l", r"\frac{dT}{dz}", (C_PHI, None)), ("eq", "="), ("r", r"\frac{q}{k}", (C_J, C_K))],
                size=38, x=1.8, y=-3.0)
        eqw = Tex(r"gradient $=$ flux $\div$ conductivity", font_size=26, color=P.dim).move_to([5.0, -3.0, 0])

        self.beat_seq("Lower a thermometer down a borehole that passes through three rocks: sandstone, "
                      "shale, and granite. Heat is flowing steadily upward through all of them, the same amount "
                      "of heat per second through every square meter of every layer. We'll say it is sixty "
                      "milliwatts per square meter.",
                      [[FadeIn(rects), FadeIn(nm), FadeIn(ticks), FadeIn(zlab), Create(borehole)],
                       [*[GrowArrow(a) for a in arrs], FadeIn(qlab)], W(1.5)], frac=0.9)
        self.beat_seq("The rocks differ in thermal conductivity, k. Sandstone conducts heat well, shale "
                      "poorly, and granite sits in between.",
                      [[FadeIn(kk), FadeIn(kunit)], W(1.5)], frac=0.9)
        self.beat_seq("Here is a question. As the thermometer descends, in which layer does the "
                      "temperature change fastest with depth? Pause the video, and make a prediction "
                      "before I show you.",
                      [[FadeIn(ax), FadeIn(bounds)], [FadeIn(prompt), FadeIn(qm)], W(2)], frac=0.9)
        self.hold(6)
        self.add(tr, dp, dc)
        self.beat_seq("Now watch the temperature profile as the thermometer goes down. It climbs gently "
                      "through the sandstone, steeply through the shale, and gently again through the granite. "
                      "The steepest gradient is in the poorest conductor, which surprises a lot of people.",
                      [[FadeOut(prompt), FadeOut(qm)],
                       [zt.animate(rate_func=linear).set_value(3.0)]], frac=0.95)
        self.beat_seq("The same heat has to get through every layer. A poor conductor needs a steep "
                      "temperature gradient to push that heat through, and a good conductor needs only a "
                      "gentle one. The gradients here are about seventeen, forty, and twenty-one degrees "
                      "per kilometer.",
                      [[FadeIn(slopes[i]) for i in range(3)], W(1),
                       [FadeIn(eq), FadeIn(eqw)], W(2)], frac=0.92)

        # ---- where we are going ----
        clear(self)
        pois = Eq([("lap", r"\nabla^2", C_J), ("phi", r"\phi", C_PHI), ("eq", "="), ("m", "-"),
                   ("sk", r"\frac{s}{k}", (C_S, C_K))], size=60, x=0, y=1.9)
        steps = VGroup()
        specs = [("1", "A gradient in the potential drives a flux, a vector field:",
                  [("J", r"\mathbf J", C_J), ("eq", "="), ("m", "-"), ("k", "k", C_K), ("n", r"\nabla", C_J),
                   ("p", r"\phi", C_PHI)]),
                 ("2", "Conservation of the stored quantity limits that flux:",
                  [("n", r"\nabla", C_J), ("c", r"\cdot"), ("J", r"\mathbf J", C_J), ("eq", "="),
                   ("s", "s", C_S)]),
                 ("3", "Put the two together: one equation for the potential alone.", None)]
        for n_, words, spec in specs:
            row = VGroup(Text(n_, font_size=30, color=C_HI), Tex(words, font_size=28))
            if spec:
                row.add(Eq(spec, size=32))
            row.arrange(RIGHT, buff=0.3)
            steps.add(row)
        steps.arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to([0, -0.6, 0])
        self.beat_seq("In this video we will work out exactly why. We will build, from first principles, one "
                      "equation for the potential, whether it is temperature, gravitational potential, "
                      "electric potential, or hydraulic head. We will state what we are trying to find "
                      "before each derivation, so that nothing arrives as magic.",
                      [[FadeIn(pois)], W(3)], frac=0.9)
        self.beat_seq("There are three steps. First, how a gradient in the potential produces a flux, which "
                      "is a vector field. Second, how conservation of the stored quantity limits that flux. "
                      "Third, we combine the two into the single equation above. Then we will see where it "
                      "turns up.",
                      [[FadeIn(steps[0])], [FadeIn(steps[1])], [FadeIn(steps[2])], W(1)], frac=0.9)
        clear(self)

    # =========================================================================
    # 2. scalar field -> vector field
    # =========================================================================
    def act2(self):
        fm = FieldMap(-3.3, -0.1, 2.6)
        heat, frame, cont = fm.image(), fm.frame(), fm.contours()
        bar = fm.colorbar(-0.2, 3.8)
        title = MathTex(r"\phi(x,y)", font_size=34, color=C_PHI).move_to([fm.cx, fm.cy + fm.H + 0.4, 0])
        p0 = (0.0, 0.0)
        g0 = np.array(fm.grad(*p0))
        AS = 1.25 / np.hypot(*g0)                       # screen units per unit gradient
        P0 = fm.pt(*p0)
        gx, gy = g0

        def vec(gu, gv, clip=1.7):
            v = AS * np.array([gu, gv, 0.0])
            L = np.hypot(v[0], v[1])
            return v if L <= clip else v / L * clip

        def arrow(a, b, color, w=5, dashed=False):
            if dashed:
                return DashedLine(a, b, color=color, stroke_width=3, dash_length=0.1)
            return Arrow(a, b, buff=0, color=color, stroke_width=w, tip_length=0.2,
                         max_tip_length_to_length_ratio=0.5)

        probe = Dot(P0, radius=0.09, color=C_HI)
        pl = Tex("P", font_size=26, color=C_HI).next_to(probe, DOWN + RIGHT, buff=0.06)
        ax_ = arrow(P0, P0 + np.array([AS * gx, 0, 0]), P.text)
        ay_ = arrow(P0, P0 + np.array([0, AS * gy, 0]), P.text)
        tot = arrow(P0, P0 + vec(gx, gy), C_J, 7)
        par = VGroup(DashedLine(P0 + np.array([AS * gx, 0, 0]), P0 + AS * np.array([gx, gy, 0]), color=P.dim,
                                stroke_width=2.5, dash_length=0.08),
                     DashedLine(P0 + np.array([0, AS * gy, 0]), P0 + AS * np.array([gx, gy, 0]), color=P.dim,
                                stroke_width=2.5, dash_length=0.08))
        tl = Eq([("n", r"\nabla", C_J), ("p", r"\phi", C_PHI)], size=32).next_to(tot.get_end(), UP + LEFT, buff=0.05)

        G = Eq([("n", r"\nabla", C_J), ("phi", r"\phi", C_PHI), ("eq", "="),
                ("tx", r"\frac{\partial\phi}{\partial x}", (C_PHI, None)), ("ux", r"\hat{\mathbf x}", C_J),
                ("p1", "+"),
                ("ty", r"\frac{\partial\phi}{\partial y}", (C_PHI, None)), ("uy", r"\hat{\mathbf y}", C_J),
                ("p2", "+"),
                ("tz", r"\frac{\partial\phi}{\partial z}", (C_PHI, None)), ("uz", r"\hat{\mathbf z}", C_J)],
               size=32, maxw=6.9, x=3.6, y=2.3)

        eqpot = fm.level_curve(p0)
        # right angle between the tangent and the gradient
        gh = g0 / np.hypot(*g0)
        th = np.array([-gh[1], gh[0], 0.0])
        sq = VGroup(Line(P0 + 0.28 * np.array([gh[0], gh[1], 0]), P0 + 0.28 * np.array([gh[0], gh[1], 0]) + 0.28 * th,
                         color=C_HI, stroke_width=3),
                    Line(P0 + 0.28 * th, P0 + 0.28 * th + 0.28 * np.array([gh[0], gh[1], 0]), color=C_HI,
                         stroke_width=3))
        n1 = Tex(r"The gradient is \textbf{perpendicular} to the line of constant $\phi$.", font_size=26,
                 color=P.text).move_to([3.6, 0.9, 0])
        n2 = Tex(r"Its length is the steepness: long where contours crowd.", font_size=26,
                 color=P.text).move_to([3.6, 0.3, 0])

        # the sweep: a line through P0
        d = np.array([0.8, 0.6])
        st = ValueTracker(0.0)
        uv = lambda: (p0[0] + st.get_value() * d[0], p0[1] + st.get_value() * d[1])
        dprobe = always_redraw(lambda: Dot(fm.pt(*uv()), radius=0.09, color=C_HI))
        darrow = always_redraw(lambda: arrow(fm.pt(*uv()), fm.pt(*uv()) + vec(*fm.grad(*uv())), C_J, 7))
        field = fm.arrows(12, scale=0.38, maxlen=0.4)
        cmp_ = VGroup(Tex(r"$\phi(x,y,z)$: \textbf{one} number at each point", font_size=28, color=P.text),
                      Tex(r"$\nabla\phi$: \textbf{three} numbers at each point", font_size=28, color=P.text)) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.6, -1.4, 0])
        ln = Tex(r"One scalar function holds the whole vector field.", font_size=30, color=C_HI) \
            .move_to([3.6, -2.6, 0])

        self.beat_seq("A potential is a scalar field: a single number at every point in space. Here the color "
                      "shows its value, bright where the potential is high and dark where it is low. The lines "
                      "connect points of equal potential, like the contours on a topographic map.",
                      [[FadeIn(heat), FadeIn(frame), FadeIn(bar), FadeIn(title)], [FadeIn(cont)], W(1)],
                      frac=0.9)
        self.beat_seq("Place a probe at one point, and ask how the potential changes around it. Moving in the "
                      "x direction, it changes at a rate given by the partial derivative with respect to x. "
                      "That is one number, drawn here as an arrow along x.",
                      [[FadeIn(probe), FadeIn(pl)], [*G.F("n", "phi", "eq")],
                       [GrowArrow(ax_), *G.F("tx", "ux")], W(2)], frac=0.92)
        self.beat_seq("Moving in the y direction gives a second rate, the partial derivative with respect to "
                      "y. And in three dimensions there is a third, along z, which here points out of the page.",
                      [[GrowArrow(ay_), *G.F("p1", "ty", "uy")], W(1), [*G.F("p2", "tz", "uz")], W(1.5)],
                      frac=0.92)
        self.beat_seq("Add the three, each multiplied by its unit vector, and we have a single arrow, the "
                      "gradient of phi. It points in the direction in which the potential increases most "
                      "steeply, and its length is how steep that increase is.",
                      [[Create(par)], [GrowArrow(tot), FadeIn(tl)], W(3)], frac=0.92)
        self.beat_seq("Look at the geometry. The gradient is perpendicular to the line of constant potential "
                      "through the probe, because moving along that line the potential does not change at all.",
                      [[Create(eqpot)], [Create(sq), FadeIn(n1)], W(3)], frac=0.92)
        # swap the static probe/arrows for identical live ones
        self.add(dprobe, darrow)
        self.remove(probe, tot)
        self.beat_seq("Slide the probe across the map. Where the contours crowd together, the potential changes "
                      "quickly and the arrow is long. Where they are far apart, the arrow is short.",
                      [[FadeOut(ax_), FadeOut(ay_), FadeOut(par), FadeOut(tl), FadeOut(sq), FadeOut(eqpot),
                        FadeOut(pl), FadeIn(n2)],
                       [st.animate(rate_func=smooth).set_value(0.7)],
                       [st.animate(rate_func=smooth).set_value(-0.7)],
                       [st.animate(rate_func=smooth).set_value(0.0)]], frac=0.95)
        self.beat_seq("Now do that at every point. The scalar map has produced a vector field, an arrow at every "
                      "location, each one pointing uphill and perpendicular to the contours.",
                      [[FadeOut(dprobe), FadeOut(darrow), FadeOut(n1), FadeOut(n2), heat.animate.set_opacity(0.45)],
                       [LaggedStart(*[FadeIn(a) for a in field], lag_ratio=0.02)], W(2)], frac=0.92)
        self.beat_seq("This is a remarkable economy. A scalar potential is one number at each point, but the "
                      "vector field it generates has three. Knowing the one function gives us all three "
                      "components, just by differentiating.",
                      [[FadeIn(cmp_[0])], W(1), [FadeIn(cmp_[1])], W(1), [FadeIn(ln)], W(1.5)], frac=0.92)
        clear(self)

    # =========================================================================
    # 3. why a gradient: path independence of the work
    # =========================================================================
    def act3(self):
        fm = FieldMap(-4.0, 0.0, 2.3)
        heat, frame, cont = fm.image(), fm.frame(), fm.contours()
        heat.set_opacity(0.4)
        farrows = fm.arrows(8, scale=0.4, sign=-1, maxlen=0.5)         # the force field (downhill)
        A, B = np.array([-0.75, -0.7]), np.array([0.75, 0.6])
        pa, pb = fm.pt(*A), fm.pt(*B)
        c1 = CubicBezier(pa, pa + np.array([0.2, 2.0, 0]), pb + np.array([-1.8, -0.4, 0]), pb,
                         stroke_color=C_HI, stroke_width=5)
        c2 = CubicBezier(pa, pa + np.array([2.2, -0.2, 0]), pb + np.array([0.3, -2.0, 0]), pb,
                         stroke_color=P.emph, stroke_width=5)
        dA = Dot(pa, radius=0.1, color=P.emph)
        dB = Dot(pb, radius=0.1, color=P.emph)
        lA = Tex("A", font_size=28).next_to(dA, DOWN + LEFT, buff=0.08)
        lB = Tex("B", font_size=28).next_to(dB, UP + RIGHT, buff=0.08)
        lc1 = MathTex("C_1", font_size=28, color=C_HI).move_to(c1.point_from_proportion(0.5) + np.array([-0.35, 0.25, 0]))
        lc2 = MathTex("C_2", font_size=28, color=P.emph).move_to(c2.point_from_proportion(0.5) + np.array([0.3, -0.3, 0]))
        mover = Dot(pa, radius=0.12, color=C_HI)

        CXr, MW = 2.8, 7.6
        gl = goal(r"a relation between the force $\mathbf F$ and a potential $\phi$", x=1.9, y=3.4, size=28)
        Wq = Eq([("W", "W"), ("eq", "="), ("int", r"\int_C"), ("F", r"\mathbf F", C_J), ("dot", r"\cdot"),
                 ("dl", r"d\mathbf l")], size=40, x=CXr, y=2.0, maxw=MW)
        W12 = Eq([("W1", "W_1", C_HI), ("eq", "="), ("W2", "W_2", P.emph)], size=40, x=CXr, y=0.8)
        Wp = Eq([("W", "W"), ("eq", "="), ("A", r"\phi(A)", C_PHI), ("m", "-"), ("B", r"\phi(B)", C_PHI)],
                size=40, x=CXr, y=-0.4, maxw=MW)
        wl = Tex(r"work done by the field = drop in potential", font_size=26, color=P.dim).move_to([CXr, -1.3, 0])

        self.beat_seq("So the gradient of a scalar gives a vector field. But why should a force, or a flux, be "
                      "that particular vector field? Here is what we are trying to find: a relationship between "
                      "a force field, F, which is what pushes things around, and a potential, phi, so that one "
                      "scalar function can describe the whole force field.",
                      [[FadeIn(frame), FadeIn(farrows)], [FadeIn(gl)], W(2)], frac=0.9)
        self.beat_seq("Start with work. Move a particle along a path, C, from point A to point B. Along each small "
                      "step, d l, the force does work, F dotted with d l. Add up all the steps, and the total work "
                      "is the line integral of F dot d l along the path.",
                      [[FadeIn(dA), FadeIn(dB), FadeIn(lA), FadeIn(lB)], [Create(c1), FadeIn(lc1)],
                       [*Wq.F("W", "eq", "int", "F", "dot", "dl")],
                       [FadeIn(mover), MoveAlongPath(mover, c1, rate_func=smooth)], W(1.5)], frac=0.95)
        self.beat_seq("Now take a different route between the same two points. For a conservative field, such as "
                      "gravity, the work is the same. Roll a ball up a hill by either path, and the energy "
                      "change is the same.",
                      [[FadeOut(mover), Create(c2), FadeIn(lc2)], [*W12.F("W1", "eq", "W2")], W(3)], frac=0.92)
        self.beat_seq("Path independence is a strong condition. The work can then depend only on where we start "
                      "and where we finish, so it must be the difference of some function evaluated at the two "
                      "ends. That function is the potential. The work done by the field is the potential at A, "
                      "minus the potential at B.",
                      [[FadeIn(heat), FadeIn(cont)], [*Wp.F("W", "eq", "A", "m", "B"), FadeIn(wl)], W(4)],
                      frac=0.92)

        # ---- shrink to a tiny step ---------------------------------------------------
        self.play(FadeOut(Wq), FadeOut(W12), FadeOut(wl), FadeOut(c2), FadeOut(lc2),
                  Wp.animate.move_to([CXr, 2.55, 0]), run_time=1.0)
        self._t += 1.0
        d1 = Eq([("dW", "dW"), ("eq", "="), ("m", "-"), ("dphi", r"d\phi", C_PHI)], size=40, x=CXr - 2.0, y=1.4)
        d2 = Eq([("dW", "dW"), ("eq", "="), ("F", r"\mathbf F", C_J), ("dot", r"\cdot"), ("dl", r"d\mathbf l")],
                size=40, x=CXr + 1.8, y=1.4)
        e3 = Eq([("F", r"\mathbf F", C_J), ("dot", r"\cdot"), ("dl", r"d\mathbf l"), ("eq", "="), ("m", "-"),
                 ("dphi", r"d\phi", C_PHI)], size=44, x=CXr, y=0.1)
        smallstep = Tex(r"a tiny step $d\mathbf l$ from $A$ toward $B$", font_size=26, color=P.dim) \
            .move_to([CXr, 2.0, 0])
        self.beat_seq("A statement about whole paths is hard to use. To get a local statement, shrink the path to "
                      "one tiny step, d l. The tiny amount of work is minus the tiny change in the potential. "
                      "But it is also the force dotted with d l.",
                      [[FadeIn(smallstep)], [*d1.F("dW", "eq", "m", "dphi")], W(1.5),
                       [*d2.F("dW", "eq", "F", "dot", "dl")], W(2)], frac=0.92)
        self.remove(d1, d2)
        dm = merge(d1=d1, d2=d2)
        self.add(dm)
        self.beat_seq("Both are the same small amount of work, so set them equal. The force dotted with d l "
                      "equals minus d phi.",
                      [[FadeOut(smallstep), Rearr(dm, e3, slides=[(dm.k["d2.F"], e3.k["F"]),
                                                                  (dm.k["d2.dot"], e3.k["dot"]),
                                                                  (dm.k["d2.dl"], e3.k["dl"]),
                                                                  (dm.k["d1.eq"], e3.k["eq"]),
                                                                  (dm.k["d1.m"], e3.k["m"]),
                                                                  (dm.k["d1.dphi"], e3.k["dphi"])],
                              run_time=2.0)], W(3)], frac=0.92)

        # ---- the chain rule ------------------------------------------------------------
        clear_map = [FadeOut(frame), FadeOut(farrows), FadeOut(heat), FadeOut(cont), FadeOut(dA), FadeOut(dB),
                     FadeOut(lA), FadeOut(lB), FadeOut(c1), FadeOut(lc1), FadeOut(gl)]
        self.play(*clear_map, FadeOut(Wp), e3.animate.move_to([0, 2.7, 0]), run_time=1.0)
        self._t += 1.0
        gl2 = goal(r"write $d\phi$ in terms of the slopes of $\phi$", y=3.5, size=28)
        c1e = Eq([("dphi", r"d\phi", C_PHI), ("eq", "="),
                  ("tx", r"\frac{\partial\phi}{\partial x}", (C_PHI, None)), ("dx", "dx"), ("p1", "+"),
                  ("ty", r"\frac{\partial\phi}{\partial y}", (C_PHI, None)), ("dy", "dy"), ("p2", "+"),
                  ("tz", r"\frac{\partial\phi}{\partial z}", (C_PHI, None)), ("dz", "dz")],
                 size=38, x=0, y=1.3, maxw=11)
        c2e = Eq([("dphi", r"d\phi", C_PHI), ("eq", "="), ("lp", "("),
                  ("tx", r"\frac{\partial\phi}{\partial x}", (C_PHI, None)), ("k1", ","),
                  ("ty", r"\frac{\partial\phi}{\partial y}", (C_PHI, None)), ("k2", ","),
                  ("tz", r"\frac{\partial\phi}{\partial z}", (C_PHI, None)), ("rp", ")"), ("dot", r"\cdot"),
                  ("lq", "("), ("dx", "dx"), ("k3", ","), ("dy", "dy"), ("k4", ","), ("dz", "dz"), ("rq", ")")],
                 size=38, x=0, y=1.3, maxw=11.5)
        c3e = Eq([("dphi", r"d\phi", C_PHI), ("eq", "="), ("n", r"\nabla", C_J), ("phi", r"\phi", C_PHI),
                  ("dot", r"\cdot"), ("dl", r"d\mathbf l", None)], size=44, x=0, y=1.3)
        grad_l = Tex(r"the gradient", font_size=24, color=P.dim)
        step_l = Tex(r"the step", font_size=24, color=P.dim)
        self.beat_seq("Next, write d phi out. If we step by d x, d y, and d z, the chain rule says that phi "
                      "changes by the x slope times d x, plus the y slope times d y, plus the z slope times d z.",
                      [[FadeIn(gl2)], [*c1e.F("dphi", "eq")], W(0.5),
                       [*c1e.F("tx", "dx", "p1")], [*c1e.F("ty", "dy", "p2")], [*c1e.F("tz", "dz")], W(3)],
                      frac=0.92)
        grad_l.next_to(c2e.p("tx", "ty", "tz"), DOWN, buff=0.55)
        step_l.next_to(c2e.p("dx", "dy", "dz"), DOWN, buff=0.55)
        self.beat_seq("Regroup that sum as a dot product between two vectors. The first holds the three slopes. "
                      "The second holds the three steps. That is a dot product.",
                      [[RR(c1e, c2e, s=["dphi", "eq", "tx", "ty", "tz", "dx", "dy", "dz"], rt=2.0)],
                       [FadeIn(grad_l), FadeIn(step_l)], W(3)], frac=0.95)
        self.beat_seq("The vector of slopes is exactly the gradient we met a moment ago, and the vector of steps "
                      "is d l. So d phi is the gradient of phi, dotted with d l.",
                      [[FadeOut(grad_l), FadeOut(step_l), RR(c2e, c3e, s=["dphi", "eq", "dot"], rt=1.8)], W(3)],
                      frac=0.92)

        # ---- substitute and conclude ------------------------------------------------------
        e4 = Eq([("F", r"\mathbf F", C_J), ("dot", r"\cdot"), ("dl", r"d\mathbf l"), ("eq", "="), ("m", "-"),
                 ("n", r"\nabla", C_J), ("phi", r"\phi", C_PHI), ("dot2", r"\cdot"), ("dl2", r"d\mathbf l")],
                size=44, x=0, y=2.7)
        arr = sub_arrow(c3e.p("n", "phi", "dot", "dl"), e3.p("dphi"), angle=-PI / 2.4, from_dir=UP, to_dir=DOWN)
        gl3 = goal(r"the force, on its own, in terms of $\phi$", y=3.5, size=28)
        self.beat_seq("Substitute that for d phi in our small-step equation.",
                      [[FadeOut(gl2), FadeIn(gl3)], [Create(arr)], W(1),
                       [FadeOut(arr), RR(e3, e4, s=["F", "dot", "dl", "eq", "m"],
                                         c=[([c3e[c3e.k["n"]], c3e[c3e.k["phi"]], c3e[c3e.k["dot"]],
                                              c3e[c3e.k["dl"]]], ["n", "phi", "dot2", "dl2"])], rt=2.0)],
                       [FadeOut(c3e)], W(2)], frac=0.92)

        e5 = Eq([("F", r"\mathbf F", C_J), ("dot", r"\cdot"), ("dl", r"d\mathbf l"), ("pl", "+"),
                 ("n", r"\nabla", C_J), ("phi", r"\phi", C_PHI), ("dot2", r"\cdot"), ("dl2", r"d\mathbf l"),
                 ("eq", "="), ("z", "0")], size=44, x=0, y=1.4)
        g1 = Eq([("lp", "("), ("F", r"\mathbf F", C_J), ("pl", "+"), ("n", r"\nabla", C_J), ("phi", r"\phi", C_PHI),
                 ("rp", ")"), ("dot", r"\cdot"), ("dl", r"d\mathbf l"), ("eq", "="), ("z", "0")],
                size=44, x=0, y=1.4)
        opL = Eq([("pl", "+"), ("n", r"\nabla", C_J), ("phi", r"\phi", C_PHI), ("dot", r"\cdot"),
                  ("dl", r"d\mathbf l")], size=30)
        opL.set_color(C_HI)
        opR = opL.copy()
        opL.next_to(VGroup(e4[e4.k["F"]], e4[e4.k["dl"]]), DOWN, buff=0.4)
        opR.next_to(VGroup(e4[e4.k["m"]], e4[e4.k["dl2"]]), DOWN, buff=0.4)
        self.beat_seq("This is true for any step we choose, so let's use that. First bring everything to one side. "
                      "Add the gradient dotted with d l to both sides.",
                      [[FadeIn(opL), FadeIn(opR)], W(2)], frac=0.92)
        xs = VGroup(cross(VGroup(e4[e4.k["m"]], e4[e4.k["n"]], e4[e4.k["phi"]], e4[e4.k["dot2"]],
                                 e4[e4.k["dl2"]])),
                    cross(opR))
        self.beat_seq("On the right, minus the gradient term and plus the gradient term cancel, and leave zero.",
                      [[Create(xs)], W(2)], frac=0.92)
        self.beat_seq("Now factor out d l. The force plus the gradient of phi, dotted with d l, is zero.",
                      [[FadeOut(xs), FadeOut(opL), FadeOut(opR),
                        RR(e4, e5, s=[("F", "F"), ("dot", "dot"), ("dl", "dl"), ("eq", "eq")],
                           c=[([opL[opL.k[q]] for q in ("pl", "n", "phi", "dot", "dl")],
                               ["pl", "n", "phi", "dot2", "dl2"])], rt=1.6)], W(1),
                       [RR(e5, g1, s=["F", "pl", "n", "phi", "dot", "dl", "eq", "z"], rt=1.8)], W(3)],
                      frac=0.95)

        # ---- one component at a time ----------------------------------------------------------
        g2 = Eq([("lp1", "("), ("Fx", "F_x", C_J), ("p1", "+"), ("tx", r"\frac{\partial\phi}{\partial x}", (C_PHI, None)),
                 ("rp1", ")"), ("dx", "dx"), ("p2", "+"),
                 ("lp2", "("), ("Fy", "F_y", C_J), ("p3", "+"), ("ty", r"\frac{\partial\phi}{\partial y}", (C_PHI, None)),
                 ("rp2", ")"), ("dy", "dy"), ("p4", "+"),
                 ("lp3", "("), ("Fz", "F_z", C_J), ("p5", "+"), ("tz", r"\frac{\partial\phi}{\partial z}", (C_PHI, None)),
                 ("rp3", ")"), ("dz", "dz"), ("eq", "="), ("z", "0")], size=34, x=0, y=1.4, maxw=12.6)
        self.beat_seq("Write the dot product out in components. The x parts multiply d x, the y parts multiply "
                      "d y, and the z parts multiply d z. Their sum is zero, for any choice of step.",
                      [[RR(g1, g2, s=["eq", "z"], rt=1.8)], W(4)], frac=0.92)
        xs2 = VGroup(cross(g2.p("lp2", "Fy", "p3", "ty", "rp2", "dy", "p4")),
                     cross(g2.p("lp3", "Fz", "p5", "tz", "rp3", "dz")))
        n_step = Tex(r"Choose a step along $x$ only:  $dy=0$ and $dz=0$", font_size=28, color=C_HI) \
            .move_to([0, 0.2, 0])
        self.beat_seq("Now choose a step along x only. Then d y and d z are zero, and the y and z terms vanish. "
                      "This is allowed, because the equation has to hold for every step.",
                      [[FadeIn(n_step)], W(1), [Create(xs2)], W(3)], frac=0.92)
        g3 = Eq([("lp1", "("), ("Fx", "F_x", C_J), ("p1", "+"), ("tx", r"\frac{\partial\phi}{\partial x}", (C_PHI, None)),
                 ("rp1", ")"), ("dx", "dx"), ("eq", "="), ("z", "0")], size=44, x=0, y=1.4)
        g4 = Eq([("Fx", "F_x", C_J), ("p1", "+"), ("tx", r"\frac{\partial\phi}{\partial x}", (C_PHI, None)),
                 ("eq", "="), ("z", "0")], size=44, x=0, y=1.4)
        g5 = Eq([("Fx", "F_x", C_J), ("eq", "="), ("m", "-"), ("tx", r"\frac{\partial\phi}{\partial x}", (C_PHI, None))],
                size=44, x=0, y=1.4)
        self.beat_seq("What is left is the x bracket, times d x, equal to zero. Divide by d x, and the x "
                      "component of the force plus the x slope of phi is zero.",
                      [[FadeOut(xs2), FadeOut(n_step),
                        RR(g2, g3, s=["lp1", "Fx", "p1", "tx", "rp1", "dx", "eq", "z"], rt=1.8)], W(1.5),
                       [RR(g3, g4, s=["Fx", "p1", "tx", "eq", "z"], rt=1.6)], W(2)], frac=0.95)
        self.beat_seq("Move the slope to the other side.",
                      [[RR(g4, g5, s=["Fx", "eq", ("tx", "tx")], rt=1.6)], W(3)], frac=0.9)
        g5y = Eq([("Fy", "F_y", C_J), ("eq", "="), ("m", "-"), ("ty", r"\frac{\partial\phi}{\partial y}", (C_PHI, None))],
                 size=44, x=0, y=0.1)
        g5z = Eq([("Fz", "F_z", C_J), ("eq", "="), ("m", "-"), ("tz", r"\frac{\partial\phi}{\partial z}", (C_PHI, None))],
                 size=44, x=0, y=-1.1)
        fin = Eq([("F", r"\mathbf F", C_J), ("eq", "="), ("m", "-"), ("n", r"\nabla", C_J), ("phi", r"\phi", C_PHI)],
                 size=64, x=0, y=-1.0)
        box = SurroundingRectangle(fin, color=C_HI, buff=0.25, stroke_width=3)
        self.beat_seq("Choosing steps along y and along z gives the same result for the other two components. "
                      "Put the three components back together, and the force is minus the gradient of phi.",
                      [[FadeIn(g5y)], [FadeIn(g5z)], W(2),
                       [FadeOut(g5y), FadeOut(g5z), FadeOut(g5), FadeOut(gl3), FadeIn(fin)], [Create(box)], W(2)],
                      frac=0.95)

        # ---- what it means -----------------------------------------------------------------------
        fm2 = FieldMap(-3.9, -0.3, 2.0)
        heat2, frame2, cont2 = fm2.image(), fm2.frame(), fm2.contours()
        heat2.set_opacity(0.55)
        farr2 = fm2.arrows(8, scale=0.36, sign=-1, maxlen=0.45)
        fin_small = VGroup(fin, box)
        mean = VGroup(Tex(r"Force points \textbf{downhill}", font_size=28), Tex(r"perpendicular to the contours", font_size=28),
                      Tex(r"its size is the steepness", font_size=28)).arrange(DOWN, aligned_edge=LEFT, buff=0.25) \
            .move_to([3.6, -0.3, 0])
        self.beat_seq("The force points directly downhill, perpendicular to the contours, and its strength is the "
                      "steepness. These are exactly the arrows we drew a moment ago, with the sign flipped.",
                      [[fin_small.animate.scale(0.6).move_to([3.6, 2.7, 0])],
                       [FadeIn(frame2), FadeIn(heat2), FadeIn(cont2)], [LaggedStart(*[FadeIn(a) for a in farr2], lag_ratio=0.02)],
                       [FadeIn(mean)], W(2)], frac=0.92)

        # ---- helmholtz teaser, generalize, and the borehole -----------------------------------------
        self.beat_seq("Notice what we assumed: no circulation, so that the work does not depend on the path. "
                      "A theorem by Helmholtz says that any smooth vector field splits into a part like this, "
                      "a gradient, and a part that circulates. Potential fields are the gradient part, and that "
                      "is why one scalar function is enough. We will leave the circulating part to the notes.",
                      [W(1)], frac=0.9)
        clear(self)
        Jl = Eq([("J", r"\mathbf J", C_J), ("eq", "="), ("m", "-"), ("k", "k", C_K), ("n", r"\nabla", C_J),
                 ("phi", r"\phi", C_PHI)], size=72, x=0, y=1.4)
        names = Tex(r"Newton \ (gravity) \qquad Fourier \ (heat) \qquad Coulomb \ (electrostatics) \qquad Fick \ (diffusion)",
                    font_size=24, color=P.dim).move_to([0, -0.3, 0])
        kn = Tex(r"$k$: a property of the material", font_size=28, color=C_K).move_to([0, 0.15, 0])
        self.beat_seq("In geophysics we meet many fields besides forces: heat flux, electric current, fluid flow, "
                      "chemical flux. They all respond to a potential gradient, but how strongly depends on the "
                      "material. We absorb that into one number, k, and write J equals minus k grad phi. This "
                      "constitutive law has many names, Newton, Fourier, Coulomb, Fick, but it is one idea. "
                      "It is the first of our two ingredients.",
                      [[FadeIn(Jl)], [FadeIn(kn)], [FadeIn(names)], W(2)], frac=0.92)
        bh = Eq([("J", r"\mathbf J", C_J), ("eq", "="), ("m", "-"), ("k", "k", C_K), ("dT", r"\frac{dT}{dz}", (C_PHI, None))],
                size=44, x=0, y=-1.5)
        bh2 = Eq([("l", r"\frac{dT}{dz}", (C_PHI, None)), ("eq", "="), ("r", r"\frac{q}{k}", (C_J, C_K))],
                 size=44, x=0, y=-2.7)
        self.beat_seq("And now we can see why the borehole behaved as it did. The heat flux is the same in every "
                      "layer. With z pointing down and the heat flowing up, that makes the temperature gradient "
                      "equal to the flux divided by k. A small k means a big gradient.",
                      [[FadeOut(names), FadeOut(kn)], [FadeIn(bh)], W(2), [FadeIn(bh2)], W(2)], frac=0.92)
        self.beat_seq("One warning about signs. Different fields attach different signs to their potential. "
                      "Gravity defines its potential so that g is plus the gradient of U. Magnetics and "
                      "electrical methods keep the minus sign, and geothermics reports heat flow upward as "
                      "positive. In each topic we will state the convention, and you should check it every time.",
                      [W(1)], frac=0.9)
        clear(self)

    # =========================================================================
    # 4. conservation: bookkeeping on a small box
    # =========================================================================
    def act4(self):
        bx, by, Bw, Bh = -3.7, 0.2, 2.8, 2.0
        off = np.array([0.45, 0.4, 0.0])
        fx0, fx1 = bx - Bw / 2, bx + Bw / 2
        fy0, fy1 = by - Bh / 2, by + Bh / 2
        front = Rectangle(width=Bw, height=Bh, stroke_color=P.text, stroke_width=3, fill_color=C_RHO,
                          fill_opacity=0.15).move_to([bx, by, 0])
        back = Rectangle(width=Bw, height=Bh, stroke_color=P.dim, stroke_width=1.5).move_to([bx, by, 0] + off)
        links = VGroup(*[Line(c, c + off, color=P.dim, stroke_width=1.5)
                         for c in (front.get_corner(UL), front.get_corner(UR), front.get_corner(DR))])
        box = VGroup(back, links, front)
        rho_l = MathTex(r"\rho", font_size=40, color=C_RHO).move_to([bx, by, 0])
        dims = VGroup(
            DoubleArrow([fx0, fy0 - 1.15, 0], [fx1, fy0 - 1.15, 0], buff=0, color=P.dim, stroke_width=2.5, tip_length=0.15),
            MathTex("dx", font_size=28).move_to([bx, fy0 - 1.45, 0]),
            DoubleArrow([fx0 - 1.15, fy0, 0], [fx0 - 1.15, fy1, 0], buff=0, color=P.dim, stroke_width=2.5, tip_length=0.15),
            MathTex("dy", font_size=28).move_to([fx0 - 1.5, by, 0]),
            DoubleArrow([fx1, fy1, 0], [fx1, fy1, 0] + off, buff=0, color=P.dim, stroke_width=2.5, tip_length=0.12),
            MathTex("dz", font_size=28).move_to([fx1 + 0.35, fy1 + 0.65, 0]))

        def xarrows(x_from, x_to, ys, color=C_J):
            return VGroup(*[Arrow([x_from, y, 0], [x_to, y, 0], buff=0, color=color, stroke_width=5, tip_length=0.18)
                            for y in ys])
        ys3 = [by - 0.6, by, by + 0.6]
        inL = xarrows(fx0 - 0.85, fx0, ys3)
        outR = xarrows(fx1, fx1 + 1.2, ys3)
        lab_in = MathTex(r"J_x(x)", font_size=28, color=C_J).move_to([fx0 - 0.5, fy1 + 0.4, 0])
        lab_out = MathTex(r"J_x(x+dx)", font_size=28, color=C_J).move_to([fx1 + 0.75, fy1 + 0.4, 0])
        yin = VGroup(*[Arrow([x, fy0 - 0.85, 0], [x, fy0, 0], buff=0, color=C_J, stroke_width=5, tip_length=0.18)
                       for x in (bx - 0.7, bx + 0.7)])
        yout = VGroup(*[Arrow([x, fy1, 0], [x, fy1 + 1.15, 0], buff=0, color=C_J, stroke_width=5, tip_length=0.18)
                        for x in (bx - 0.7, bx + 0.7)])
        face_x = VGroup(Line([fx0, fy0, 0], [fx0, fy1, 0], color=C_HI, stroke_width=6),
                        Line([fx1, fy0, 0], [fx1, fy1, 0], color=C_HI, stroke_width=6))
        face_y = VGroup(Line([fx0, fy0, 0], [fx1, fy0, 0], color=C_HI, stroke_width=6),
                        Line([fx0, fy1, 0], [fx1, fy1, 0], color=C_HI, stroke_width=6))
        src_dots = VGroup(*[Dot([bx + a, by + b, 0], radius=0.05, color=C_S)
                            for a, b in [(-0.8, -0.5), (-0.3, 0.5), (0.4, -0.6), (0.7, 0.3), (0.0, -0.1), (-0.9, 0.35)]])
        s_lab = MathTex("s", font_size=36, color=C_S).move_to([bx + 0.55, by + 0.62, 0])

        CXr, MW = 3.2, 7.5
        gl = goal(r"how $\mathbf J$ changes in space is tied to the sources $s$", x=1.2, y=3.5, size=28)

        # ---- equations ---------------------------------------------------------------------------
        vol = lambda a, b: [(a, "dx"), (b, r"\,dy\,dz")]
        S0 = Eq([("S", r"\text{stored}"), ("eq", "="), ("rho", r"\rho", C_RHO), ("v", "dx"), ("w", r"\,dy\,dz")],
                size=32, x=CXr, y=2.5)
        N1 = Eq([("N", "N_x"), ("eq", "="), ("J1", r"J_x(x)", C_J), ("a1", r"\,dy\,dz"), ("m", "-"),
                 ("J2", r"J_x(x+dx)", C_J), ("a2", r"\,dy\,dz")], size=32, x=CXr, y=1.2, maxw=MW)
        T1 = Eq([("L", r"J_x(x+dx)", C_J), ("ap", r"\approx"), ("a", r"J_x(x)", C_J), ("p", "+"),
                 ("d", r"\frac{\partial J_x}{\partial x}", (C_J, None)), ("dx", "dx")], size=32, x=CXr, y=-0.3, maxw=MW)
        N2 = Eq([("N", "N_x"), ("eq", "="), ("J1", r"J_x(x)", C_J), ("a1", r"\,dy\,dz"), ("m", "-"), ("lp", "("),
                 ("J2", r"J_x(x)", C_J), ("pl", "+"), ("d", r"\frac{\partial J_x}{\partial x}", (C_J, None)),
                 ("dx", "dx"), ("rp", ")"), ("a2", r"\,dy\,dz")], size=32, x=CXr, y=1.2, maxw=MW)
        N3 = Eq([("N", "N_x"), ("eq", "="), ("J1", r"J_x(x)", C_J), ("a1", r"\,dy\,dz"), ("m1", "-"),
                 ("J2", r"J_x(x)", C_J), ("a2", r"\,dy\,dz"), ("m2", "-"),
                 ("d", r"\frac{\partial J_x}{\partial x}", (C_J, None)), ("dx", "dx"), ("a3", r"\,dy\,dz")],
                size=32, x=CXr, y=1.2, maxw=MW)
        N4 = Eq([("N", "N_x"), ("eq", "="), ("m", "-"), ("d", r"\frac{\partial J_x}{\partial x}", (C_J, None)),
                 ("dx", "dx"), ("a", r"\,dy\,dz")], size=34, x=CXr, y=1.2, maxw=MW)
        Ny = Eq([("N", "N_y"), ("eq", "="), ("m", "-"), ("d", r"\frac{\partial J_y}{\partial y}", (C_J, None)),
                 ("dy", "dy"), ("a", r"\,dx\,dz")], size=34, x=CXr, y=0.2, maxw=MW)
        Nz = Eq([("N", "N_z"), ("eq", "="), ("m", "-"), ("d", r"\frac{\partial J_z}{\partial z}", (C_J, None)),
                 ("dz", "dz"), ("a", r"\,dx\,dy")], size=34, x=CXr, y=-0.8, maxw=MW)
        S1 = Eq([("N", "N"), ("eq", "="), ("m", "-"), ("lp", "("), ("dx_", r"\frac{\partial J_x}{\partial x}", (C_J, None)),
                 ("p1", "+"), ("dy_", r"\frac{\partial J_y}{\partial y}", (C_J, None)), ("p2", "+"),
                 ("dz_", r"\frac{\partial J_z}{\partial z}", (C_J, None)), ("rp", ")"), ("dx", "dx"),
                 ("a", r"\,dy\,dz")], size=32, x=CXr, y=1.2, maxw=MW)
        H = Eq([("n", r"\nabla", C_J), ("c", r"\cdot"), ("J", r"\mathbf J", C_J), ("eq", r"\equiv"),
                ("tx", r"\frac{\partial J_x}{\partial x}", (C_J, None)), ("p1", "+"),
                ("ty", r"\frac{\partial J_y}{\partial y}", (C_J, None)), ("p2", "+"),
                ("tz", r"\frac{\partial J_z}{\partial z}", (C_J, None))], size=32, x=CXr, y=-0.5, maxw=MW)
        S2 = Eq([("N", "N"), ("eq", "="), ("m", "-"), ("n", r"\nabla", C_J), ("c", r"\cdot"), ("J", r"\mathbf J", C_J),
                 ("dx", "dx"), ("a", r"\,dy\,dz")], size=34, x=CXr, y=1.2, maxw=MW)
        B1 = Eq([("dr", r"\frac{\partial\rho}{\partial t}", (C_RHO, None)), ("v", "dx"), ("w", r"\,dy\,dz"),
                 ("eq", "="), ("N", "N"), ("pl", "+"), ("s", "s", C_S), ("v2", "dx"), ("w2", r"\,dy\,dz")],
                size=32, x=CXr, y=0.9, maxw=MW)
        B2 = Eq([("dr", r"\frac{\partial\rho}{\partial t}", (C_RHO, None)), ("v", "dx"), ("w", r"\,dy\,dz"),
                 ("eq", "="), ("m", "-"), ("n", r"\nabla", C_J), ("c", r"\cdot"), ("J", r"\mathbf J", C_J),
                 ("v1", "dx"), ("w1", r"\,dy\,dz"), ("pl", "+"), ("s", "s", C_S), ("v2", "dx"),
                 ("w2", r"\,dy\,dz")], size=30, x=CXr, y=0.9, maxw=MW)
        B3 = Eq([("dr", r"\frac{\partial\rho}{\partial t}", (C_RHO, None)), ("eq", "="), ("m", "-"),
                 ("n", r"\nabla", C_J), ("c", r"\cdot"), ("J", r"\mathbf J", C_J), ("pl", "+"), ("s", "s", C_S)],
                size=44, x=CXr, y=0.9)
        B4 = Eq([("z", "0"), ("eq", "="), ("m", "-"), ("n", r"\nabla", C_J), ("c", r"\cdot"), ("J", r"\mathbf J", C_J),
                 ("pl", "+"), ("s", "s", C_S)], size=44, x=CXr, y=0.9)
        B5 = Eq([("n", r"\nabla", C_J), ("c", r"\cdot"), ("J", r"\mathbf J", C_J), ("eq", "="), ("s", "s", C_S)],
                size=56, x=CXr, y=0.9)

        S0g = S0.p("S", "eq", "rho", "v", "w")
        # ---- the beats -----------------------------------------------------------------------------
        self.beat_seq("The second ingredient is conservation. Here is what we want: a relationship between how the "
                      "flux, J, changes from place to place, and the sources that create the conserved quantity. "
                      "We will find it by simple bookkeeping on a small box.",
                      [[FadeIn(gl)], W(2)], frac=0.9)
        self.beat_seq("Take a box with edges d x, d y, and d z. Whatever is being conserved, whether it is mass, "
                      "heat, or charge, has a density, rho, so the box holds rho times its volume. We want to "
                      "know how that stored amount changes with time.",
                      [[FadeIn(box), FadeIn(rho_l)], [FadeIn(dims)], [*S0.F("S", "eq", "rho", "v", "w")], W(2)],
                      frac=0.92)
        self.beat_seq("The stored amount can change in only two ways. Material can flow across the faces of the "
                      "box. Or something inside can create or destroy it, at a rate s per unit volume. That is "
                      "the source.",
                      [[Create(face_x), Create(face_y)], W(1), [FadeOut(face_x), FadeOut(face_y)],
                       [FadeIn(src_dots), FadeIn(s_lab)], W(1.5), [FadeOut(src_dots), FadeOut(s_lab)]], frac=0.92)
        self.beat_seq("Start with the two faces perpendicular to x. The flux, J x, is the amount crossing a unit "
                      "area each second, and each face has area d y times d z. So the amount flowing in through "
                      "the left face is J x at x, times d y d z.",
                      [[Create(face_x[0])], [*[GrowArrow(a) for a in inL], FadeIn(lab_in)],
                       [*N1.F("N", "eq", "J1", "a1")], W(1.5)], frac=0.92)
        self.beat_seq("Out through the right face, at x plus d x, flows J x at x plus d x, times the same area. "
                      "The net inflow through these two faces is what comes in, minus what goes out.",
                      [[FadeOut(face_x[0]), Create(face_x[1])],
                       [*[GrowArrow(a) for a in outR], FadeIn(lab_out)], [*N1.F("m", "J2", "a2")], W(3)],
                      frac=0.92)
        arr1 = sub_arrow(T1.p("a", "p", "d", "dx"), N1.p("J2"), angle=PI / 2.4, from_dir=UP, to_dir=DOWN)
        self.beat_seq("But what is J x at x plus d x? For a small step, it is J x at x, plus the slope of J x "
                      "times the step. That is the tangent line approximation, and it is as accurate as we "
                      "need when d x is small.",
                      [[*T1.F("L", "ap", "a", "p", "d", "dx")], W(4)], frac=0.92)
        self.beat_seq("Substitute that expression for J x at x plus d x.",
                      [[Create(arr1)], W(1),
                       [FadeOut(arr1), FadeOut(face_x),
                        RR(N1, N2, s=["N", "eq", "J1", "a1", "m", "a2"],
                           c=[([T1[T1.k["a"]], T1[T1.k["p"]], T1[T1.k["d"]], T1[T1.k["dx"]]],
                               ["J2", "pl", "d", "dx"])], rt=2.2)], W(3)], frac=0.95)
        self.remove(*[T1[i] for i in range(len(T1))])
        self.beat_seq("Multiply out the bracket. The area factor multiplies both terms.",
                      [[RR(N2, N3, s=["N", "eq", "J1", "a1", ("m", "m1"), "J2", "d", "dx", ("a2", "a3")],
                           c=[([N2[N2.k["a2"]]], ["a2"])], rt=2.0)], W(3)], frac=0.92)
        xs = VGroup(cross(N3.p("J1", "a1")), cross(N3.p("J2", "a2")))
        self.beat_seq("Now the first two terms cancel exactly. What comes in through the left face, minus the part "
                      "of what goes out that equals it. That leaves only the part due to the change of J x across "
                      "the box.",
                      [[Create(xs)], W(2),
                       [FadeOut(xs), RR(N3, N4, s=["N", "eq", ("m2", "m"), "d", "dx", ("a3", "a")], rt=2.0)],
                       W(3)], frac=0.95)
        self.beat_seq("The faces perpendicular to y, and to z, work in exactly the same way. The net inflow through "
                      "the y faces is minus the y derivative of J y, times the volume, and similarly for z.",
                      [[FadeOut(S0g), FadeOut(inL), FadeOut(outR), FadeOut(lab_in), FadeOut(lab_out), Create(face_y[0]),
                        *[GrowArrow(a) for a in yin]],
                       [FadeOut(face_y[0]), Create(face_y[1]), *[GrowArrow(a) for a in yout]],
                       [FadeIn(Ny)], [FadeIn(Nz)], W(2), [FadeOut(face_y[1])]], frac=0.92)
        self.remove(N4, Ny, Nz)
        trio = merge(x=N4, y=Ny, z=Nz)
        self.add(trio)
        self.beat_seq("Add the three together. They all contain the same volume, so factor it out.",
                      [[RR(trio, S1, s=[("x.m", "m"), ("x.d", "dx_"), ("y.d", "dy_"), ("z.d", "dz_"),
                                        ("x.dx", "dx"), ("x.a", "a")], rt=2.4)], W(3)], frac=0.95)
        arr2 = sub_arrow(H.p("n", "c", "J"), S1.p("lp", "dx_", "p1", "dy_", "p2", "dz_", "rp"),
                         angle=-PI / 2.4, from_dir=UP, to_dir=DOWN)
        self.beat_seq("The sum of those three derivatives is important enough to have a name. It is the "
                      "divergence of J. It measures the net outflow of flux per unit volume.",
                      [[*H.F("n", "c", "J", "eq", "tx", "p1", "ty", "p2", "tz")], W(2.5)], frac=0.92)
        self.beat_seq("So the net inflow to the box is minus the divergence of J, times the volume.",
                      [[Create(arr2)], W(1),
                       [FadeOut(arr2), RR(S1, S2, s=["N", "eq", "m", "dx", "a"],
                                          c=[([H[H.k["n"]], H[H.k["c"]], H[H.k["J"]]], ["n", "c", "J"])], rt=2.0)],
                       W(3), [FadeOut(H)]], frac=0.95)

        # ---- balance and steady state -------------------------------------------------------------------
        self.beat_seq("Now the bookkeeping. The rate of change of the stored amount is the net inflow, plus what the "
                      "sources produce in the box.",
                      [[FadeOut(rho_l), FadeIn(src_dots), S2.animate.move_to([CXr, 2.55, 0])],
                       [*B1.F("dr", "v", "w", "eq", "N", "pl", "s", "v2", "w2")], W(3)], frac=0.92)
        self.beat_seq("Substitute the net inflow we just found.",
                      [[RR(B1, B2, s=["dr", "v", "w", "eq", "pl", "s", "v2", "w2"],
                           c=[([S2[S2.k["m"]], S2[S2.k["n"]], S2[S2.k["c"]], S2[S2.k["J"]], S2[S2.k["dx"]],
                                S2[S2.k["a"]]], ["m", "n", "c", "J", "v1", "w1"])], rt=2.2)],
                       [FadeOut(S2)], W(3)], frac=0.95)
        opl = op_under(B2.p("dr", "v", "w"), r"\div\, dx\,dy\,dz", size=28)
        opr = op_under(B2.p("m", "n", "c", "J", "v1", "w1", "pl", "s", "v2", "w2"), r"\div\, dx\,dy\,dz", size=28)
        xv = VGroup(*[cross(B2.p(a, b)) for a, b in (("v", "w"), ("v1", "w1"), ("v2", "w2"))])
        self.beat_seq("Every term contains the same volume. Divide both sides by it, and it cancels everywhere. "
                      "The result is the local conservation law: the rate at which the density changes is "
                      "minus the divergence of the flux, plus the source.",
                      [[FadeIn(opl), FadeIn(opr)], W(1.5), [Create(xv)], W(1.5),
                       [FadeOut(opl), FadeOut(opr), FadeOut(xv),
                        RR(B2, B3, s=["dr", "eq", "m", "n", "c", "J", "pl", "s"], rt=2.0)], W(3)], frac=0.95)

        self.beat_seq("Finally, steady state. This does not mean that nothing is moving. Think of a river: water "
                      "flows past all the time, yet its level stays the same, because as much arrives as leaves. "
                      "In steady state the stored amount does not change, so the time derivative is zero.",
                      [[RR(B3, B4, s=["eq", "m", "n", "c", "J", "pl", "s"], rt=2.0)], W(4)], frac=0.92)
        opL = Eq([("pl", "+"), ("n", r"\nabla", C_J), ("c", r"\cdot"), ("J", r"\mathbf J", C_J)], size=30)
        opL.set_color(C_HI)
        opL.next_to(B4[B4.k["z"]], DOWN, buff=0.45)
        opR = opL.copy().next_to(B4.p("m", "n", "c", "J", "pl", "s"), DOWN, buff=0.45)
        xcn = VGroup(cross(B4.p("m", "n", "c", "J")), cross(opR))
        self.beat_seq("Add the divergence of J to both sides. On the right, minus the divergence and plus the "
                      "divergence cancel. What remains is the divergence of the flux, equal to the source.",
                      [[FadeIn(opL), FadeIn(opR)], W(1.5), [Create(xcn)], W(1.5),
                       [FadeOut(xcn), FadeOut(opR), FadeOut(opL),
                        RR(B4, B5, s=["eq", "s"], c=[([opL[opL.k["n"]], opL[opL.k["c"]], opL[opL.k["J"]]],
                                                      ["n", "c", "J"])], rt=2.2)], W(3)], frac=0.95)
        bx5 = SurroundingRectangle(B5, color=C_HI, buff=0.25, stroke_width=3)
        self.beat_seq("Flux that leaves a point is balanced by what is produced there. That is conservation, in "
                      "the form we need.",
                      [[Create(bx5)], W(3)], frac=0.9)

        # ---- three little boxes -------------------------------------------------------------------------------
        def mini(cx, n_in, n_out, src):
            w, h = 1.1, 0.9
            r = Rectangle(width=w, height=h, stroke_color=P.text, stroke_width=3, fill_color=C_S if src > 0 else C_RHO,
                          fill_opacity=0.25 if src else 0.1).move_to([cx, -1.9, 0])
            ar = VGroup()
            for dy in ((-0.25, 0.25) if True else ()):
                ar.add(Arrow([cx - w / 2 - 0.15 - n_in, -1.9 + dy, 0], [cx - w / 2 - 0.15, -1.9 + dy, 0], buff=0,
                             color=C_J, stroke_width=4, tip_length=0.14))
                ar.add(Arrow([cx + w / 2 + 0.15, -1.9 + dy, 0], [cx + w / 2 + 0.15 + n_out, -1.9 + dy, 0], buff=0,
                             color=C_J, stroke_width=4, tip_length=0.14))
            return VGroup(r, ar)
        sets = [(-5.4, 0.35, 0.9, 1, "source", r"\nabla\cdot\mathbf J>0"),
                (-3.1, 0.6, 0.6, 0, "no source", r"\nabla\cdot\mathbf J=0"),
                (-0.8, 0.9, 0.35, -1, "sink", r"\nabla\cdot\mathbf J<0")]
        minis = VGroup(*[mini(cx, a, b, s) for cx, a, b, s, _, _ in sets])
        mlabs = VGroup(*[VGroup(Tex(t, font_size=24, color=P.text),
                                MathTex(m, font_size=28, color=C_J)).arrange(DOWN, buff=0.12).move_to([cx, -3.0, 0])
                         for cx, _, _, _, t, m in sets])
        grp = VGroup(minis, mlabs).scale(1.4).move_to([0, -1.9, 0])
        self.beat_seq("Here is what that means in a picture. Where there is a source, more flux leaves a box than "
                      "enters it: the divergence is positive. Where there is no source, what goes in comes out: "
                      "the divergence is zero. And at a sink, more enters than leaves, so the divergence is "
                      "negative.",
                      [[FadeOut(box), FadeOut(dims), FadeOut(yin), FadeOut(yout), FadeOut(src_dots)],
                       [FadeIn(minis[0]), FadeIn(mlabs[0])], [FadeIn(minis[1]), FadeIn(mlabs[1])],
                       [FadeIn(minis[2]), FadeIn(mlabs[2])], W(2)], frac=0.92)
        clear(self)

    # =========================================================================
    # 5. combine
    # =========================================================================
    def act5(self):
        gl = goal(r"eliminate $\mathbf J$: one equation for the potential alone", y=3.5, size=30)
        L1 = Eq([("J", r"\mathbf J", C_J), ("eq", "="), ("m", "-"), ("k", "k", C_K), ("n", r"\nabla", C_J),
                 ("phi", r"\phi", C_PHI)], size=48, x=-1.2, y=2.4)
        L2 = Eq([("n", r"\nabla", C_J), ("c", r"\cdot"), ("J", r"\mathbf J", C_J), ("eq", "="), ("s", "s", C_S)],
                size=48, x=-1.2, y=1.0)
        t1 = Tex("constitutive law", font_size=26, color=P.dim).move_to([4.6, 2.4, 0])
        t2 = Tex("conservation", font_size=26, color=P.dim).move_to([4.6, 1.0, 0])
        P1 = Eq([("n", r"\nabla", C_J), ("c", r"\cdot"), ("lp", "("), ("m", "-"), ("k", "k", C_K),
                 ("n2", r"\nabla", C_J), ("phi", r"\phi", C_PHI), ("rp", ")"), ("eq", "="), ("s", "s", C_S)],
                size=48, x=-1.2, y=1.0)
        P2 = Eq([("m", "-"), ("k", "k", C_K), ("n", r"\nabla", C_J), ("c", r"\cdot"), ("n2", r"\nabla", C_J),
                 ("phi", r"\phi", C_PHI), ("eq", "="), ("s", "s", C_S)], size=48, x=-1.2, y=1.0)
        Hh = Eq([("n", r"\nabla", C_J), ("c", r"\cdot"), ("n2", r"\nabla", C_J), ("phi", r"\phi", C_PHI),
                 ("e1", "="), ("tx", r"\frac{\partial^2\phi}{\partial x^2}", (C_PHI, None)), ("p1", "+"),
                 ("ty", r"\frac{\partial^2\phi}{\partial y^2}", (C_PHI, None)), ("p2", "+"),
                 ("tz", r"\frac{\partial^2\phi}{\partial z^2}", (C_PHI, None)), ("e2", "="),
                 ("lap", r"\nabla^2", C_J), ("phi2", r"\phi", C_PHI)], size=34, x=0, y=-0.7, maxw=12.4)
        P3 = Eq([("m", "-"), ("k", "k", C_K), ("lap", r"\nabla^2", C_J), ("phi", r"\phi", C_PHI), ("eq", "="),
                 ("s", "s", C_S)], size=48, x=-1.2, y=1.0)
        P4 = Eq([("lap", r"\nabla^2", C_J), ("phi", r"\phi", C_PHI), ("eq", "="), ("m", "-"),
                 ("sk", r"\frac{s}{k}", (C_S, C_K))], size=60, x=-1.2, y=1.0)
        P5 = Eq([("lap", r"\nabla^2", C_J), ("phi", r"\phi", C_PHI), ("eq", "="), ("z", "0")], size=60, x=-1.2, y=1.0)

        self.beat_seq("We now have two laws, and both involve the flux, J. Here is our goal: eliminate J, so that "
                      "we have a single equation for the potential alone, one we can solve to find the potential "
                      "from the sources.",
                      [[FadeIn(gl)], [FadeIn(L1), FadeIn(t1)], [FadeIn(L2), FadeIn(t2)], W(2)], frac=0.9)
        arr = sub_arrow(L1.p("m", "k", "n", "phi"), L2.p("J"), angle=PI / 2.4, from_dir=RIGHT, to_dir=RIGHT)
        self.beat_seq("Take the first law, and substitute it into the conservation law, wherever J appears.",
                      [[Create(arr)], W(1),
                       [FadeOut(arr), RR(L2, P1, s=["n", "c", "eq", "s"],
                                         c=[([L1[L1.k["m"]], L1[L1.k["k"]], L1[L1.k["n"]], L1[L1.k["phi"]]],
                                             ["m", "k", "n2", "phi"])], rt=2.2)], W(3)], frac=0.95)
        self.beat_seq("If the property k is constant, the same everywhere, it can slide out in front of the "
                      "divergence.",
                      [[RR(P1, P2, s=["n", "c", "m", "k", "n2", "phi", "eq", "s"], rt=2.2)], W(3)], frac=0.92)
        self.beat_seq("What is left is the divergence of a gradient. Write it out in components. The x derivative "
                      "of the x derivative, plus the same for y and for z. The sum of the three second derivatives "
                      "has its own name: the Laplacian, written del squared.",
                      [[*Hh.F("n", "c", "n2", "phi", "e1")], [*Hh.F("tx")], [*Hh.F("p1", "ty")],
                       [*Hh.F("p2", "tz")], W(1), [*Hh.F("e2", "lap", "phi2")], W(3)], frac=0.92)
        self.beat_seq("So replace the divergence of the gradient with the Laplacian.",
                      [[RR(P2, P3, s=["m", "k", "phi", "eq", "s"],
                           c=[([Hh[Hh.k["lap"]]], ["lap"])], rt=2.0)], [FadeOut(Hh)], W(3)], frac=0.92)
        opl = op_under(P3.p("m", "k", "lap", "phi"), r"\div(-k)", size=30)
        opr = op_under(P3.p("s"), r"\div(-k)", size=30)
        xk = cross(P3.p("m", "k"))
        self.beat_seq("Divide both sides by minus k. The k cancels on the left, and on the right we are left "
                      "with minus s over k.",
                      [[FadeIn(opl), FadeIn(opr)], W(1.5), [Create(xk)], W(1.5),
                       [FadeOut(xk), FadeOut(opl), FadeOut(opr),
                        RR(P3, P4, s=["lap", "phi", "eq"], rt=2.0)], W(3)], frac=0.95)
        bx = SurroundingRectangle(P4, color=C_HI, buff=0.25, stroke_width=3)
        poiss = Tex(r"\textbf{Poisson's equation}", font_size=32, color=C_HI).move_to([-1.2, -0.5, 0])
        self.beat_seq("And there it is: the Laplacian of phi equals minus s over k. This is Poisson's equation. "
                      "We did not assume it. It is what conservation, together with a flux that is proportional "
                      "to a potential gradient, require.",
                      [[Create(bx), FadeIn(poiss)], W(3)], frac=0.92)
        lapl = Tex(r"\textbf{Laplace's equation}", font_size=32, color=C_HI).move_to([-1.2, -0.5, 0])
        self.beat_seq("In a region with no sources, s is zero, and we get Laplace's equation. Poisson's equation "
                      "says how sources create the potential. Laplace's equation says how the potential behaves "
                      "away from the sources.",
                      [[FadeOut(bx), FadeOut(poiss), FadeOut(L1), FadeOut(t1), FadeOut(t2)],
                       [RR(P4, P5, s=["lap", "phi", "eq"], rt=2.0)], [FadeIn(lapl)], W(3)], frac=0.92)

        # ---- a Poisson solver ---------------------------------------------------------------------------------------
        clear(self)
        n = 81
        xs_, S, ph = poisson_solve(lambda X, Y: 60 * (np.exp(-((X - .3) ** 2 + (Y - .5) ** 2) / .004)
                                                      - np.exp(-((X - .7) ** 2 + (Y - .5) ** 2) / .004)), n=n)
        Hh_, cyy = 2.1, 0.0
        simg = heat_image(S, -np.abs(S).max(), np.abs(S).max(), cmap="div", height=2 * Hh_).move_to([-3.5, cyy, 0])
        pimg = heat_image(ph, -np.abs(ph).max(), np.abs(ph).max(), cmap="div", height=2 * Hh_).move_to([3.5, cyy, 0])
        fr1 = Rectangle(width=2 * Hh_, height=2 * Hh_, stroke_color=P.dim, stroke_width=2).move_to([-3.5, cyy, 0])
        fr2 = Rectangle(width=2 * Hh_, height=2 * Hh_, stroke_color=P.dim, stroke_width=2).move_to([3.5, cyy, 0])
        ttl1 = MathTex(r"s(x,y)", font_size=34, color=C_S).move_to([-3.5, cyy + Hh_ + 0.4, 0])
        ttl2 = MathTex(r"\phi(x,y)", font_size=34, color=C_PHI).move_to([3.5, cyy + Hh_ + 0.4, 0])
        mid = Eq([("lap", r"\nabla^2", C_J), ("phi", r"\phi", C_PHI), ("eq", "="), ("m", "-"),
                  ("sk", r"\frac{s}{k}", (C_S, C_K))], size=40, x=0, y=0.4)
        arrow_mid = Arrow([-1.0, -0.4, 0], [1.0, -0.4, 0], buff=0, color=C_HI, stroke_width=6)
        psolve = Tex("solve", font_size=26, color=C_HI).move_to([0, -0.85, 0])
        # flux arrows  J = -k grad(phi),  k = 1
        gy, gx = np.gradient(ph, xs_, xs_)
        flux = VGroup()
        for uu in np.linspace(0.1, 0.9, 11):
            for vv in np.linspace(0.1, 0.9, 11):
                i, j = int(round(uu * (n - 1))), int(round(vv * (n - 1)))
                dxv, dyv = -gx[j, i], -gy[j, i]
                L = np.hypot(dxv, dyv)
                if L < 0.15:
                    continue
                ln = min(0.4, 0.4 * L)
                c = np.array([3.5 + (2 * uu - 1) * Hh_, cyy + (2 * vv - 1) * Hh_, 0])
                d = np.array([dxv, dyv, 0]) / L
                flux.add(Arrow(c - d * ln / 2, c + d * ln / 2, buff=0, color=P.emph, stroke_width=3,
                               tip_length=0.12, max_tip_length_to_length_ratio=0.5))
        jl = MathTex(r"\mathbf J=-k\nabla\phi", font_size=30, color=C_J).move_to([3.5, cyy - Hh_ - 0.45, 0])
        self.beat_seq("Here a computer solves Poisson's equation. On the left is the source distribution: a "
                      "source, in blue, and a sink, in red. On the right is the potential it produces.",
                      [[FadeIn(simg), FadeIn(fr1), FadeIn(ttl1)], [FadeIn(mid)],
                       [GrowArrow(arrow_mid), FadeIn(psolve)], [FadeIn(pimg), FadeIn(fr2), FadeIn(ttl2)], W(2)],
                      frac=0.92)
        self.beat_seq("Now draw the flux, minus k grad phi. Arrows leave the source, and arrive at the sink, "
                      "curving through the space between. In between nothing is created or destroyed, so the "
                      "divergence is zero, and the potential has no hill or valley there. Only sources can make "
                      "them. That is a hint of something we will meet again: potential fields are smooth.",
                      [[pimg.animate.set_opacity(0.55)], [LaggedStart(*[FadeIn(a) for a in flux], lag_ratio=0.01)],
                       [FadeIn(jl)], W(3)], frac=0.92)
        clear(self)

    # =========================================================================
    # 6. Table 3.1
    # =========================================================================
    def act6(self):
        sk1 = Eq([("J", r"\mathbf J", C_J), ("eq", "="), ("m", "-"), ("k", "k", C_K), ("n", r"\nabla", C_J),
                  ("phi", r"\phi", C_PHI)], size=34, x=-4.6, y=3.35)
        sk2 = Eq([("n", r"\nabla", C_J), ("c", r"\cdot"), ("J", r"\mathbf J", C_J), ("eq", "="), ("s", "s", C_S)],
                 size=34, x=0.2, y=3.35)
        sk3 = Eq([("lap", r"\nabla^2", C_J), ("phi", r"\phi", C_PHI), ("eq", "="), ("m", "-"),
                  ("sk", r"\frac{s}{k}", (C_S, C_K))], size=34, x=4.9, y=3.35)
        rows = [("Gravitation", ("U",), ("\\mathbf g", "+", "", "U"), "mass density", r"\rho"),
                ("Magnetostatics", ("V",), ("\\mathbf B", "-", "", "V"), "magnetization divergence",
                 r"-\nabla\cdot\mathbf M"),
                ("Electrostatics", ("V",), ("\\mathbf E", "-", "", "V"), "charge density", r"\rho_e"),
                ("Heat flow", ("T",), ("\\mathbf q", "-", "k", "T"), "volumetric heat production", "A"),
                ("Groundwater flow", ("h",), ("\\mathbf v", "-", "K", "h"), "fluid sources/sinks", "q"),
                ("Chemical diffusion", ("C",), ("\\mathbf J", "-", "D", "C"), "chemical sources/sinks", "S")]
        X_F, X_P, X_J, X_T, X_S = -6.7, -3.3, -1.0, 0.7, 5.9
        Y0, DY = 2.15, 0.62
        hdr = VGroup(Tex(r"\textbf{Field}", font_size=26).move_to([X_F + 0.6, Y0, 0]),
                     MathTex(r"\phi", font_size=30, color=C_PHI).move_to([X_P, Y0, 0]),
                     Tex(r"\textbf{Flux or field}", font_size=26, color=C_J).move_to([X_J, Y0, 0]),
                     Tex(r"\textbf{Source}", font_size=26, color=C_S).move_to([X_T + 1.0, Y0, 0]),
                     MathTex(r"s", font_size=30, color=C_S).move_to([X_S, Y0, 0]))
        rule = Line([-7.0, Y0 - 0.32, 0], [7.0, Y0 - 0.32, 0], color=P.dim, stroke_width=2)
        cap = Text("Table 3.1", font_size=22, color=P.dim).to_corner(DR, buff=0.3).shift(UP * 0.1)

        cells = []
        for i, (fld, (sym,), (vec, sgn, kk, pot), src, s_) in enumerate(rows):
            y = Y0 - DY * (i + 1)
            f_ = Tex(fld, font_size=26).move_to([X_F, y, 0]).align_to([X_F, 0, 0], LEFT)
            p_ = MathTex(sym, font_size=32, color=C_PHI).move_to([X_P, y, 0])
            sg = "+" if sgn == "+" else "-"
            spec = [("v", vec, C_J), ("eq", "="), ("sg", sg)]
            if kk:
                spec.append(("k", kk, C_K))
            spec += [("n", r"\nabla", C_J), ("p", pot, C_PHI)]
            j_ = Eq(spec, size=28).move_to([X_J, y, 0])
            t_ = Tex(src, font_size=24).move_to([X_T, y, 0]).align_to([X_T, 0, 0], LEFT)
            e_ = MathTex(s_, font_size=30, color=C_S).move_to([X_S, y, 0])
            cells.append((f_, p_, j_, t_, e_))

        def fill(i, gphi, gJ, gs):
            f_, p_, j_, t_, e_ = cells[i]
            cp = gphi.copy(); cj = gJ.copy(); cs = gs.copy()
            self.add(cp, cj, cs)
            return [FadeIn(f_), cp.animate.move_to(p_.get_center()), cj.animate.move_to(j_.get_center()),
                    cs.animate.move_to(e_.get_center())], [FadeOut(cp), FadeOut(cj), FadeOut(cs), FadeIn(p_), FadeIn(j_), FadeIn(e_),
                                                           FadeIn(t_)]

        gphi, gJ, gs = sk1[sk1.k["phi"]], sk1.p("J"), sk2[sk2.k["s"]]
        self.beat_seq("Now we can see what we have built. Three equations, with only the symbols changing from one "
                      "field to the next. Table 3.1 shows how each field fits the pattern.",
                      [[FadeIn(sk1), FadeIn(sk2)], [FadeIn(sk3)], [FadeIn(hdr), Create(rule), FadeIn(cap)], W(1)],
                      frac=0.9)
        said = ["In gravitation, the potential is U, the field is the gravitational acceleration, and the source "
                "is mass density.",
                "In magnetics, the potential V gives the magnetic field B. There are no free magnetic charges, so "
                "the source is the divergence of the magnetization.",
                "Electrostatics: the electric potential gives the electric field, and the source is electric "
                "charge density.",
                "In steady heat flow, temperature is the potential, heat flux is the field, and the source is the "
                "heat produced inside the rocks.",
                "Hydraulic head drives groundwater flow, with sources and sinks such as recharge and wells.",
                "And chemical concentration drives diffusion, with reactions as sources and sinks."]
        for i in range(6):
            a1, a2 = fill(i, gphi, gJ, gs)
            self.beat_seq(said[i], [a1, a2, W(1.5)], frac=0.8)
        # sign box on gravity vs the rest
        sg_g = cells[0][2][cells[0][2].k["sg"]]
        boxes = VGroup(*[SurroundingRectangle(cells[i][2][cells[i][2].k["sg"]], color=C_HI, buff=0.08, stroke_width=3)
                         for i in range(6)])
        self.beat_seq("Look at the signs. Gravity carries a plus, the others a minus. Those are conventions, not "
                      "physics, and each topic will tell you which one it uses, so watch for it.",
                      [[Create(boxes)], W(3), [FadeOut(boxes)]], frac=0.9)
        self.beat_seq("Different physics, the same equation. If you can solve Poisson's equation for gravity, you "
                      "have solved it for heat, for electricity, and for magnetics, and every property we derive "
                      "from it will apply to all of them: smoothness, superposition, and the ambiguity of "
                      "interpretation. We will see all three in the next videos.",
                      [[FadeOut(sk1), FadeOut(sk2)], W(4)], frac=0.9)
        clear(self)

    # =========================================================================
    def finale(self):
        eq = Eq([("lap", r"\nabla^2", C_J), ("phi", r"\phi", C_PHI), ("eq", "="), ("m", "-"),
                 ("sk", r"\frac{s}{k}", (C_S, C_K))], size=40)
        eqJ = Eq([("J", r"\mathbf J", C_J), ("eq", "="), ("m", "-"), ("k", "k", C_K), ("n", r"\nabla", C_J),
                  ("p", r"\phi", C_PHI)], size=34)
        eqd = Eq([("n", r"\nabla", C_J), ("c", r"\cdot"), ("J", r"\mathbf J", C_J), ("eq", "="), ("s", "s", C_S)], size=34)
        self.recap([(["A potential holds a whole vector field", eqJ],
                     "The gradient of a scalar potential gives the flux, or force, at every point. The flux is "
                     "minus k times the gradient."),
                    (["Conservation constrains the field", eqd],
                     "Bookkeeping on a small box shows that the divergence of the flux equals the source, in "
                     "steady state."),
                    (["One equation, many fields", eq],
                     "Combine the two, and potentials in gravity, magnetics, electrostatics, heat flow and "
                     "groundwater all satisfy Poisson's equation.")])
        self.closing(logo=None, voice="ElevenLabs", year=2027)


if __name__ == "__main__":
    config.quality = "low_quality"
    PotentialFields().render()
