"""
Video 16 -- Gravity of a buried sphere          (course notes, Section 6.5.1)

    AUDIO=0 manim -ql v16_buried_sphere.py BuriedSphere          # silent preview
    AUDIO=0 ONLY=potential manim -ql v16_buried_sphere.py BuriedSphere   # one section
    STOP=12 ...                                                  # stop after beat 12
    python v16_buried_sphere.py                                  # same, via plain python

Story (one method of BuriedSphere per section, called in order from script())
-----------------------------------------------------------------------------
  title_card   title, author, the three key points
  geometry     the body: a sphere of radius a and density contrast drho, centre at depth zc
  potential    the diagram shrinks to the left; observer P, distance R; integrate 1/D over
               the volume (the volume element is shown enlarged)  ->  U = G M / R
  gravity      same diagram; differentiate in z  ->  gz(x) = (4/3) pi G drho a^3 zc / (x^2+zc^2)^(3/2)
  profile      the worked example: amplitude, depth from width, what cannot be separated
  summary      recap, credits, captions files

How the file is laid out (the same in every video)
--------------------------------------------------
  1. this docstring: how to run it, the story, the color roles
  2. imports, color roles C_*, the model numbers, and asserts that check every number
     quoted in the narration
  3. module helpers for the equation column (Q, note, W, cm)
  4. the Lecture subclass:
       script()        only a table of contents: one self.section(name, method) per section
       one method per section, in story order, each with a short docstring saying what it
       shows and what it leaves on screen for the next one
       drawing helpers used by several sections (setup_diagram, integration_overlays)
  Objects that live across sections are kept in self.D (the diagram) and nowhere else.
  Shared drawing code lives outside the video: lecture_base.py (beats, sizes, E, clear),
  eqsteps.py (equation steps), elements3d.py (3D volume elements, zoom callouts).

Colors (roles for this video; kingfisher slots)
-----------------------------------------------
    C_G      = P.ink[1]  gravity, the vector field
    C_U      = P.ink[2]  the potential U
    C_RHO    = P.ink[4]  density contrast and mass (physical properties are warm)
    C_DEPTH  = P.ink[3]  depth to the centre, zc
    C_RADIUS = P.ink[5]  radius, a
    C_HI     = P.a[0]    one thing at a time that we want you to look at
    other geometry (R, r, D, theta) stays in the default text color / P.dim
Caution (kingfisher): c0/c1 and c4/accent[1] collapse for red-green color blindness, so
those pairs are never used as two roles that must be told apart.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # lecture_notes/source
from lecture_base import *
from eqsteps import *
from elements3d import spherical_element_2d, zoom_lines
from scipy.integrate import dblquad
from scipy.optimize import brentq

# ---- roles ------------------------------------------------------------------
C_G = P.ink[1]
C_U = P.ink[2]
C_RHO = P.ink[4]
C_RADIUS = P.ink[5]
C_DEPTH = P.ink[3]
C_HI = P.a[0]
C_GEO = P.dim

# ---- the model used in the plots -------------------------------------------
GC = 6.6743e-11
DEPTH, RADIUS, RHO = 3.0, 1.0, 600.0          # km, km, kg m^-3  (the worked example: plots and narration)

# ---- the schematic diagram (only sets the drawing, so it can change freely) ----
DIAG_DEPTH, DIAG_RADIUS = 4.0, 2.0            # sphere, in diagram km
DIAG_PX = 2.9                                 # observer P, km to the right of the centre
DIAG_HALF, DIAG_BASE = 4.3, 6.9               # ground: half width and depth shown, km
DV_THETA = 55 * DEGREES                       # the volume element: angle from the R line ...
DV_R = 0.75                                   # ... and radius, as a fraction of the sphere's
BIG = dict(origin_x=0.0, scale=0.8, origin_y=1.6)      # geometry: centred
SMALL = dict(origin_x=-4.45, scale=0.6, origin_y=1.9)  # potential, gravity: left of the equations
TREE = pathlib.Path(__file__).resolve().parents[2] / "resources" / "tree.svg"


def gz_mgal(x_km, zc_km, a_km, drho):
    """vertical gravity of a buried sphere [mGal];  x, zc, a in km, drho in kg/m^3"""
    x, zc, a = x_km * 1e3, zc_km * 1e3, a_km * 1e3
    return 4 / 3 * np.pi * GC * drho * a ** 3 * zc / (x ** 2 + zc ** 2) ** 1.5 * 1e5


# ---- checks (run every time the file is imported) -------------------------------
_R, _a, _dr = 3500.0, 1000.0, 600.0
_U_num = 2 * np.pi * GC * _dr * dblquad(
    lambda th, r: r ** 2 * np.sin(th) / np.sqrt(_R ** 2 + r ** 2 - 2 * _R * r * np.cos(th)),
    0, _a, 0, np.pi)[0]
_U_ana = 4 / 3 * np.pi * GC * _dr * _a ** 3 / _R
assert abs(_U_num / _U_ana - 1) < 1e-6                     # integral = (4/3) pi G drho a^3 / R

_h = 1.0                                                    # d/dz of U by finite differences
_U = lambda x, z, zc=3000.0: 4 / 3 * np.pi * GC * _dr * _a ** 3 / np.hypot(x, zc - z)
_gz_fd = (_U(1500.0, _h) - _U(1500.0, -_h)) / (2 * _h) * 1e5
assert abs(_gz_fd / gz_mgal(1.5, 3.0, 1.0, 600.0) - 1) < 1e-6

GMAX0 = gz_mgal(0, DEPTH, RADIUS, RHO)
assert abs(GMAX0 - 1.864) < 0.001                           # "about 1.9 mGal"
X_HALF_OVER_ZC = np.sqrt(2 ** (2 / 3) - 1)
assert abs(brentq(lambda x: gz_mgal(x, DEPTH, RADIUS, RHO) - GMAX0 / 2, 0, 10) / DEPTH
           - X_HALF_OVER_ZC) < 1e-9                         # x_half = zc sqrt(2^(2/3) - 1)
assert abs(2 * X_HALF_OVER_ZC - 1.533) < 0.001              # w = 1.53 zc
assert abs(1 / (2 * X_HALF_OVER_ZC) - 0.652) < 0.001        # zc = 0.65 w
assert np.allclose(gz_mgal(np.linspace(-9, 9, 50), 3.0, 2.0, 75.0),      # a -> 2a, drho -> drho/8
                   gz_mgal(np.linspace(-9, 9, 50), 3.0, 1.0, 600.0))


# ---- the equation column (potential and gravity sections) ----------------------
CX, YM, MW = 2.6, 3.05, 8.5           # centre x, main row y, max width
YL = 2.15                             # operation / explanation line


def Q(*parts, y=YM, size=FS_NORMAL, colors=None, maxw=MW, x=CX):
    """An equation in the right-hand column (see E in lecture_base)."""
    m = E(*parts, size=size, colors=colors)
    fit(m, maxw)
    return m.move_to([x, y, 0])


def note(t, y=YL):
    """A one-line remark in the column, above the helper equations."""
    return label(t, y=y, x=CX, size=FS_SMALL)


W = lambda w: (None, w)                         # beat_seq step: a pause of relative length w
cm = lambda i: {0: C_U, i: C_RHO}              # colors: U, and the drho at piece i


class BuriedSphere(Lecture):
    AUDIO = None          # None: follow the AUDIO env var (AUDIO=0 -> silent, timed from word count)

    # ================================================================ the video
    def script(self):
        self.section("title", self.title_card)
        self.section("geometry", self.geometry)
        self.section("potential", self.potential)
        self.section("gravity", self.gravity)
        self.section("profile", self.profile)
        self.section("summary", self.summary)

    # ---------------------------------------------------------------- title
    def title_card(self):
        """Title, author and the three key points."""
        self.opening("Gravity of a buried sphere", "Derrick Hasterok", caption="",
                unit="Gravity & Magnetics", chapter="6.5.1",
                key_points=[("Potential first, then gravity",
                        "First we integrate over the volume of the sphere to find its potential, then we differentiate to get the vertical gravity."),
                        ("Density contrast and radius",
                        "The mass is recoverable, but the dimensions and density contrast are not."),
                        ("Depth from anomaly width",
                        "We will show that a simple back-of-the-envelope calculation can give the depth to the center of the sphere from the width of the anomaly.")])

    # -------------------------------------------------------------- geometry
    def geometry(self):
        """The body: ground, axes, the sphere, its depth zc, radius a and contrast drho.
        Leaves the diagram (self.D, centred) on screen."""
        D = self.D = self.setup_diagram(**BIG)
        self.beat_seq("Consider a pluton, an igneous intrusion with roughly spherical shape.  To find the gravity, we'll approximate the body as a buried sphere.",
                [[FadeIn(D["ground"]), FadeIn(D["tree"]), FadeIn(D["zax"]), FadeIn(D["zl"]), FadeIn(D["xax"]), FadeIn(D["xl"])],
                 [FadeIn(D["sphere"], scale=0.6)]])
        self.beat_seq("The sphere is centered at a depth, {C_DEPTH|*z sub c*}, below the surface, with a radius, {C_RADIUS|*a*}, and has a uniform density contrast, {C_RHO|*delta rho*}, with the surrounding country rock.",
                [[FadeIn(D["c_dot"])], [FadeIn(D["zc_line"]), FadeIn(D["zc_label"])],
                 [FadeIn(D["a_line"]), FadeIn(D["a_label"]), FadeIn(D["rho"])]])

    # ------------------------------------------------------------- potential
    def potential(self):
        """The diagram shrinks to the left.  Observer P, distance R, then the
        potential as an integral over the volume, worked out to U = G M / R.
        Leaves on screen: the diagram (self.D) with P and R; everything else is cleared
        by the next section."""
        D0, D = self.D, self.setup_diagram(**SMALL)
        moved = ("ground", "tree", "zax", "zl", "xax", "xl", "sphere", "c_dot", "rho",
                 "a_line", "a_label")
        # zc is not needed for the potential (it comes back for gravity)
        self.step(*[ReplacementTransform(D0[k], D[k]) for k in moved],
                  FadeOut(D0["zc_line"]), FadeOut(D0["zc_label"]), t=1.2)
        self.D = D
        O = self.integration_overlays(D)

        # ---- the main equation, in its successive forms -------------------------
        M1 = Q("U", "=", "G", r"\Delta\rho", r"\int_V", r"\frac{1}{D}", "dv", colors=cm(3))
        M1a = Q("U", "=", "G", r"\Delta\rho", r"\int_0^a", r"\int_0^\pi", r"\int_0^{2\pi}", r"\frac{1}{D}", "dv",
                colors=cm(3))
        M2 = Q("U", "=", "G", r"\Delta\rho", r"\int_0^a", r"\int_0^\pi", r"\int_0^{2\pi}", r"\frac{1}{D}",
               "r^2", r"\sin\theta", r"d\phi", r"d\theta", "dr", colors=cm(3))
        M3 = Q("U", "=", r"2\pi", "G", r"\Delta\rho", r"\int_0^a", r"\int_0^\pi", r"\frac{1}{D}",
               "r^2", r"\sin\theta", r"d\theta", "dr", colors=cm(4))
        M4 = Q("U", "=", r"2\pi", "G", r"\Delta\rho", r"\int_0^a", r"\int_{R-r}^{R+r}", r"\frac{1}{D}",
               "r^2", r"\frac{D\,dD}{R\,r}", "dr", colors=cm(4))
        M5 = Q("U", "=", r"2\pi", "G", r"\Delta\rho", r"\int_0^a", r"\int_{R-r}^{R+r}",
               r"\frac{r\,r\,D\,dD}{D\,R\,r}", "dr", colors=cm(4))
        M6 = Q("U", "=", r"2\pi", "G", r"\Delta\rho", r"\int_0^a", r"\int_{R-r}^{R+r}", r"\frac{r}{R}", "dD", "dr",
               colors=cm(4))
        M7 = Q("U", "=", r"2\pi", "G", r"\Delta\rho", r"\int_0^a", r"\frac{r}{R}", "2r", "dr", colors=cm(4))
        M8 = Q("U", "=", r"4\pi", "G", r"\Delta\rho", r"\int_0^a", r"\frac{r^2}{R}", "dr", colors=cm(4))
        M9 = Q("U", "=", r"4\pi", "G", r"\Delta\rho", r"\frac{a^3}{3R}", colors=cm(4))
        M10 = Q("U", "=", r"\tfrac{4}{3}\pi", "G", r"\Delta\rho", "a^3", r"\frac{1}{R}", size=FS_LARGE, colors=cm(4))
        M11 = Q("U", "=", r"\frac{G}{R}", "(", r"\tfrac{4}{3}\pi", "a^3", r"\Delta\rho", ")", size=FS_LARGE,
                colors={0: C_U, 6: C_RHO})
        M12 = Q("U", "=", r"\frac{G}{R}", "M", size=FS_LARGE, colors={0: C_U, 3: C_RHO})
        M13 = Q("U", "=", r"\frac{G\,M}{R}", size=FS_HUGE, colors={0: C_U})
        Mdef = Q("M", "=", r"\tfrac{4}{3}\pi", "a^3", r"\Delta\rho", size=FS_LARGE, y=0.9, colors={0: C_RHO, 4: C_RHO})

        # ---- helper equations (the ingredients) ---------------------------------
        H1 = Q("D^2", "=", r"R^2 + r^2", r"-2Rr\cos\theta", y=1.3, colors={0: C_HI})
        H2a = Q("dv", "=", "dr", r"\cdot", r"r\,d\theta", r"\cdot", r"r\sin\theta\,d\phi", y=0.2, colors={0: C_HI})
        H2 = Q("dv", "=", "r^2", r"\sin\theta", r"d\phi", r"d\theta", "dr", y=0.2, colors={0: C_HI})
        H3 = Q(r"\int_0^{2\pi}", r"d\phi", "=", r"2\pi", y=0.2)
        H1a = Q(r"d\left(D^2\right)", "=", r"d\left(R^2 + r^2\right)", "-", r"d\left(2Rr\cos\theta\right)", y=1.3,
                colors={0: C_HI})
        H1b = Q(r"2D\,dD", "=", "0", "+", r"2Rr\sin\theta\,d\theta", y=1.3, colors={0: C_HI})
        H1c = Q(r"2D\,dD", "=", r"2Rr\sin\theta\,d\theta", y=1.3, colors={0: C_HI})
        H1d = Q(r"D\,dD", "=", r"R\,r\sin\theta\,d\theta", y=1.3, colors={0: C_HI})
        H1e = Q(r"\frac{D\,dD}{R\,r}", "=", r"\sin\theta\,d\theta", y=1.3)
        H1f = Q(r"\sin\theta\,d\theta", "=", r"\frac{D\,dD}{R\,r}", y=1.3)
        La = Q(r"\theta=0:\quad D^2 = R^2 + r^2 - 2Rr = (R-r)^2 \;\Rightarrow\; D = R-r", y=-0.8, size=FS_NORMAL)
        Lb = Q(r"\theta=\pi:\quad D^2 = R^2 + r^2 + 2Rr = (R+r)^2 \;\Rightarrow\; D = R+r", y=-1.7, size=FS_NORMAL)
        E1 = Q(r"\int_{R-r}^{R+r}", "dD", "=", r"\Big[D\Big]_{R-r}^{R+r}", "=", r"(R+r)-(R-r)", "=", "2r",
               y=0.5, size=FS_NORMAL)
        E2 = Q(r"\int_0^a r^2\,dr", "=", r"\Big[\tfrac{r^3}{3}\Big]_0^a", "=", r"\tfrac{a^3}{3}", y=0.5, size=FS_NORMAL)
        box = SurroundingRectangle(M10, color=C_HI, buff=0.15, stroke_width=LW_LIGHT)

        # ------------------------------------------------------------------ the beats
        self.beat_seq("We measure the gravitational field at an observation point, *P*, which could be anywhere along Earth's surface.",
                [[FadeIn(D["observer"]), FadeIn(D["label_observer"])]])
        self.beat_seq("The distance from the observer to the center of the sphere we will call *R*.",
                [[Create(D["R_line"]), FadeIn(D["R_label"])]])
        self.beat("To find the gravity at this point, we will actually start by calculating the gravitational potential of the sphere at the observation point.")

        self.beat_seq("To find the potential at the observation point, we add up the contribution of every small volume element, which is the gravitational constant times its mass, divided by its distance, D, from the observer. That is an integral over the volume of the sphere.",
                [[FadeIn(D["dv_dot"]), FadeIn(D["dv_label"]), Create(D["D_line"]), FadeIn(D["D_label"])],
                *self.reveal_steps(M1, [[0, 1], [2, 3], 4, 5, 6], rest="last"), W(2)], frac=0.9)

        self.beat_seq("An element at radius, r, and at an angle, theta, from the line to the observer, is a distance, D, away. The law of cosines gives that distance.",
                [[Create(D["r_line"]), FadeIn(D["r_circle"]), FadeIn(D["r_label"]), Create(O["arc"]), FadeIn(O["theta"])],
                [FadeIn(H1)], W(3)], frac=0.92)

        # ---- limits, one at a time, each tied to the picture --------------------
        n1, n2, n3 = (note(r"$r$ runs from the center out to the surface: $0$ to $a$"),
                      note(r"$\theta$ swings from toward the observer to away: $0$ to $\pi$"),
                      note(r"$\phi$ goes once around the axis: $0$ to $2\pi$"))
        self.beat_seq("To cover the whole sphere we need limits. Replace the volume integral with three. First, the radius, r, runs from the center out to the surface, so from zero to a.",
                [[Rearr(M1, M1a, slides=[(0, 0), (1, 1), (2, 2), (3, 3), (5, 7), (6, 8)],
                defer=[4, 5, 6], run_time=1.2)],
                [FadeIn(n1), Create(O['rad_line'])],
                [*reveal(M1a, 4)], W(3), [FadeOut(n1), FadeOut(O['rad_line'])]], frac=0.95)
        self.beat_seq("Second, the angle, theta, is measured from the line to the observer. It starts at zero, pointing straight at the observer, and swings round to pi, pointing directly away.",
                [[FadeIn(n2), O['arc'].animate.set_color(C_HI)], [*reveal(M1a, 5)], W(3),
                [FadeOut(n2), O['arc'].animate.set_color(P.text)]], frac=0.95)
        self.beat_seq("Third, for each radius and angle, the element sits on a ring around the axis. The angle, phi, takes it once around that ring, from zero to two pi.",
                [[FadeIn(n3), Create(O['ring'])], [*reveal(M1a, 6)], W(3), [FadeOut(n3), FadeOut(O['ring'])]],
                frac=0.95)

        # ---- the volume element --------------------------------------------------
        # shown enlarged below the equations, joined to the dv point by zoom lines
        elem = spherical_element_2d(eq=None, turn=135*DEGREES, tilt=15*DEGREES)
        elem.scale_to_fit_height(2.4).move_to([CX, -2.1, 0])
        p = D["dv_dot"].get_center()
        near = sorted((c.get_center() for c in elem.corners), key=lambda q: np.linalg.norm(q - p))[:2]
        zoom = zoom_lines(p, elem[0][0], ends=near)
        self.beat_seq("The volume element has three edges. One along r has length d r. One along theta is an arc of length r d theta. And the one along phi is an arc on the ring, whose radius is r sine theta, so its length is r sine theta d phi. The volume is the product of the three edges.",
                [[Create(zoom)], [FadeIn(elem)], [FadeIn(H2a)], W(4)], frac=0.95)
        self.beat_seq("Multiplying them out gives the volume element in spherical coordinates.",
                [[FadeOut(H2a), FadeIn(H2)], W(2)], frac=0.9)

        arr = sub_arrow(VGroup(*H2[2:7]), M1a[8], angle=PI / 2.4)
        self.beat_seq("Now substitute this volume element into the integral. The d v is replaced by the right-hand side.",
                [[Create(arr)], W(1),
                [Rearr(M1a, M2, slides=[(i, i) for i in range(8)],
                copies=[(list(H2[2:7]), [8, 9, 10, 11, 12])], run_time=2.0),
                FadeOut(arr)], W(3)], frac=0.95)

        # ---- the phi integral ----------------------------------------------------
        self.beat_seq("Nothing in the integrand depends on phi, so that integral can be done on its own. It is just the angle swept out, two pi.",
                [[FadeOut(H2), FadeOut(elem), FadeOut(zoom), FadeIn(H3)], W(2)], frac=0.9)
        xs = VGroup(cross(M2[6]), cross(M2[10]))
        arr_a = sub_arrow(H3[3], M2[6], angle=PI / 2.4)
        self.beat_seq("Cross out the phi integral and its differential, and bring the two pi out to the front.",
                [[Create(arr_a), Create(xs)], W(1.5),
                [Rearr(M2, M3, slides=[(0, 0), (1, 1), (2, 3), (3, 4), (4, 5), (5, 6), (7, 7), (8, 8), (9, 9), (11, 10), (12, 11)],
                copies=[([H3[3]], [2])], run_time=2.2), FadeOut(arr_a), FadeOut(xs)],
                W(3), [FadeOut(H3)]], frac=0.95)

        # ---- the theta integral: differentiate the law of cosines ----------------
        lb1 = note(r"differentiate both sides of the law of cosines")
        self.beat_seq("The theta integral is harder. But there is a trick. Go back to the law of cosines, and differentiate both sides.",
                [[FadeIn(lb1)], W(1.5),
                [Rearr(H1, H1a, slides=[(1, 1)], run_time=1.6)], W(3)], frac=0.95)
        lb2 = note(r"$R$ and $r$ are constants, so their change is zero")
        xs2 = cross(H1a[2])
        self.beat_seq("R and r are constants, so R squared plus r squared does not change. Its differential is zero.",
                [[FadeOut(lb1), FadeIn(lb2)], [Create(xs2)], W(2.5)], frac=0.95)
        lb3 = note(r"$d(D^2)=2D\,dD$  and  $d(\cos\theta)=-\sin\theta\,d\theta$")
        self.beat_seq("The differential of D squared is two D, d D. The differential of cosine theta is minus sine theta, d theta. So minus two R r times that gives plus two R r sine theta, d theta.",
                [[FadeOut(lb2), FadeOut(xs2), FadeIn(lb3)], W(1),
                [Rearr(H1a, H1b, slides=[(1, 1)], run_time=1.8)], W(4)], frac=0.95)
        self.beat_seq("Drop the zero.",
                [[FadeOut(lb3)], [Rearr(H1b, H1c, slides=[(0, 0), (1, 1), (4, 2)], run_time=1.4)], W(2)],
                frac=0.9)
        opl = op_under(H1c[0], r"\div 2"); opr = op_under(H1c[2], r"\div 2")
        lb4 = note(r"divide both sides by 2")
        self.beat_seq("Divide both sides by two.",
                [[FadeIn(lb4)], [FadeIn(opl), FadeIn(opr)], W(1.5),
                [FadeOut(opl), FadeOut(opr), Rearr(H1c, H1d, slides=[(1, 1)], run_time=1.5)], W(2.5),
                [FadeOut(lb4)]], frac=0.95)
        opl = op_under(H1d[0], r"\div R\,r"); opr = op_under(H1d[2], r"\div R\,r")
        lb5 = note(r"divide both sides by $R\,r$")
        self.beat_seq("Then divide both sides by R r.",
                [[FadeIn(lb5)], [FadeIn(opl), FadeIn(opr)], W(1.5),
                [FadeOut(opl), FadeOut(opr), Rearr(H1d, H1e, slides=[(1, 1)], run_time=1.5)], W(2.5),
                [FadeOut(lb5)]], frac=0.95)
        self.beat_seq("Swap the sides, so that we have an expression for sine theta, d theta.",
                [[Rearr(H1e, H1f, slides=[(0, 2), (1, 1), (2, 0)], run_time=1.8)], W(3)], frac=0.92)

        # ---- limits for D ----------------------------------------------------------
        self.beat_seq("Before we substitute, we need new limits, because the variable is changing from theta to D. When theta is zero, the element is on the near side of the shell, directly between us and the center. The law of cosines gives D equal to R minus r.",
                [[Create(O['near'])], [FadeIn(La)], W(4)], frac=0.95)
        self.beat_seq("When theta is pi, the element is on the far side of the shell, and D is R plus r.  So as theta goes from zero to pi, D goes from R minus r to R plus r.",
                [[FadeOut(O['near']), Create(O['far'])], [FadeIn(Lb)], W(4), [FadeOut(O['far'])]], frac=0.95)

        arr2 = sub_arrow(H1f[2], M3[9], angle=PI / 2.4)
        lb6 = note(r"$\theta:\ 0\to\pi$  becomes  $D:\ R-r\to R+r$")
        self.beat_seq("Now substitute. Sine theta, d theta, is replaced by D, d D over R r, and the limits of the integral become R minus r to R plus r.",
                [[Create(arr2), FadeIn(lb6)], W(1.5),
                [Rearr(M3, M4, slides=[(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (7, 7), (8, 8), (11, 10)],
                copies=[([H1f[2]], [9])], run_time=2.2), FadeOut(arr2), FadeOut(lb6)],
                       W(4), [FadeOut(La), FadeOut(Lb), FadeOut(H1f)]], frac=0.95)

        # ---- simplify the integrand --------------------------------------------------
        self.beat_seq("Combine the three factors into one fraction. Writing r squared as r times r makes the cancellation easier to see.",
                [[Rearr(M4, M5, slides=[(i, i) for i in range(7)] + [(10, 8)], run_time=1.8)], W(3)],
                frac=0.92)
        gl = M5[7]
        xs3 = VGroup(glyph_cross(gl[2]), glyph_cross(gl[6]), glyph_cross(gl[1]), glyph_cross(gl[8]))
        self.beat_seq("The D in the numerator cancels the D in the denominator. And one of the r's in the numerator cancels the r in the denominator.",
                [[Create(xs3[0]), Create(xs3[1])], W(1.5), [Create(xs3[2]), Create(xs3[3])], W(3)],
                frac=0.95)
        self.beat_seq("What remains is r over R, times d D.",
                [[FadeOut(xs3), Rearr(M5, M6, slides=[(i, i) for i in range(7)] + [(8, 9)], run_time=1.6)],
                W(3)], frac=0.92)

        # ---- the D integral -------------------------------------------------------------
        self.beat_seq("The integral of d D is simply D, evaluated at the limits. That is R plus r, minus R minus r, which is two r.",
                [*self.reveal_steps(E1, [[0, 1], [2, 3], [4, 5], [6, 7]], rest="last"), W(3)], frac=0.95)
        arr3 = sub_arrow(E1[7], M6[6], angle=-PI / 2.6, from_dir=DOWN, to_dir=UP)
        xs4 = VGroup(cross(M6[6]), cross(M6[8]))
        self.beat_seq("Replace the D integral with two r.",
                [[Create(xs4)], W(1),
                [FadeOut(xs4), Rearr(M6, M7, slides=[(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (7, 6), (9, 8)],
                copies=[([E1[7]], [7])], run_time=2.0)], W(3), [FadeOut(E1)]], frac=0.95)
        lb7 = note(r"$2\pi \times 2 = 4\pi$  and  $\dfrac{r}{R}\times r=\dfrac{r^2}{R}$", y=YL)
        self.beat_seq("The two combines with the two pi to make four pi, and the extra r multiplies the r over R to give r squared over R.",
                [[FadeIn(lb7)], W(1.5),
                [Rearr(M7, M8, slides=[(0, 0), (1, 1), (3, 3), (4, 4), (5, 5), (8, 7)], run_time=1.8)],
                W(3), [FadeOut(lb7)]], frac=0.95)

        # ---- the r integral --------------------------------------------------------------
        self.beat_seq("Only the r integral is left. The R in the denominator does not depend on r, so it stays outside. The integral of r squared is r cubed over three, and evaluating it from zero to a gives a cubed over three.",
                [*self.reveal_steps(E2, [[0], [1, 2], [3, 4]], rest="last"), W(3)], frac=0.95)
        arr4 = sub_arrow(E2[4], M8[6], angle=-PI / 2.6, from_dir=DOWN, to_dir=UP)
        self.beat_seq("Put that back into the potential.",
                [[Create(arr4)], W(1),
                [FadeOut(arr4), Rearr(M8, M9, slides=[(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)],
                run_time=1.8)], W(3), [FadeOut(E2)]], frac=0.95)
        self.beat_seq("The three in the denominator joins the four pi, giving four thirds pi. This is the potential of a uniform sphere.",
                [[Rearr(M9, M10, slides=[(1, 1), (0, 0), (3, 3), (4, 4)], run_time=1.8), Create(box)],
                W(4)], frac=0.95)

        # ---- mass --------------------------------------------------------------------------
        self.beat_seq("Now regroup. Move G next to the one over R, and gather the other factors in brackets.",
                [[FadeOut(box)],
                [Rearr(M10, M11, slides=[(0, 0), (1, 1), (2, 4), (5, 5), (4, 6)], run_time=2.2)], W(3)],
                frac=0.95)
        self.beat_seq("The bracket is four thirds pi a cubed, times the contrast. That is the volume of the sphere times the density contrast, which is the excess mass, M.",
                [[Rearr(None, Mdef, copies=[([M11[4], M11[5], M11[6]], [2, 3, 4])], run_time=1.8)],
                W(2),
                [Rearr(M11, M12, slides=[(0, 0), (1, 1), (2, 2)], run_time=1.6)], W(3)], frac=0.95)
        self.beat_seq("So the potential is G M over R. Outside the sphere, it is exactly the potential of a point mass at its center. The sphere attracts as if all of its excess mass were concentrated there.",
                [[Rearr(M12, M13, slides=[(0, 0), (1, 1)], run_time=1.6)], W(6)], frac=0.95)

    # --------------------------------------------------------------- gravity
    def gravity(self):
        """Same diagram: differentiate the potential in z to get the vertical
        gravity gz(x).  Brings back zc and marks x.  Clears everything at the end."""
        D = self.D
        keep = [D[k] for k in ("ground", "tree", "zax", "zl", "xax", "xl", "sphere", "c_dot", "rho",
                               "a_line", "a_label", "observer", "label_observer", "R_line", "R_label")]
        clear(self, *keep)
        # x: horizontal distance from above the centre to the observer
        top = np.array([D["C"][0], D["P"][1], 0])
        x_brace = BraceBetweenPoints(top, D["P"], direction=UP, buff=0.12, color=P.text)
        x_label = MathTex("x", font_size=FS_NORMAL).next_to(x_brace, UP, buff=0.08)

        YG = 3.4
        Uref = Q("U", "=", r"\tfrac{4}{3}\pi", "G", r"\Delta\rho", "a^3", r"\frac{1}{R}", y=YG, size=FS_NORMAL,
                 colors=cm(4))
        g1 = Q("g_z", "=", r"\frac{\partial}{\partial z}", "U", y=2.4, size=FS_LARGE, colors={0: C_G, 3: C_U})
        g2 = Q("g_z", "=", r"\frac{\partial}{\partial z}", r"\Big[", r"\tfrac{4}{3}\pi", "G", r"\Delta\rho",
               "a^3", r"\frac{1}{R}", r"\Big]", y=2.4, size=FS_NORMAL, colors={0: C_G, 6: C_RHO})
        g3 = Q("g_z", "=", r"\tfrac{4}{3}\pi", "G", r"\Delta\rho", "a^3", r"\frac{\partial}{\partial z}",
               r"\frac{1}{R}", y=2.4, size=FS_NORMAL, colors={0: C_G, 4: C_RHO})
        Rdef = Q("R", "=", r"\left[x^2 + (z_c - z)^2\right]^{1/2}", y=1.4, size=FS_NORMAL, colors={0: C_HI})
        d1 = Q(r"\frac{\partial}{\partial z}", "R^{-1}", "=", "-R^{-2}", r"\frac{\partial R}{\partial z}", y=0.45,
               size=FS_NORMAL)
        dR = Q(r"\frac{\partial R}{\partial z}", "=", r"\tfrac12\left[x^2 + (z_c - z)^2\right]^{-1/2}",
               r"\cdot 2(z_c - z)(-1)", "=", r"-\frac{z_c - z}{R}", y=-0.6, size=FS_NORMAL)
        d2 = Q(r"\frac{\partial}{\partial z}", "R^{-1}", "=", "-R^{-2}", r"\cdot", r"-\frac{z_c - z}{R}", y=0.45,
               size=FS_NORMAL)
        d3 = Q(r"\frac{\partial}{\partial z}", "R^{-1}", "=", r"\frac{z_c - z}{R^3}", y=0.45, size=FS_NORMAL)
        g4 = Q("g_z", "=", r"\tfrac{4}{3}\pi", "G", r"\Delta\rho", "a^3", r"\frac{z_c - z}{R^3}", y=2.4, size=FS_NORMAL,
               colors={0: C_G, 4: C_RHO})
        g4b = Q("g_z", "=", r"\tfrac{4}{3}\pi", "G", r"\Delta\rho", "a^3", r"\frac{z_c}{R^3}", y=2.4, size=FS_NORMAL,
                colors={0: C_G, 4: C_RHO})
        R0 = Q("R^3", "=", r"\left(x^2 + z_c^2\right)^{3/2}", y=1.1, size=FS_NORMAL, colors={0: C_HI})
        g5 = Q("g_z", "(x)", "=", r"\tfrac{4}{3}\pi", "G", r"\Delta\rho", "a^3",
               r"\frac{z_c}{\left(x^2 + z_c^2\right)^{3/2}}", y=2.4, size=FS_LARGE, colors={0: C_G, 5: C_RHO})
        gbox = SurroundingRectangle(g5, color=C_HI, buff=0.15, stroke_width=LW_LIGHT)

        self.beat_seq("A gravimeter measures the vertical component of gravity, so we differentiate the potential with respect to the vertical position of the observer. Here is the potential we just found, and here is the derivative.",
                      [[D["R_line"].animate.set_color(C_HI), D["R_label"].animate.set_color(C_HI),
                        FadeIn(D["zc_line"]), FadeIn(D["zc_label"]), FadeIn(x_brace), FadeIn(x_label)],
                       [FadeIn(Uref)], [FadeIn(g1)], W(3)], frac=0.95)
        arr5 = sub_arrow(Uref, g1[3], angle=-PI / 2.4, from_dir=DOWN, to_dir=UP)
        self.beat_seq("Substitute the potential into the derivative. The U is replaced by its expression, which we put inside brackets.",
                      [[Create(arr5)], W(1),
                       [Rearr(g1, g2, slides=[(0, 0), (1, 1), (2, 2)],
                              copies=[(list(Uref[2:7]), [4, 5, 6, 7, 8])], run_time=2.0), FadeOut(arr5)],
                       W(3)], frac=0.95)
        self.beat_seq("Only the one over R depends on z. Every other factor is a constant, so it can slide out in front of the derivative.",
                      [[Rearr(g2, g3, slides=[(0, 0), (1, 1), (4, 2), (5, 3), (6, 4), (7, 5), (2, 6), (8, 7)],
                              run_time=2.2)], W(4)], frac=0.95)
        self.beat_seq("With z positive down, the distance from the observer to the center of the sphere depends on x and on the difference between z c and z.",
                      [[FadeIn(Rdef)], W(3)], frac=0.95)
        self.beat_seq("To differentiate one over R, write it as R to the minus one. The derivative is minus R to the minus two, times the derivative of R. That is the chain rule.",
                      [[FadeIn(d1)], W(4)], frac=0.95)
        self.beat_seq("Now differentiate R. The power is one half, so we bring down a half and lower the power to minus a half. The chain rule gives a factor of the derivative of what is inside, which is two, times z c minus z, times minus one. The half and the two cancel, and what remains is minus z c minus z over R.",
                      [*self.reveal_steps(dR, [[0, 1], 2, 3, [4, 5]], rest="last"), W(4)], frac=0.95)
        arr6 = sub_arrow(dR[5], d1[4], angle=-PI / 2.4, from_dir=UP, to_dir=DOWN)
        self.beat_seq("Substitute that for the derivative of R.",
                      [[Create(arr6)], W(1),
                       [FadeOut(arr6), Rearr(d1, d2, slides=[(0, 0), (1, 1), (2, 2), (3, 3)],
                                             copies=[([dR[5]], [5])], run_time=1.8)], W(3), [FadeOut(dR)]],
                      frac=0.95)
        self.beat_seq("The two minus signs cancel, and R to the minus two times one over R is one over R cubed. So the derivative of one over R is z c minus z, over R cubed.",
                      [[Rearr(d2, d3, slides=[(0, 0), (1, 1), (2, 2)], run_time=1.8)], W(4)], frac=0.95)
        arr7 = sub_arrow(d3[3], g3[7], angle=-PI / 2.6)
        self.beat_seq("Substitute that for the derivative. The rest of the potential just comes along for the ride.",
                      [[Create(arr7)], W(1),
                       [FadeOut(arr7), Rearr(g3, g4, slides=[(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)],
                                             copies=[([d3[3]], [6])], run_time=2.0)], W(3),
                       [FadeOut(d3), FadeOut(Rdef)]], frac=0.95)
        lb8 = note(r"the observer is at the surface: $z = 0$", y=1.3)
        self.beat_seq("At the surface, z is zero, so z c minus z is just z c.",
                      [[FadeIn(lb8)], W(1.5),
                       [Rearr(g4, g4b, slides=[(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)], run_time=1.6)],
                       W(3)], frac=0.95)
        arr8 = sub_arrow(R0[2], g4b[6], angle=-PI / 2.6)
        self.beat_seq("And with z equal to zero, R is the square root of x squared plus z c squared. Put R cubed into the denominator, and we have the gravity anomaly of a buried sphere.",
                      [[FadeOut(lb8), FadeIn(R0)], W(2), [Create(arr8)], W(1),
                       [FadeOut(arr8), Rearr(g4b, g5, slides=[(0, 0), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)],
                                             run_time=2.0), Create(gbox)],
                       W(4)], frac=0.95)
        clear(self)

    # --------------------------------------------------------------- profile
    def profile(self):
        """The worked example (DEPTH, RADIUS, RHO): the anomaly, its amplitude and
        shape, burying deeper, radius vs contrast, depth from the width, and the
        order of interpretation.  Starts on an empty screen."""
        ax = Axes(x_range=[-12, 12, 4], y_range=[0, 2.2, 0.5], x_length=11.0, y_length=3.0,
                  axis_config={"include_tip": False, "font_size": FS_TINY, "color": P.text},
                  x_axis_config={"include_numbers": True},
                  y_axis_config={"include_numbers": True,
                                 "decimal_number_config": {"num_decimal_places": 1}}).move_to([0.3, 1.25, 0])
        xl_p = Tex(r"$x$ (km)", font_size=FS_SMALL).next_to(ax.x_axis, DOWN, buff=0.45)
        yl_p = Tex(r"$g_z$ (mGal)", font_size=FS_SMALL).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=0.55)
        u = ax.c2p(1, 0)[0] - ax.c2p(0, 0)[0]                  # screen units per km
        x0s = ax.c2p(0, 0)[0]
        ys = -1.5                                                # the surface in the schematic
        surf = Line([x0s - 12 * u, ys, 0], [x0s + 12 * u, ys, 0], color=P.text, stroke_width=LW_REGULAR)
        host = Rectangle(width=24 * u, height=ys + 3.95, stroke_width=0, fill_color=P.dim,
                         fill_opacity=0.10).move_to([x0s, (ys - 3.95) / 2 + 0.0, 0])

        zc_t, a_t, dr_t = ValueTracker(DEPTH), ValueTracker(RADIUS), ValueTracker(RHO)
        curve = always_redraw(lambda: ax.plot(
            lambda xx: gz_mgal(xx, zc_t.get_value(), a_t.get_value(), dr_t.get_value()),
            x_range=[-12, 12], color=C_G, stroke_width=LW_REGULAR))
        ref_curve = ax.plot(lambda xx: gz_mgal(xx, DEPTH, RADIUS, RHO), x_range=[-12, 12],
                            color=P.dim, stroke_width=LW_LIGHT)
        sph = always_redraw(lambda: Circle(radius=a_t.get_value() * u, color=C_RHO, stroke_width=LW_REGULAR,
                                           fill_color=C_RHO, fill_opacity=0.35)
                            .move_to([x0s, ys - zc_t.get_value() * u, 0]))
        sph_lab = always_redraw(lambda: MathTex(
            rf"\Delta\rho={dr_t.get_value():.0f}", font_size=FS_TINY, color=C_RHO)
            .move_to([x0s, ys - zc_t.get_value() * u, 0]))
        sph_lab.suspend_updating()
        zc_line = always_redraw(lambda: DashedLine([x0s, ys, 0], [x0s, ys - zc_t.get_value() * u, 0],
                                                   color=P.text, stroke_width=LW_LIGHT, dash_length=0.08))
        zc_tag = always_redraw(lambda: MathTex(rf"z_c={zc_t.get_value():.1f}\ \mathrm{{km}}", font_size=FS_TINY)
                               .move_to([x0s + 1.05 * u + 0.55, ys - 0.5 * zc_t.get_value() * u, 0]))

        def readout():
            zc, a, dr = zc_t.get_value(), a_t.get_value(), dr_t.get_value()
            gmax = gz_mgal(0, zc, a, dr)
            wfw = 2 * X_HALF_OVER_ZC * zc
            t1 = MathTex(rf"g_{{\max}} = {gmax:.2f}\ \mathrm{{mGal}}", font_size=FS_SMALL, color=C_G)
            t2 = MathTex(rf"\mathrm{{width}} = {wfw:.1f}\ \mathrm{{km}}", font_size=FS_SMALL)
            return VGroup(t1, t2).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([4.7, 3.25, 0])
        rd = always_redraw(readout)

        self.beat_seq("Let's put in numbers. A sphere one kilometer in radius, with a density contrast of six "
                      "hundred kilograms per cubic meter, centered three kilometers below the surface.",
                      [[FadeIn(ax), FadeIn(xl_p), FadeIn(yl_p)],
                       [FadeIn(host), FadeIn(surf), FadeIn(sph), FadeIn(zc_line), FadeIn(zc_tag)],
                       [FadeIn(curve), FadeIn(rd)]])
        self.add(ref_curve); self.bring_to_front(curve)
        mx = ax.c2p(0, GMAX0)
        peak_dot = Dot(mx, radius=0.09, color=C_HI)
        self.beat("The anomaly peaks directly over the sphere at about one point nine milligals, and falls off "
                  "smoothly on either side.",
                  FadeIn(peak_dot, scale=2))

        YA = -1.75
        gz_ = r"g_z(x)"
        G0 = E(gz_, "=", r"\tfrac{4}{3}\pi G\Delta\rho\,a^3", r"\frac{z_c}{\left(x^2+z_c^2\right)^{3/2}}",
               size=FS_NORMAL, colors={0: C_G, 2: C_RHO}).move_to([0, YA, 0])
        G1 = E(gz_, "=", r"\tfrac{4}{3}\pi G\Delta\rho\,a^3",
               r"\frac{z_c}{\left(z_c^2\left[1+\left(\frac{x}{z_c}\right)^2\right]\right)^{3/2}}",
               size=FS_NORMAL, colors={0: C_G, 2: C_RHO}).move_to([0, YA, 0])
        G2 = E(gz_, "=", r"\tfrac{4}{3}\pi G\Delta\rho\,a^3",
               r"\frac{z_c}{z_c^3\left[1+\left(\frac{x}{z_c}\right)^2\right]^{3/2}}",
               size=FS_NORMAL, colors={0: C_G, 2: C_RHO}).move_to([0, YA, 0])
        gsplit = E(gz_, "=", r"\tfrac{4}{3}\pi G\Delta\rho\,\frac{a^3}{z_c^2}",
                   r"\left[1+\left(\frac{x}{z_c}\right)^2\right]^{-3/2}",
                   size=FS_NORMAL, colors={0: C_G, 2: C_RHO}).move_to([0, YA, 0])
        FH = E(r"x^2+z_c^2", "=", r"z_c^2\left[1+\left(\frac{x}{z_c}\right)^2\right]", size=FS_NORMAL) \
            .move_to([0, YA - 0.95, 0])
        br1 = Brace(gsplit[2], DOWN, buff=0.12, color=C_G)
        br2 = Brace(gsplit[3], DOWN, buff=0.12, color=P.text)
        t1 = MathTex(r"g_{\max}", font_size=FS_NORMAL, color=C_G).next_to(br1, DOWN, buff=0.08)
        t2 = MathTex(r"f(x)", font_size=FS_NORMAL).next_to(br2, DOWN, buff=0.08)
        self.play(*[FadeOut(m) for m in (surf, host, sph, zc_line, zc_tag)], run_time=0.5)
        self._t += 0.5
        self.beat_seq("We would like to split the anomaly into an amplitude and a shape, with x appearing only as x divided by z c. Start with the anomaly we found.",
                      [[FadeIn(G0)], W(3)], frac=0.95)
        arrF = sub_arrow(FH[2], G0[3], angle=PI / 2.6, from_dir=UP, to_dir=DOWN)
        self.beat_seq("Factor z c squared out of the sum in the denominator. Then substitute this for the sum.",
                      [[FadeIn(FH)], W(3), [Create(arrF)], W(1),
                       [FadeOut(arrF), Rearr(G0, G1, slides=[(0, 0), (1, 1), (2, 2)], run_time=1.8)], W(3),
                       [FadeOut(FH)]], frac=0.95)
        self.beat_seq("The square of z c squared, taken to the three halves, is z c cubed.",
                      [[Rearr(G1, G2, slides=[(0, 0), (1, 1), (2, 2)], run_time=1.6)], W(3)], frac=0.95)
        self.beat_seq("Now z c over z c cubed is one over z c squared. We move that to the amplitude, and the bracket goes to the power of minus three halves.",
                      [[Rearr(G2, gsplit, slides=[(0, 0), (1, 1)], run_time=2.0)], W(3)], frac=0.95)
        self.beat_seq("The first factor is the amplitude, the attraction of a point mass at the center of the sphere. The second is the shape, which depends only on x divided by z c.",
                      [[GrowFromCenter(br1), FadeIn(t1)], W(1.5), [GrowFromCenter(br2), FadeIn(t2)], W(3)],
                      frac=0.95)
        self.play(FadeOut(gsplit), FadeOut(br1), FadeOut(br2), FadeOut(t1), FadeOut(t2),
                  FadeIn(surf), FadeIn(host), FadeIn(sph), FadeIn(zc_line), FadeIn(zc_tag), run_time=0.6)
        self._t += 0.6


        # --- bury the same mass deeper
        self.beat("Now bury the same sphere deeper. The peak drops as one over z c squared, while the anomaly broadens in proportion to z c.  Deeper sources are fainter and wider.",
                  zc_t.animate.set_value(4.2))
        self.beat("Moving it back up makes the anomaly taller and narrower. Shallow bodies give narrow anomalies.",
                  zc_t.animate.set_value(DEPTH))

        # --- radius vs density contrast
        sph_lab.resume_updating()
        self.play(FadeIn(sph_lab), run_time=0.4)
        self._t += 0.4
        self.beat("Radius and density contrast enter only as a product. If we double the radius and reduce the contrast to one eighth, the profile does not change at all. A gravity profile cannot separate the two.",
                  a_t.animate.set_value(2 * RADIUS), dr_t.animate.set_value(RHO / 8))
        self.wait(0.4)
        self.play(a_t.animate.set_value(RADIUS), dr_t.animate.set_value(RHO), run_time=1.2)
        self._t += 1.6
        self.play(FadeOut(sph_lab), run_time=0.3)

        # --- width -> depth
        xh = X_HALF_OVER_ZC * DEPTH
        hline = DashedLine(ax.c2p(-xh - 1.8, GMAX0 / 2), ax.c2p(xh + 1.8, GMAX0 / 2), color=C_HI,
                           stroke_width=LW_LIGHT, dash_length=0.1)
        vl = VGroup(*[DashedLine(ax.c2p(s * xh, GMAX0 / 2), ax.c2p(s * xh, 0), color=C_HI, stroke_width=LW_LIGHT,
                                 dash_length=0.08) for s in (-1, 1)])
        warrow = DoubleArrow(ax.c2p(-xh, GMAX0 / 4), ax.c2p(xh, GMAX0 / 4), buff=0, color=C_HI, stroke_width=LW_REGULAR,
                             tip_length=0.15)
        wlab = MathTex("w", font_size=FS_NORMAL, color=C_HI).next_to(warrow, UP, buff=0.05)
        half_lab = MathTex(r"\tfrac12 g_{\max}", font_size=FS_SMALL, color=C_HI).next_to(hline, RIGHT, buff=0.1)
        self.play(*[FadeOut(m) for m in (surf, host, sph, zc_line, zc_tag)], run_time=0.5)
        self._t += 0.5

        Y1, Y2 = -1.65, -2.9
        sq = r"\left[1+\left(\frac{x_{1/2}}{z_c}\right)^2\right]"
        v1 = E(sq + r"^{-3/2}", "=", r"\tfrac12", size=FS_NORMAL).move_to([0, Y1, 0])
        v2 = E(r"1+\left(\frac{x_{1/2}}{z_c}\right)^2", "=", r"2^{2/3}", size=FS_NORMAL).move_to([0, Y1, 0])
        v3 = E(r"\left(\frac{x_{1/2}}{z_c}\right)^2", "=", r"2^{2/3}-1", size=FS_NORMAL).move_to([0, Y1, 0])
        v4 = E(r"\frac{x_{1/2}}{z_c}", "=", r"\sqrt{2^{2/3}-1}", size=FS_NORMAL).move_to([0, Y1, 0])
        v5 = E(r"x_{1/2}", "=", r"z_c\sqrt{2^{2/3}-1}", size=FS_NORMAL).move_to([0, Y1, 0])
        v6 = E(r"x_{1/2}", "=", r"z_c\sqrt{2^{2/3}-1}", r"\approx", r"0.77\,z_c", size=FS_NORMAL).move_to([0, Y1, 0])
        u1 = E("w", "=", r"2\,x_{1/2}", size=FS_NORMAL, colors={0: C_HI}).move_to([0, Y2, 0])
        u2 = E("w", "=", "2", r"\cdot", r"0.77\,z_c", r"\approx", r"1.53\,z_c", size=FS_NORMAL,
               colors={0: C_HI}).move_to([0, Y2, 0])
        u3 = E("w", r"\approx", r"1.53\,z_c", size=FS_NORMAL, colors={0: C_HI}).move_to([0, Y2, 0])
        u4 = E(r"\frac{w}{1.53}", r"\approx", "z_c", size=FS_NORMAL, colors={0: C_HI}).move_to([0, Y2, 0])
        u5 = E("z_c", r"\approx", r"\frac{w}{1.53}", size=FS_NORMAL, colors={2: C_HI}).move_to([0, Y2, 0])
        u6 = E("z_c", r"\approx", r"0.65\,w", size=FS_LARGE, colors={2: C_HI}).move_to([0, Y2, 0])
        lab = lambda t: label(t, y=-0.95, x=0, size=FS_SMALL)

        def op2(eq, text, y_off=0.62):
            return (MathTex(text, color=C_HI, font_size=FS_NORMAL).next_to(eq[0], DOWN, buff=0.28),
                    MathTex(text, color=C_HI, font_size=FS_NORMAL).next_to(eq[2], DOWN, buff=0.28))

        self.beat_seq("Depth, on the other hand, is encoded in the width. Measure the full width at half maximum, w. At half the maximum, the shape function equals one half. Let's solve for the x where that happens.",
                      [[Create(hline), FadeIn(half_lab), Create(vl)], [FadeIn(warrow), FadeIn(wlab)],
                       [FadeIn(v1)], W(3)], frac=0.95)
        a_, b_ = op2(v1, r"\left(\ \right)^{-2/3}")
        self.beat_seq("Raise both sides to the power of minus two thirds. That undoes the minus three halves on the left, and on the right, one half to the minus two thirds is two to the two thirds.",
                      [[FadeIn(a_), FadeIn(b_)], W(2),
                       [FadeOut(a_), FadeOut(b_), Rearr(v1, v2, slides=[(1, 1)], run_time=1.6)], W(3)],
                      frac=0.95)
        a_, b_ = op2(v2, r"-\,1")
        self.beat_seq("Subtract one from both sides.",
                      [[FadeIn(a_), FadeIn(b_)], W(2),
                       [FadeOut(a_), FadeOut(b_), Rearr(v2, v3, slides=[(1, 1)], run_time=1.6)], W(3)],
                      frac=0.95)
        a_, b_ = op2(v3, r"\sqrt{\ }")
        self.beat_seq("Take the square root of both sides.",
                      [[FadeIn(a_), FadeIn(b_)], W(2),
                       [FadeOut(a_), FadeOut(b_), Rearr(v3, v4, slides=[(1, 1)], run_time=1.6)], W(3)],
                      frac=0.95)
        a_, b_ = op2(v4, r"\times\, z_c")
        self.beat_seq("And multiply both sides by z c.",
                      [[FadeIn(a_), FadeIn(b_)], W(2),
                       [FadeOut(a_), FadeOut(b_), Rearr(v4, v5, slides=[(1, 1)], run_time=1.6)], W(3)],
                      frac=0.95)
        self.beat_seq("Evaluating the number, the half width is about zero point seven seven z c.",
                      [[Rearr(v5, v6, slides=[(0, 0), (1, 1), (2, 2)], run_time=1.4)], W(3)], frac=0.95)
        arr9 = sub_arrow(v6[4], u1[2], angle=PI / 2.6, from_dir=DOWN, to_dir=UP)
        self.beat_seq("The full width, w, is twice the half width. Substitute our value, and the full width is about one point five three z c.",
                      [[FadeIn(u1)],
                       W(2), [Create(arr9)], W(1),
                       [FadeOut(arr9), Rearr(u1, u2, slides=[(0, 0), (1, 1)], copies=[([v6[4]], [4])],
                                             run_time=1.8)], W(2),
                       [Rearr(u2, u3, slides=[(0, 0), (5, 1), (6, 2)], run_time=1.6)], W(3)], frac=0.95)
        a_, b_ = op2(u3, r"\div\, 1.53")
        self.beat_seq("To find the depth, divide both sides by one point five three.",
                      [[FadeIn(a_), FadeIn(b_)], W(2),
                       [FadeOut(a_), FadeOut(b_), Rearr(u3, u4, slides=[(1, 1)], run_time=1.6)], W(2.5)],
                      frac=0.95)
        self.beat_seq("Swap the sides so that the depth is on the left. The depth to the center of the sphere is roughly zero point six five times the width.",
                      [[Rearr(u4, u5, slides=[(0, 2), (1, 1), (2, 0)], run_time=1.8)], W(2),
                       [Rearr(u5, u6, slides=[(0, 0), (1, 1)], run_time=1.4)], W(3)], frac=0.95)


        # --- interpretation

        self.play(*[FadeOut(m) for m in (v6, u6, hline, vl, warrow, wlab, half_lab, peak_dot)], run_time=0.5)
        self._t += 0.5
        YI = -1.65
        i1 = E(r"\text{width}\;\to\; z_c", size=FS_NORMAL).move_to([-4.2, YI, 0])
        i2a = E("g_{\\max}", "=", r"\frac{G\,M}{z_c^2}", size=FS_NORMAL, colors={0: C_G}).move_to([2.6, YI, 0])
        i2b = E(r"\frac{g_{\max}\,z_c^2}{G}", "=", "M", size=FS_NORMAL, colors={2: C_RHO}).move_to([2.6, YI, 0])
        i2c = E("M", "=", r"\frac{g_{\max}\,z_c^2}{G}", size=FS_NORMAL, colors={0: C_RHO}).move_to([2.6, YI, 0])
        YJ = -2.9
        j1 = E("M", "=", r"\tfrac{4}{3}\pi", "a^3", r"\Delta\rho", size=FS_NORMAL, colors={0: C_RHO, 4: C_RHO}) \
            .move_to([0, YJ, 0])
        j2 = E(r"\frac{M}{\tfrac{4}{3}\pi a^3}", "=", r"\Delta\rho", size=FS_NORMAL, colors={2: C_RHO}).move_to([0, YJ, 0])
        j3 = E(r"\Delta\rho", "=", r"\frac{M}{\tfrac{4}{3}\pi a^3}", size=FS_NORMAL, colors={0: C_RHO}).move_to([0, YJ, 0])
        j4 = E(r"\Delta\rho", r"\ge", r"\frac{M}{\tfrac{4}{3}\pi z_c^3}", size=FS_NORMAL, colors={0: C_RHO}) \
            .move_to([0, YJ, 0])
        j5 = E(r"\Delta\rho", r"\ge", r"\frac{3\,g_{\max}}{4\pi G\,z_c}", size=FS_NORMAL, colors={0: C_RHO}) \
            .move_to([0, YJ, 0])
        self.beat_seq("So interpretation proceeds in order. The width gives the depth. The amplitude at that depth then gives the excess mass. The amplitude is G M over z c squared.",
                      [[FadeIn(i1)], W(1.5), [FadeIn(i2a)], W(3)], frac=0.95)
        a_, b_ = (MathTex(r"\times\, z_c^2 / G", color=C_HI, font_size=FS_NORMAL).next_to(i2a[0], DOWN, buff=0.3),
                  MathTex(r"\times\, z_c^2 / G", color=C_HI, font_size=FS_NORMAL).next_to(i2a[2], DOWN, buff=0.3))
        self.beat_seq("Multiply both sides by z c squared, and divide by G. Then swap the sides. The mass is the amplitude, times the depth squared, divided by G.",
                      [[FadeIn(a_), FadeIn(b_)], W(2),
                       [FadeOut(a_), FadeOut(b_), Rearr(i2a, i2b, slides=[(1, 1)], run_time=1.6)], W(2),
                       [Rearr(i2b, i2c, slides=[(0, 2), (1, 1), (2, 0)], run_time=1.8)], W(3)], frac=0.95)
        self.beat_seq("The density contrast is tied to the mass. The mass is the volume of the sphere, times the contrast.",
                      [[FadeIn(j1)], W(3)], frac=0.95)
        a_, b_ = (MathTex(r"\div\, \tfrac{4}{3}\pi a^3", color=C_HI, font_size=FS_NORMAL).next_to(j1[0], DOWN, buff=0.3),
                  MathTex(r"\div\, \tfrac{4}{3}\pi a^3", color=C_HI, font_size=FS_NORMAL).next_to(VGroup(*j1[2:5]), DOWN, buff=0.3))
        self.beat_seq("Divide both sides by the volume, and swap the sides, to get the density contrast.",
                      [[FadeIn(a_), FadeIn(b_)], W(2),
                       [FadeOut(a_), FadeOut(b_), Rearr(j1, j2, slides=[], run_time=1.6)], W(1.5),
                       [Rearr(j2, j3, slides=[(0, 2), (1, 1), (2, 0)], run_time=1.8)], W(3)], frac=0.95)
        self.beat_seq("The sphere must fit beneath the surface, so its radius, a, cannot exceed the depth, z c. A larger a would make the denominator bigger, so replacing a with z c can only make the right-hand side smaller. That turns the equality into a lower bound.",
                      [[Rearr(j3, j4, slides=[(0, 0)], run_time=1.8)], W(5)], frac=0.95)
        arr10 = sub_arrow(i2c[2], j4[2], angle=PI / 2.6, from_dir=DOWN, to_dir=UP)
        self.beat_seq("Finally, substitute the mass we found from the amplitude. The mass sets a lower bound on the density contrast.",
                      [[Create(arr10)], W(1),
                       [FadeOut(arr10), Rearr(j4, j5, slides=[(0, 0), (1, 1)], run_time=1.8)], W(4)],
                      frac=0.95)

    # --------------------------------------------------------------- summary
    def summary(self):
        """Recap of the key points, credits, and the narration / captions files."""
        eq = MathTex("g_z(x)", "=", r"\tfrac43\pi G\Delta\rho\,a^3", r"\frac{z_c}{(x^2+z_c^2)^{3/2}}",
                     font_size=FS_NORMAL)
        eq[0].set_color(C_G); eq[2].set_color(C_RHO)
        self.recap([("The sphere attracts like a point mass",
                     "Integrating over its volume shows that, outside the sphere, the potential is that of a point mass at its center."),
                    (["Differentiating gives the gravity anomaly", eq],
                     "Differentiating gives the vertical gravity, with an amplitude set by the mass over the depth squared."),
                    ("Width gives depth, amplitude gives mass",
                     "The width of the anomaly gives the depth, and the amplitude then gives the mass, but radius and density contrast trade off against each other.")])
        self.closing(logo=None, voice="ElevenLabs", year=2027)
        self.finish("v16_BuriedSphere", "Gravity of a buried sphere", "Derrick Hasterok")

    # ======================================================= drawing helpers
    def setup_diagram(self, origin_x, scale, origin_y, px_km=DIAG_PX):
        """The buried-sphere diagram (z positive down), in diagram km times `scale`,
        so the same picture can be drawn at any size and position.  Font sizes and
        line weights do not scale, so labels stay readable when it is small.

        origin_x, origin_y   screen position of the surface point above the centre
        scale                screen units per diagram km
        px_km                the observer P, km to the right of the centre

        Returns a dict of mobjects, plus the points C (centre), P (observer) and
        E (volume element), and u_R (unit vector from C toward P).
        """
        k = lambda x, z: np.array([origin_x + x * scale, origin_y - z * scale, 0.0])  # km -> screen
        C, Pt = k(0, DIAG_DEPTH), k(px_km, 0)
        a = DIAG_RADIUS * scale
        u_R = (Pt - C) / np.linalg.norm(Pt - C)
        ang = np.arctan2(u_R[1], u_R[0]) + DV_THETA
        u_r = np.array([np.cos(ang), np.sin(ang), 0.0])
        Ept = C + DV_R * a * u_r
        side = lambda p, q, away: (lambda n: n if np.dot(n, away) > 0 else -n)(
            np.array([-(q - p)[1], (q - p)[0], 0.0]) / np.linalg.norm(q - p))   # unit normal to pq, toward `away`

        # ground, axes, tree
        ground = VGroup(
            Rectangle(width=2 * DIAG_HALF * scale, height=DIAG_BASE * scale, stroke_width=0,
                      fill_color=P.dim, fill_opacity=0.10).move_to(k(0, DIAG_BASE / 2)),
            Line(k(-DIAG_HALF, 0), k(DIAG_HALF, 0), color=P.text, stroke_width=LW_REGULAR))
        zax = Arrow(k(0, 0), k(0, 1.1), buff=0, color=P.dim, stroke_width=LW_LIGHT,
                    max_tip_length_to_length_ratio=0.2)
        zl = MathTex("z", font_size=FS_SMALL, color=P.dim).next_to(zax, RIGHT, buff=0.08)
        xax = Arrow(k(DIAG_HALF - 1.0, 0), k(DIAG_HALF, 0), buff=0, color=P.dim, stroke_width=LW_LIGHT,
                    max_tip_length_to_length_ratio=0.2)
        xl = MathTex("x", font_size=FS_SMALL, color=P.dim).next_to(xax, UP, buff=0.05)
        tree = SVGMobject(str(TREE), height=0.94 * scale)
        tree.move_to(k(-DIAG_HALF + 1.3, 0)).align_to(k(0, 0), DOWN)

        # the sphere, its centre, depth, radius and contrast
        sphere = Circle(radius=a, color=C_RHO, stroke_width=LW_REGULAR, fill_color=C_RHO,
                        fill_opacity=0.35).move_to(C)
        c_dot = Dot(C, radius=0.05, color=P.text)
        rho = MathTex(r"\Delta\rho", font_size=FS_NORMAL, color=C_RHO).move_to(C + DOWN * a / 2)
        zc_line = DashedLine(k(0, 0), C, buff=0, color=P.text, stroke_width=LW_LIGHT)
        zc_label = MathTex("z_c", font_size=FS_NORMAL, color=C_DEPTH).next_to(C, LEFT, buff=0.15)
        a_line = Arrow(C, C + a * RIGHT, buff=0, color=P.text, stroke_width=LW_LIGHT,
                       max_tip_length_to_length_ratio=0.15)
        a_label = MathTex("a", font_size=FS_SMALL, color=C_RADIUS).next_to(a_line.get_end(), RIGHT, buff=0.2)

        # the observer and the distances used in the integral
        observer = Triangle(radius=0.1, color=P.text, fill_opacity=1, stroke_width=0).rotate(PI)
        observer.move_to(Pt + UP * 0.05)
        label_observer = MathTex("P", font_size=FS_LARGE, color=P.text).next_to(observer, UP, buff=0.05)
        R_line = DashedLine(Pt, C, buff=0, color=P.text, stroke_width=LW_LIGHT)
        R_label = MathTex("R", font_size=FS_NORMAL, color=P.text).move_to(
            Pt + (C - Pt) / 3 + 0.3 * side(Pt, C, Ept - Pt) * -1)
        D_line = DashedLine(Pt, Ept, buff=0, color=P.text, stroke_width=LW_LIGHT)
        D_label = MathTex("D", font_size=FS_NORMAL, color=P.text).move_to(
            (Pt + Ept) / 2 + 0.3 * side(Pt, Ept, Ept - C))
        r_circle = DashedVMobject(Circle(radius=DV_R * a), num_dashes=24, color=P.text,
                                  stroke_width=LW_LIGHT).move_to(C)
        r_line = DashedLine(Ept, C, buff=0, color=P.text, stroke_width=LW_LIGHT)
        r_label = MathTex("r", font_size=FS_NORMAL, color=P.text).move_to(
            (C + Ept) / 2 + 0.25 * side(C, Ept, -u_R))
        dv_dot = Dot(Ept, radius=0.06, color=C_RHO)
        dv_label = MathTex("dv", font_size=FS_NORMAL, color=C_RHO).next_to(dv_dot, UL, buff=0.08)

        return dict(ground=ground, tree=tree, zax=zax, zl=zl, xax=xax, xl=xl,
                    sphere=sphere, c_dot=c_dot, rho=rho, zc_line=zc_line, zc_label=zc_label,
                    a_line=a_line, a_label=a_label, observer=observer, label_observer=label_observer,
                    R_line=R_line, R_label=R_label, D_line=D_line, D_label=D_label,
                    r_circle=r_circle, r_line=r_line, r_label=r_label, dv_dot=dv_dot, dv_label=dv_label,
                    C=C, P=Pt, E=Ept, u_R=u_R, scale=scale)

    def integration_overlays(self, D):
        """Pieces drawn on the diagram to justify the integral, all measured from the
        line to the observer (so they work wherever P is):
        arc/theta  the angle between the R line and the r line
        rad_line   r from the centre out to the surface (limits 0..a)
        ring       the circle the element sweeps as phi goes round the R axis
        near, far  the element at theta = 0 and theta = pi, with its distance to P"""
        C, Pt, Ept, u_R = D["C"], D["P"], D["E"], D["u_R"]
        rv = np.linalg.norm(Ept - C)
        u_r = (Ept - C) / rv
        th = np.arccos(np.clip(np.dot(u_R, u_r), -1, 1))
        a = DIAG_RADIUS * D["scale"]
        arc = Angle(Line(C, Pt), Line(C, Ept), radius=0.4, color=P.text)
        bis = (u_R + u_r) / np.linalg.norm(u_R + u_r)
        theta = MathTex(r"\theta", font_size=FS_SMALL).move_to(C + 0.62 * bis)
        rad_line = Line(C, C + a * u_r, color=C_HI, stroke_width=LW_REGULAR)
        ring = Ellipse(width=2 * rv * np.sin(th), height=0.3 * rv, color=C_HI, stroke_width=LW_REGULAR)
        ring.rotate(np.arctan2(u_R[1], u_R[0]) - PI / 2).move_to(C + rv * np.cos(th) * u_R)
        Nn, Ff = C + rv * u_R, C - rv * u_R
        near = VGroup(Dot(Nn, radius=0.07, color=C_HI), Line(Nn, Pt, color=C_HI, stroke_width=LW_REGULAR))
        far = VGroup(Dot(Ff, radius=0.07, color=C_HI), Line(Ff, Pt, color=C_HI, stroke_width=LW_REGULAR))
        return dict(arc=arc, theta=theta, rad_line=rad_line, ring=ring, near=near, far=far)


if __name__ == "__main__":
    config.quality = "low_quality"
    BuriedSphere().render()
