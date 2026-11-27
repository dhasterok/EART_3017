
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # lecture_notes/source
from lecture_base import *
from eqsteps import *
from scipy.integrate import dblquad
from scipy.optimize import brentq
import numpy as np

# ---- roles ------------------------------------------------------------------
C_G = P.ink[0]
C_U = P.ink[2]
C_RHO = P.ink[4]
C_HI = P.a[0]
C_GEO = P.dim

# ---- the model used in the plots -------------------------------------------
GC = 6.6743e-11
DEPTH, RADIUS, RHO = 4.0, 2.0, 600.0          # km, km, kg m^-3
TREE = pathlib.Path(__file__).resolve().parents[2] / "resources" / "tree.svg"

class test_script(Lecture):
    AUDIO=0

    def setup_diagram(self, origin_x, scale, origin_y, px_km=None):
        """Creates a diagram of a buried sphere using the standard geophysical convention with z positive down.
        
        Parameters
        ----------
        origin_x: float
            screen x of x=0
        scale: float
            screen units per km
        origin_y: float
            screen y of the surface
        px_km: float
            optional x of the observer in km, if None no observer is drawn
        
        Returns
        -------
        dict of manim objects
        """
        # axes
        zax = Arrow([origin_x, origin_y, 0], [origin_x, origin_y - 0.9, 0],
                buff=0, color=P.dim, stroke_width=2.5,
                max_tip_length_to_length_ratio=0.2)
        zl = MathTex("z", font_size=28, color=P.dim).next_to(zax, RIGHT, buff=0.08)
        xax = Arrow([origin_x + 2.2, origin_y + 0.0, 0], [origin_x + 3.2, origin_y + 0.0, 0], buff=0, color=P.dim, stroke_width=2.5,
                    max_tip_length_to_length_ratio=0.2).shift(UP * 0.0)
        xl = MathTex("x", font_size=28, color=P.dim).next_to(xax, UP, buff=0.05)

        # buried sphere
        cx, cy = origin_x, origin_y - DEPTH * scale
        ground = VGroup(
            Rectangle(width=6.4, height=origin_y + 3.9,
                stroke_width=0, fill_color=P.dim, fill_opacity=0.10)
            .move_to([origin_x, (origin_y - 3.9) / 2, 0]),
            Line([origin_x - 3.2, origin_y, 0],
                [origin_x + 3.2, origin_y, 0],
                color=P.text, stroke_width=3))
        sphere = Circle(radius=RADIUS * scale, color=C_RHO, stroke_width=4, fill_color=C_RHO,
            fill_opacity=0.35).move_to([cx, cy, 0])
        c_dot = Dot([cx, cy, 0], radius=0.05, color=P.text)

        # density contrast
        rho = MathTex(r"\Delta\rho", font_size=30,
                color=C_RHO).move_to([cx, cy-RADIUS*scale/2, 0])
        rho.shift(DOWN * 0.0)

        # depth to center
        zc_line = DashedLine([origin_x, origin_y, 0],
                [origin_x, cy, 0],
                buff=0, color=P.text,
                stroke_width=2.5)
        zc_lab = MathTex("z_c", font_size=30).next_to(zc_line.get_end(), LEFT, buff=0.1)

        # radius
        a_line = Arrow([cx, cy, 0], [cx + RADIUS * scale, cy, 0], buff=0,
                color=P.text, stroke_width=2.5, max_tip_length_to_length_ratio=0.1)
        a_lab = MathTex("a", font_size=28).next_to(a_line, DOWN, buff=0.06)

        # observer
        P_x = 2.3
        observer = Triangle(radius=0.05, color=P.text, fill_opacity=1, stroke_width=0).scale(2).rotate(np.pi)
        observer.move_to([origin_x+P_x, origin_y+0.05, 0])
        label_observer = MathTex("P", font_size=36, color=P.text).next_to(observer, UP, buff=0.05)

        # volume element
        vel = (3*RADIUS/4, 75*np.pi/180) # radius, angle

        # Distance from observer to center of the sphere
        R_line = DashedLine([origin_x+P_x, origin_y, 0], [cx, cy, 0], buff=0, color=P.text, stroke_width=2.5)
        R_lab = MathTex("R", font_size=30, color=P.text).next_to(R_line.get_center(), DOWN, buff=0.25)

        # Distance from observer to volume element
        D_line = DashedLine([origin_x+P_x, origin_y, 0], [cx+scale*vel[0]*np.cos(vel[1]), cy+scale*vel[0]*np.sin(vel[1]), 0], buff=0, color=P.text, stroke_width=2.5)
        D_lab = MathTex("D", font_size=30, color=P.text).next_to(D_line.get_center(), UP, buff=0.25)

        # Distance from volume element to center of the sphere
        r_circle = DashedVMobject(Circle(radius=scale*vel[0]), num_dashes=20, color=P.text, stroke_width=2.5)  
        r_circle.move_to([cx, cy, 0])

        r_line = DashedLine([cx+scale*vel[0]*np.cos(vel[1]), cy+scale*vel[0]*np.sin(vel[1]), 0], [cx, cy, 0], buff=0, color=P.text, stroke_width=2.5)
        r_lab = MathTex("r", font_size=30, color=P.text).next_to(r_line.get_center(), UP, buff=0.1)

        dv_dot = Dot([cx+scale*vel[0]*np.cos(vel[1]), cy+scale*vel[0]*np.sin(vel[1]), 0], radius=0.05, color=C_RHO)
        

        # Volume element

        # a tree standing on the left of the surface, to mark Earth's surface
        tree = SVGMobject(str(TREE), height=0.75)
        tree.move_to([origin_x - 2.4, 0, 0]).align_to([0, origin_y, 0], DOWN)

        obs = None
        if px_km is not None:
            obs = Triangle(color=P.text, fill_opacity=1, stroke_width=0).scale(0.11) \
                .move_to([origin_x + px_km * scale, origin_y + 0.12, 0])
        return dict(ground=ground, sphere=sphere, c_dot=c_dot, rho=rho, zc_line=zc_line,
                    zc_lab=zc_lab, a_line=a_line, a_lab=a_lab, zax=zax, zl=zl, xax=xax, xl=xl, tree=tree,
                    obs=obs, cx=cx, cy=cy, observer=observer, label_observer=label_observer,
                    R_line=R_line, R_lab=R_lab, D_line=D_line, D_lab=D_lab, r_line=r_line, r_lab=r_lab,
                    r_circle=r_circle, dv_dot=dv_dot)

    def script(self):
        fw = config.frame_width

        # ===============================================================
        # 1. set up the body
        # ===============================================================
        S = self.setup_diagram(origin_x=0.0, scale=0.8, origin_y=1.6)
        self.beat_seq("Let's start with the simplest compact body, a sphere of uniform density buried in a host rock with a different density.",
                      [[FadeIn(S["ground"]), FadeIn(S["tree"]), FadeIn(S["zax"]), FadeIn(S["zl"]), FadeIn(S["xax"]), FadeIn(S["xl"])],
                       [FadeIn(S["sphere"], scale=0.6)]])
        self.beat_seq("Because of superposition only the contrast matters, so the sphere has a density contrast, "
                      "{C_RHO|delta rho}, with its surroundings. It has a radius, a, and its center is a depth, "
                      "z c, below the observer.",
                      [[FadeIn(S["rho"])], [FadeIn(S["a_line"]), FadeIn(S["a_lab"]), FadeIn(S["c_dot"])],
                       [FadeIn(S["zc_line"]), FadeIn(S["zc_lab"])]])


        self.beat_seq("We measure the gravitational field at the surface at an observation point, P.", [[FadeIn(S["observer"]), FadeIn(S["label_observer"])]])

        self.beat_seq("The distance from the observer to the center of the sphere is r.", [[FadeIn(S["R_line"]), FadeIn(S["R_lab"]), FadeIn(S["dv_dot"])]])

        self.beat_seq("The distance from the observer to a volume element is D, and the distance from the volume element to the center of the sphere is r.", [[FadeIn(S["D_line"]), FadeIn(S["D_lab"]), FadeIn(S["r_line"]), FadeIn(S["r_lab"]), FadeIn(S["r_circle"])]])

        elem = spherical_element_2d(turn=135*DEGREES, tilt=15*DEGREES).scale_to_fit_height(3.2).move_to([5.0, 0.2, 0])
        self.beat("To calculate the gravitational field at the observation point, we need to integrate over the volume of the sphere. We can do this by considering a small volume element within the sphere and calculating its contribution to the gravitational field at the observation point.", FadeIn(elem))

        self.finish("test_script", "Gravity of a buried sphere", "Derrick Hasterok")

def volume_element(F, lo, hi, colors, labels, res=6, grid=0.5):
    """
    Curvilinear volume element bounded by coordinate surfaces.
    F(a,b,c) -> xyz;  lo=(a0,b0,c0), hi=(a1,b1,c1)
    colors: face colors for (a, b, c) = const
    labels: three MathTex strings for the edges along a, b, c at the (lo) corner
    grid: width of the white grid lines on the faces (0 = none)
    """
    (a0, b0, c0), (a1, b1, c1) = lo, hi

    def face(f, u, v, col):
        return Surface(f, u_range=u, v_range=v, fill_color=col, fill_opacity=0.35,
                       checkerboard_colors=False,
                       resolution=(res, res), stroke_width=grid, stroke_color=WHITE,
                       stroke_opacity=1 if grid else 0)

    faces = VGroup(
        face(lambda u, v: F(a0, u, v), [b0, b1], [c0, c1], colors[0]),
        face(lambda u, v: F(a1, u, v), [b0, b1], [c0, c1], colors[0]),
        face(lambda u, v: F(u, b0, v), [a0, a1], [c0, c1], colors[1]),
        face(lambda u, v: F(u, b1, v), [a0, a1], [c0, c1], colors[1]),
        face(lambda u, v: F(u, v, c0), [a0, a1], [b0, b1], colors[2]),
        face(lambda u, v: F(u, v, c1), [a0, a1], [b0, b1], colors[2]),
    )

    # the three edges meeting at the (a0,b0,c0) corner, drawn heavy
    edge_fns = [(lambda t: F(t, b0, c0), a0, a1),
                (lambda t: F(a0, t, c0), b0, b1),
                (lambda t: F(a0, b0, t), c0, c1)]
    edges, tex = VGroup(), VGroup()
    center = F((a0+a1)/2, (b0+b1)/2, (c0+c1)/2)
    for (f, t0, t1), s in zip(edge_fns, labels):
        edges.add(ParametricFunction(f, t_range=[t0, t1], color=YELLOW, stroke_width=6))
        mid = f((t0 + t1) / 2)
        out = mid - center
        pos = mid + 0.45 * out / np.linalg.norm(out)       # push label outward
        tex.add(MathTex(s, font_size=36).move_to(pos))
    return faces, edges, tex


def view(phi, theta):
    """The rotation a ThreeDScene camera at (phi, theta) applies, so 3D objects
    can be drawn in an ordinary 2D scene from the same viewpoint."""
    return rotation_matrix(-phi, RIGHT) @ rotation_about_z(-theta - 90*DEGREES)


def element_2d(F, lo, hi, labels, eq, phi=65*DEGREES, theta=225*DEGREES,
               turn=0, tilt=0, color=C_RHO, opacity=0.6, light=(0, 0.6, 1),
               ambient=0.3, grid=0, size=2.4, font_size=36):
    """A volume element bounded by coordinate surfaces, seen from (phi, theta)
    and flattened into a 2D group: lit faces drawn back to front, three labelled
    edges, and the dV equation underneath.  Scale and place it like any mobject.

    F(a,b,c) -> xyz;  lo=(a0,b0,c0), hi=(a1,b1,c1)
    labels   MathTex strings for the edges along a, b and c
    turn     spin about the vertical axis (radians, + = front moves to the right)
    tilt     then tip about the screen's horizontal axis (radians, + = front tips up)
    color, opacity   one color and transparency for every face
    light    direction of the light in screen coordinates (x right, y up, z toward
             the viewer); the default is above and in front of the viewer
    ambient  brightness of a face turned away from the light (0..1)
    grid     width of white grid lines on the faces (0 = none)
    size     width of the drawn element before any later scaling (sets how big
             the labels are relative to it)
    """
    R = rotation_matrix(-tilt, RIGHT) @ view(phi, theta) @ rotation_about_z(-turn)
    G = lambda a, b, c: R @ F(a, b, c)                 # the element as seen on screen
    box = list(zip(lo, hi))
    center = G(*[(x0 + x1) / 2 for x0, x1 in box])
    L = np.array(light, dtype=float)
    L /= np.linalg.norm(L)

    # ---- faces: one color, shaded by how squarely each patch faces the light
    faces, _, _ = volume_element(G, lo, hi, [color] * 3, labels, grid=grid)
    patches = VGroup(*[p for f in faces for p in f])
    for p in patches:
        v = p.get_start_anchors()
        n = np.cross(v[1] - v[0], v[2] - v[1])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        if np.dot(n, p.get_center() - center) < 0:      # make the normal point outward
            n = -n
        lit = max(np.dot(n, L), 0.0)
        if n[2] < 0:                                     # seen through the front faces
            lit *= 0.5
        shade = interpolate_color(BLACK, ManimColor(color), ambient + (1 - ambient) * lit)
        p.set_fill(shade, opacity=opacity)
    patches.submobjects.sort(key=lambda m: m.get_center()[2])   # far ones first

    # ---- edges: for each coordinate, of the four parallel edges take one of the
    #      two nearest the viewer, whichever lies further out on the outline
    edges = VGroup()
    for k in range(3):
        cands = []
        for i in (0, 1):
            for j in (0, 1):
                fixed = [box[m][(i, j)[n]] for n, m in enumerate(x for x in range(3) if x != k)]
                def f(t, k=k, fixed=fixed):
                    args = fixed[:]
                    args.insert(k, t)
                    return G(*args)
                mid = f((lo[k] + hi[k]) / 2)
                cands.append((mid[2], np.linalg.norm((mid - center)[:2]), f))
        front = sorted(cands, key=lambda c: -c[0])[:2]
        f = max(front, key=lambda c: c[1])[2]
        edges.add(ParametricFunction(f, t_range=[lo[k], hi[k]], color=YELLOW, stroke_width=6))

    shape = VGroup(patches, edges)
    shape.apply_function(lambda q: np.array([q[0], q[1], 0.0]))      # flatten
    shape.scale(size / shape.width)

    # ---- labels: beside each edge, on the side away from the body
    c = patches.get_center()
    tex = VGroup()
    for e, s in zip(edges, labels):
        mid = e.point_from_proportion(0.5)
        tan = e.get_end() - e.get_start()
        d = np.array([-tan[1], tan[0], 0.0])            # perpendicular to the edge ...
        d = d / np.linalg.norm(d)
        if np.dot(d, mid - c) < 0:                       # ... on the side away from the body
            d = -d
        t = MathTex(s, font_size=font_size)
        reach = 0.5 * abs(d[0]) * t.width + 0.5 * abs(d[1]) * t.height
        t.move_to(mid + d * (reach + 0.15))
        # dark backing keeps a label readable where it sits over a face
        tex.add(VGroup(BackgroundRectangle(t, fill_opacity=0.7, buff=0.05), t))
    return VGroup(VGroup(shape, tex), MathTex(eq, font_size=font_size)).arrange(DOWN, buff=0.4)


def spherical_element_2d(**kw):
    F = lambda r, th, ph: np.array([r*np.sin(th)*np.cos(ph),
                                    r*np.sin(th)*np.sin(ph),
                                    r*np.cos(th)])
    return element_2d(F, (2.0, PI/3, PI/6), (2.8, PI/3 + PI/6, PI/6 + PI/6),
                      [r"dr", r"r\,d\theta", r"r\sin\theta\,d\phi"],
                      r"dV = r^2\sin\theta\,dr\,d\theta\,d\phi", **kw)

class SphericalElement(ThreeDScene):
    def construct(self):
        F = lambda r, th, ph: np.array([r*np.sin(th)*np.cos(ph),
                                        r*np.sin(th)*np.sin(ph),
                                        r*np.cos(th)])
        lo = (2.0, PI/3, PI/6)
        hi = (2.8, PI/3 + PI/6, PI/6 + PI/6)       # exaggerated increments
        faces, edges, tex = volume_element(
            F, lo, hi, [BLUE, GREEN, RED],
            [r"dr", r"r\,d\theta", r"r\sin\theta\,d\phi"])

        eq = MathTex(r"dV = r^2\sin\theta\,dr\,d\theta\,d\phi").to_corner(UL)
        self.set_camera_orientation(phi=65*DEGREES, theta=30*DEGREES, zoom=1.6)
        self.add(faces, edges)
        self.add_fixed_orientation_mobjects(*tex)   # labels always face the camera
        self.add_fixed_in_frame_mobjects(eq)


class CylindricalElement(ThreeDScene):
    def construct(self):
        F = lambda rho, ph, z: np.array([rho*np.cos(ph), rho*np.sin(ph), z])
        lo = (1.5, PI/6, 0.0)
        hi = (2.3, PI/6 + PI/4, 1.0)
        faces, edges, tex = volume_element(
            F, lo, hi, [BLUE, GREEN, RED],
            [r"d\rho", r"\rho\,d\phi", r"dz"])

        eq = MathTex(r"dV = \rho\,d\rho\,d\phi\,dz").to_corner(UL)
        self.set_camera_orientation(phi=65*DEGREES, theta=20*DEGREES, zoom=1.6)
        self.add(faces, edges)
        self.add_fixed_orientation_mobjects(*tex)
        self.add_fixed_in_frame_mobjects(eq)

if __name__ == "__main__":
    config.quality = "low_quality"
    test_script().render()