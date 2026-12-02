
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # lecture_notes/source
from lecture_base import *
from eqsteps import *
from elements3d import volume_element, zoom_lines, view, element_2d, spherical_element_2d
from scipy.integrate import dblquad
from scipy.optimize import brentq
import numpy as np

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
        zc_lab = MathTex("z_c", font_size=30, color=C_DEPTH).next_to(zc_line.get_end(), LEFT, buff=0.15)

        # radius
        a_line = Arrow([cx, cy, 0], [cx + RADIUS * scale, cy, 0], buff=0,
                color=P.text, stroke_width=2.5, max_tip_length_to_length_ratio=0.15)
        a_lab = MathTex("a", font_size=28, color=C_RADIUS).next_to(a_line.get_end(), RIGHT, buff=0.25)

        # observer
        P_x = 2.3
        observer = Triangle(radius=0.05, color=P.text, fill_opacity=1, stroke_width=0).scale(2).rotate(np.pi)
        observer.move_to([origin_x+P_x, origin_y+0.05, 0])
        label_observer = MathTex("P", font_size=36, color=P.text).next_to(observer, UP, buff=0.05)

        # volume element
        vel = (3*RADIUS/4, 75*np.pi/180) # radius, angle

        # Distance from observer to center of the sphere
        R_line = DashedLine([origin_x+P_x, origin_y, 0], [cx, cy, 0], buff=0, color=P.text, stroke_width=2.5)
        point = R_line.get_start() + (1 / 3) * (
            R_line.get_end() - R_line.get_start()
        )

        R_lab = MathTex("R", font_size=30, color=P.text).next_to(
            point, DOWN, buff=0.25
        )

        # Distance from observer to volume element
        D_line = DashedLine([origin_x+P_x, origin_y, 0], [cx+scale*vel[0]*np.cos(vel[1]), cy+scale*vel[0]*np.sin(vel[1]), 0], buff=0, color=P.text, stroke_width=2.5)
        D_lab = MathTex("D", font_size=30, color=P.text).next_to(D_line.get_center(), UP, buff=0.25)

        # Distance from volume element to center of the sphere
        r_circle = DashedVMobject(Circle(radius=scale*vel[0]), num_dashes=20, color=P.text, stroke_width=2.5)  
        r_circle.move_to([cx, cy, 0])

        r_line = DashedLine([cx+scale*vel[0]*np.cos(vel[1]), cy+scale*vel[0]*np.sin(vel[1]), 0], [cx, cy, 0], buff=0, color=P.text, stroke_width=2.5)
        r_lab = MathTex("r", font_size=30, color=P.text).next_to(r_line.get_center(), UP, buff=0.25)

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
        self.beat_seq("Consider a pluton, an igneous intrusion with roughly spherical shape.  To find the gravity, we'll approximate the body as a buried sphere.",
                [ [FadeIn(S["ground"]), FadeIn(S["tree"]), FadeIn(S["zax"]), FadeIn(S["zl"]), FadeIn(S["xax"]), FadeIn(S["xl"])], [FadeIn(S["sphere"], scale=0.6)] ])

        self.beat_seq("The sphere is centered at a depth, {C_DEPTH|*z sub c*}, below the surface, with a radius, {C_RADIUS|*a*}, and has a uniform density contrast, {C_RHO|*delta rho*}, with the surrounding country rock.",
                [ [FadeIn(S["c_dot"])], [FadeIn(S["zc_line"]), FadeIn(S["zc_lab"])], [FadeIn(S["a_line"]), FadeIn(S["a_lab"]), FadeIn(S["rho"])] ])

        self.beat_seq("We measure the gravitational field at an observation point, *P*, which could be anywhere along Earth's surface.", [[FadeIn(S["observer"]), FadeIn(S["label_observer"])]])

        self.beat_seq("The distance from the observer to the center of the sphere we will call *R*.",
                [[FadeIn(S["R_line"]), FadeIn(S["R_lab"])]])

        self.beat("To find the gravity at this point, we will actually start by calculating the gravitational potential of the sphere at the observation point.")

        self.beat_seq("The distance from the observer to a volume element is D, and the distance from the volume element to the center of the sphere is r.",
                [[FadeIn(S["dv_dot"]), FadeIn(S["D_line"]), FadeIn(S["D_lab"]), FadeIn(S["r_line"]), FadeIn(S["r_lab"]), FadeIn(S["r_circle"])]])

        elem = spherical_element_2d(turn=135*DEGREES, tilt=15*DEGREES).scale_to_fit_height(3.2).move_to([5.0, 0.2, 0])
        # lines to the element's two corners nearest the dV point (its inside edge)
        p = S["dv_dot"].get_center()
        near = sorted((c.get_center() for c in elem.corners), key=lambda q: np.linalg.norm(q - p))[:2]
        zoom = zoom_lines(p, elem[0][0], ends=near)
        self.beat_seq("To calculate the gravitational field at the observation point, we need to integrate over the volume of the sphere. We can do this by considering a small volume element within the sphere and calculating its contribution to the gravitational field at the observation point.",
                      [[Create(zoom)], [FadeIn(elem)]])

        self.finish("test_script", "Gravity of a buried sphere", "Derrick Hasterok")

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