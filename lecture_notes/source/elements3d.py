"""
Volume elements drawn in 3D but shown in an ordinary 2D scene, plus a zoom
callout to show an element as an enlarged view of a point in a diagram.

    from elements3d import spherical_element_2d, zoom_lines

    elem = spherical_element_2d(turn=135*DEGREES, tilt=15*DEGREES)
    elem.scale_to_fit_height(2.6).move_to([3, -2, 0])
    near = sorted((c.get_center() for c in elem.corners),
                  key=lambda q: np.linalg.norm(q - point))[:2]
    zoom = zoom_lines(point, elem[0][0], ends=near)

volume_element is also used directly by ThreeDScene scenes (real 3D camera).
"""
import numpy as np
from manim import *

from gp3a_colors import P
from lecture_base import FS_LARGE, LW_HEAVY, LW_LIGHT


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
        edges.add(ParametricFunction(f, t_range=[t0, t1], color=YELLOW, stroke_width=LW_HEAVY))
        mid = f((t0 + t1) / 2)
        out = mid - center
        pos = mid + 0.45 * out / np.linalg.norm(out)       # push label outward
        tex.add(MathTex(s, font_size=FS_LARGE).move_to(pos))
    return faces, edges, tex


def zoom_lines(point, target, ends=None, color=None, stroke_width=LW_LIGHT):
    """Callout showing that `target` is an enlarged view of `point`: two lines
    from the point to the target.
    ends  the two points the lines go to; None = where they just touch the
          target's outline on either side (like a cone of view)"""
    color = color or P.dim
    point = np.array(point, dtype=float)
    if ends is None:
        pts = target.get_all_points()
        v = pts - point
        ang = np.arctan2(v[:, 1], v[:, 0])
        ang = np.unwrap(ang - np.median(ang)) + np.median(ang)  # no jump at +/- pi
        ends = [pts[np.argmax(ang)], pts[np.argmin(ang)]]
    return VGroup(*[Line(point, end, color=color, stroke_width=stroke_width) for end in ends])


def view(phi, theta):
    """The rotation a ThreeDScene camera at (phi, theta) applies, so 3D objects
    can be drawn in an ordinary 2D scene from the same viewpoint."""
    return rotation_matrix(-phi, RIGHT) @ rotation_about_z(-theta - 90*DEGREES)


def element_2d(F, lo, hi, labels, eq, phi=65*DEGREES, theta=225*DEGREES,
               turn=0, tilt=0, color=None, opacity=0.6, light=(0, 0.6, 1),
               ambient=0.3, grid=0, size=2.4, font_size=FS_LARGE):
    """A volume element bounded by coordinate surfaces, seen from (phi, theta)
    and flattened into a 2D group: lit faces drawn back to front, three labelled
    edges, and (unless eq is None) an equation underneath.  Scale and place it like any mobject.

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
    color = color or P.ink[4]                          # warm: physical property / mass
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
        edges.add(ParametricFunction(f, t_range=[lo[k], hi[k]], color=YELLOW, stroke_width=LW_HEAVY))

    # invisible markers on the 8 corners, so they can be found after the element
    # is scaled and moved (see .corners on the returned group)
    corners = VGroup(*[Dot(G(*[box[m][(i, j, k)[m]] for m in range(3)]), radius=0.001,
                           fill_opacity=0, stroke_width=0)
                       for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    shape = VGroup(patches, edges, corners)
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
    out = VGroup(VGroup(shape, tex))
    if eq is not None:
        out.add(MathTex(eq, font_size=font_size))
        out.arrange(DOWN, buff=0.4)
    out.corners = corners
    return out


def spherical_element_2d(eq=r"dv = r^2\sin\theta\,dr\,d\theta\,d\phi", **kw):
    """Spherical-coordinate volume element (r, theta, phi); eq=None leaves out
    the equation.  Other keywords go to element_2d."""
    F = lambda r, th, ph: np.array([r*np.sin(th)*np.cos(ph),
                                    r*np.sin(th)*np.sin(ph),
                                    r*np.cos(th)])
    return element_2d(F, (2.0, PI/3, PI/6), (2.8, PI/3 + PI/6, PI/6 + PI/6),
                      [r"dr", r"r\,d\theta", r"r\sin\theta\,d\phi"],
                      eq, **kw)
