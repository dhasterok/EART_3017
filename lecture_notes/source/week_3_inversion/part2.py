import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # lecture_notes/source
from lecture_base import *


def mat_G(v_buff=0.75):
    g = Matrix([["1", "x_1"], ["1", "x_2"], [r"\vdots", r"\vdots"], ["1", "x_N"]],
               v_buff=v_buff, h_buff=0.9, bracket_h_buff=0.15)
    g.get_columns()[0].set_color(C_M1)
    g.get_columns()[1].set_color(C_M2)
    return g


def mat_GT(h_buff=0.9):
    g = Matrix([["1", "1", r"\cdots", "1"], ["x_1", "x_2", r"\cdots", "x_N"]],
               h_buff=h_buff, v_buff=0.7, bracket_h_buff=0.15)
    g.get_rows()[0].set_color(C_M1)
    g.get_rows()[1].set_color(C_M2)
    return g


def vec_d(v_buff=0.75):
    d = Matrix([["d_1"], ["d_2"], [r"\vdots"], ["d_N"]], v_buff=v_buff,
               bracket_h_buff=0.15)
    d.get_entries().set_color(C_DATA)
    return d


class Part2(Lecture):
    """Linear least squares, part 2: matrix form, normal equations, inverse."""

    def script(self):
        BF = {r"\mathbf{d}": C_DATA, r"\mathbf{e}": C_ERR, "E": C_ERR}

        # ------------------------------------------------------------ title
        title = Text("Linear least squares", font_size=58, weight=BOLD)
        sub = Text("Part 2: the matrix formulation", font_size=32, color=GREY_B)
        VGroup(title, sub).arrange(DOWN, buff=0.4)
        self.beat("In part one, we derived the normal equations for a line by minimizing "
                  "the sum of squared residuals. In this part, we rewrite everything in "
                  "matrix form. That reveals the general solution, and what the inverse "
                  "looks like.",
                  Write(title), FadeIn(sub, shift=UP * 0.2), frac=0.4)

        # ----------------------------------------------------- stack system
        d_vec = vec_d()
        G_mat = mat_G()
        m_vec = Matrix([["m_1"], ["m_2"]], v_buff=0.75, bracket_h_buff=0.15)
        m_vec.get_entries()[0].set_color(C_M1)
        m_vec.get_entries()[1].set_color(C_M2)
        eq = MathTex("=")
        stack = VGroup(d_vec, eq, G_mat, m_vec).arrange(RIGHT, buff=0.55).move_to(UP * 1.1)

        ly = d_vec.get_bottom()[1] - 0.5

        def label(mob, sym, words, color=WHITE):
            s = MathTex(sym, color=color).move_to([mob.get_center()[0], ly, 0])
            w = Tex(words, font_size=24, color=GREY_B).next_to(s, DOWN, buff=0.1)
            return VGroup(s, w)

        labs = VGroup(label(d_vec, r"\mathbf{d}", "observations", C_DATA),
                      label(G_mat, r"\mathbf{G}", "data kernel"),
                      label(m_vec, r"\mathbf{m}", "model parameters"))
        self.beat_seq("Our N equations, one per measurement, can be stacked into a single "
                      "matrix equation. The vector d holds the observations. The vector "
                      "m holds the unknown parameters. And the matrix G, called the data "
                      "kernel, holds everything we know about the measurement locations.",
                      [[FadeOut(title, sub), FadeIn(d_vec), FadeIn(eq)],
                       [FadeIn(G_mat), FadeIn(m_vec)], [FadeIn(labs)]],
                      frac=0.85)

        r_d = SurroundingRectangle(d_vec.get_rows()[1], color=YELLOW, buff=0.1)
        r_G = SurroundingRectangle(G_mat.get_rows()[1], color=YELLOW, buff=0.1)
        row_eq = MathTex(r"d_2 = 1\cdot m_1 + x_2 \cdot m_2",
                         tex_to_color_map={"d_2": C_DATA, "m_1": C_M1, "m_2": C_M2,
                                           "x_2": C_M2}).move_to(DOWN * 2.1)
        self.beat_seq("To check, multiply row i of G by m. Row two gives d sub two "
                      "equals one times m one, plus x sub two times m two. That is "
                      "exactly the equation of a line, as before. The first column of G "
                      "multiplies the intercept, and the second multiplies the slope.",
                      [[FadeOut(labs), Create(r_d), Create(r_G)], [Write(row_eq)]],
                      frac=0.8)

        note = Tex(r"$N > 2$: more equations than unknowns", font_size=34)
        note.move_to(DOWN * 2.1)
        self.beat("There are N equations but only two unknowns. When N is larger than two, "
                  "and the data are noisy, there is no m for which d exactly equals G m. "
                  "The system is overdetermined, so we look for the m that makes the "
                  "mismatch as small as possible.",
                  FadeOut(r_d, r_G, row_eq), FadeIn(note))

        # ---------------------------------------------------------- misfit
        ref = MathTex(r"\mathbf{d} = \mathbf{G}\,\mathbf{m}", tex_to_color_map=BF)
        ref.scale(0.9).to_edge(UP, buff=0.35)
        e_eq = MathTex(r"\mathbf{e} = \mathbf{d} - \mathbf{G}\mathbf{m}",
                       tex_to_color_map=BF).move_to(UP * 1.7)
        E_eq = MathTex(r"E = \sum_{i=1}^{N} e_i^2 = \mathbf{e}^T\mathbf{e} = "
                       r"(\mathbf{d}-\mathbf{G}\mathbf{m})^T(\mathbf{d}-\mathbf{G}\mathbf{m})",
                       tex_to_color_map={**BF, "e_i": C_ERR})
        fit(E_eq.scale(0.9)).move_to(UP * 0.5)
        self.beat_seq("The residual vector, e, is the data minus the model prediction. "
                      "The misfit, E, is the sum of the squared residuals. That is "
                      "exactly the dot product of e with itself, so we can write E as e "
                      "transpose e.",
                      [[FadeOut(note), ReplacementTransform(stack, ref)],
                       [Write(e_eq)], [Write(E_eq)]],
                      frac=0.85)

        ex = MathTex(r"E = \mathbf{d}^T\mathbf{d} - 2\,\mathbf{m}^T\mathbf{G}^T\mathbf{d}"
                     r" + \mathbf{m}^T\mathbf{G}^T\mathbf{G}\,\mathbf{m}", tex_to_color_map=BF)
        fit(ex.scale(0.9)).move_to(DOWN * 0.7)
        self.beat_seq("Expand the product, remembering that the transpose of a product "
                      "reverses the order. We get d transpose d, minus two m transpose "
                      "G transpose d, plus m transpose G transpose G m. The two cross "
                      "terms are equal because each one is just a single number.",
                      [[FadeOut(e_eq), E_eq.animate.move_to(UP * 1.3)],
                       [Write(ex)]], frac=0.85)

        grad = MathTex(r"\nabla_{\mathbf{m}} E = -2\,\mathbf{G}^T\mathbf{d} + "
                       r"2\,\mathbf{G}^T\mathbf{G}\,\mathbf{m} = \mathbf{0}",
                       tex_to_color_map=BF)
        fit(grad.scale(0.9)).move_to(DOWN * 2.0)
        self.beat("To minimize E, we take the gradient with respect to m, and set it to "
                  "zero. The first term does not depend on m. The second is linear in m, "
                  "and the third is quadratic, so the gradient is minus two G transpose "
                  "d, plus two G transpose G m.",
                  Write(grad))

        normal = MathTex(r"\mathbf{G}^T\mathbf{G}\,\mathbf{m} = \mathbf{G}^T\mathbf{d}",
                         tex_to_color_map=BF).scale(1.3).move_to(DOWN * 0.3)
        nbox = SurroundingRectangle(normal, color=YELLOW, buff=0.2)
        self.beat_seq("Rearranging gives the normal equations: G transpose G, times m, "
                      "equals G transpose d. This is the same pair of equations we found "
                      "in part one, only now written compactly, and valid for any linear "
                      "model.",
                      [[FadeOut(E_eq, ex), grad.animate.move_to(UP * 1.5)],
                       [Write(normal), Create(nbox)]], frac=0.85)

        # ---------------------------------------------- verify against part 1
        row1 = VGroup(MathTex(r"\mathbf{G}^T\mathbf{G} ="), mat_GT(), mat_G(0.6),
                      MathTex("="),
                      Matrix([["N", r"\textstyle\sum x_i"], [r"\textstyle\sum x_i", r"\textstyle\sum x_i^2"]],
                             h_buff=1.9, v_buff=0.8, bracket_h_buff=0.15)
                      ).arrange(RIGHT, buff=0.25)
        row2 = VGroup(MathTex(r"\mathbf{G}^T\mathbf{d} ="), mat_GT(), vec_d(0.6),
                      MathTex("="),
                      Matrix([[r"\textstyle\sum d_i"], [r"\textstyle\sum x_i d_i"]], v_buff=0.8,
                             bracket_h_buff=0.15)
                      ).arrange(RIGHT, buff=0.25)
        fit(row1.scale(0.72)).move_to(UP * 1.05)
        fit(row2.scale(0.72)).move_to(DOWN * 1.2)
        self.beat_seq("Let's check. G transpose times G multiplies a two by N matrix by an "
                      "N by two matrix, so every entry becomes a sum over the data: N, "
                      "the sum of x, and the sum of x squared, just as in part one. "
                      "G transpose d likewise gives the sum of d, and the sum of x d.",
                      [[*self.wipe(ref)], [FadeIn(row1)], [FadeIn(row2)]], frac=0.85)

        # ------------------------------------------------- inverse solution
        normal2 = normal.copy().scale(0.8).move_to(UP * 1.9)
        sol = MathTex(r"\mathbf{m} = \left(\mathbf{G}^T\mathbf{G}\right)^{-1}\mathbf{G}^T\mathbf{d}",
                      tex_to_color_map=BF).scale(1.3).move_to(UP * 0.2)
        sbox = SurroundingRectangle(sol, color=YELLOW, buff=0.2)
        self.beat_seq("Because G transpose G is a square matrix, if it is invertible we "
                      "can multiply both sides by its inverse and solve for m. The least "
                      "squares solution is m equals G transpose G inverse, times G "
                      "transpose d.",
                      [[*self.wipe(ref), FadeIn(normal2)], [Write(sol), Create(sbox)]],
                      frac=0.85)

        gdag = MathTex(r"\mathbf{G}^{\dagger} = \left(\mathbf{G}^T\mathbf{G}\right)^{-1}"
                       r"\mathbf{G}^T,\qquad \mathbf{m} = \mathbf{G}^{\dagger}\mathbf{d}",
                       tex_to_color_map=BF).move_to(DOWN * 1.6)
        self.beat("The matrix in front of d is called the least squares inverse, or "
                  "generalized inverse, of G. It plays the role that G inverse would "
                  "play if G were square. Applying it to the data gives the best fit "
                  "model in one step.",
                  Write(gdag))

        DETS = r"N\sum x_i^2 - \left(\sum x_i\right)^2"
        inv = MathTex(r"\left(\mathbf{G}^T\mathbf{G}\right)^{-1} = \frac{1}{" + DETS + r"}"
                      r"\begin{bmatrix} \sum x_i^2 & -\sum x_i \\ -\sum x_i & N \end{bmatrix}",
                      substrings_to_isolate=[DETS])
        fit(inv.scale(0.95)).move_to(UP * 0.4)
        det_box = SurroundingRectangle(inv.get_part_by_tex(DETS), color=C_ERR, buff=0.08)
        self.beat_seq("For a line, G transpose G is only two by two, so its inverse is "
                      "easy. We swap the diagonal entries, change the sign of the "
                      "off-diagonal ones, and divide by the determinant: N times the sum "
                      "of x squared, minus the square of the sum of x.",
                      [[*self.wipe(ref)], [Write(inv)], [Create(det_box)]], frac=0.85)

        f1 = MathTex(r"m_1 = \frac{\sum x_i^2 \sum d_i - \sum x_i \sum x_i d_i}{" + DETS + "}",
                     tex_to_color_map=CMAP)
        f2 = MathTex(r"m_2 = \frac{N\sum x_i d_i - \sum x_i \sum d_i}{" + DETS + "}",
                     tex_to_color_map=CMAP)
        fs = VGroup(f1, f2).arrange(RIGHT, buff=0.9)
        fit(fs.scale(0.85)).move_to(DOWN * 0.7)
        inv_small = inv.copy()
        warn = Tex(r"The determinant is zero only if every $x_i$ is the same.",
                   font_size=32, color=C_ERR).move_to(DOWN * 2.2)
        self.beat_seq("Multiplying by G transpose d gives explicit formulas for each "
                      "parameter. The determinant appears in the denominator. It is zero "
                      "only if every x value is identical, which makes sense: measuring "
                      "at a single location cannot tell us anything about a slope.",
                      [[FadeOut(det_box), inv.animate.scale(0.75).move_to(UP * 2.4)],
                       [Write(fs)], [FadeIn(warn)]], frac=0.85)

        num = MathTex(rf"\frac{{1}}{{{DET:g}}}\begin{{bmatrix}} {Sxx:g} & -{Sx:g} \\ -{Sx:g} & {N} \end{{bmatrix}}",
                      rf"\begin{{bmatrix}} {Sd:g} \\ {Sxd:g} \end{{bmatrix}}", "=",
                      rf"\begin{{bmatrix}} {M[0]:.2f} \\ {M[1]:.2f} \end{{bmatrix}}")
        num.scale(1.2).move_to(DOWN * 0.3)
        sol_small = MathTex(r"\mathbf{m} = \left(\mathbf{G}^T\mathbf{G}\right)^{-1}\mathbf{G}^T\mathbf{d}",
                            tex_to_color_map=BF).scale(0.9).move_to(UP * 1.4)
        self.beat_seq("With our five data points, the determinant is fifty. Multiplying "
                      "the inverse by G transpose d gives an intercept of zero point "
                      "zero nine, and a slope of one point zero one, the same answer "
                      "we got in part one.",
                      [[*self.wipe(ref)], [FadeIn(sol_small), Write(num)]], frac=0.85)

        # ---------------------------------------------- orthogonality of e
        left = VGroup(
            MathTex(r"\mathbf{G}^T\mathbf{e} = \mathbf{0}", tex_to_color_map=BF).scale(1.2),
            MathTex(r"\begin{bmatrix} \sum e_i \\ \sum x_i e_i \end{bmatrix} = "
                    r"\begin{bmatrix} 0 \\ 0 \end{bmatrix}", tex_to_color_map=BF).scale(1.1),
            Tex(r"Residuals sum to zero\\and show no trend with $x$", font_size=30,
                color=GREY_B),
        ).arrange(DOWN, buff=0.6).move_to(LEFT * 3.7 + UP * 0.1)
        ax = Axes(x_range=[0, 6, 1], y_range=[-0.5, 0.5, 0.25], x_length=5.6, y_length=3.0,
                  axis_config={"include_tip": False, "font_size": 20, "color": GREY_B},
                  x_axis_config={"include_numbers": False},
                  y_axis_config={"include_numbers": True,
                                 "decimal_number_config": {"num_decimal_places": 2}}
                  ).move_to(RIGHT * 3.6 + DOWN * 0.1)
        xnums = VGroup(*[MathTex(str(i), font_size=22, color=GREY_B)
                         .move_to(ax.c2p(i, -0.5) + DOWN * 0.3) for i in range(1, 6)])
        stems = VGroup(*[VGroup(Line(ax.c2p(x, 0), ax.c2p(x, e), color=C_ERR, stroke_width=5),
                                Dot(ax.c2p(x, e), color=C_ERR, radius=0.08))
                         for x, e in zip(X, RES)])
        ax_lab = Tex(r"residual $e_i$ at each location $x_i$", font_size=28)
        ax_lab.next_to(ax, UP, buff=0.3)
        self.beat_seq("One more important property. The residuals of the best fit are "
                      "orthogonal to every column of G. In other words, G transpose e "
                      "equals zero. For a line, this says that the residuals sum to "
                      "zero, and are uncorrelated with x. No leftover trend remains "
                      "that a line could still explain.",
                      [[*self.wipe()], [Write(left[0]), FadeIn(ax), FadeIn(xnums), FadeIn(ax_lab)],
                       [FadeIn(left[1]), LaggedStart(*[Create(s) for s in stems],
                                                     lag_ratio=0.3)],
                       [FadeIn(left[2])]], frac=0.85)

        # ---------------------------------------------------- misfit bowl
        w, V = np.linalg.eigh(GTG)
        # coordinates are shifted so the axes sit at the lower left:
        #   u = m1 + 1.5,  v = m2 - 0.4
        ax2 = Axes(x_range=[0, 3.0, 0.5], y_range=[0, 1.2, 0.2],
                   x_length=9.0, y_length=3.5,
                   axis_config={"include_tip": False, "font_size": 22, "color": GREY_B},
                   x_axis_config={"include_numbers": False},
                   y_axis_config={"include_numbers": False}
                   ).move_to(UP * 0.55 + RIGHT * 0.3)
        ax2.x_axis.add_labels({round(m + 1.5, 3): MathTex(f"{m:g}", font_size=22)
                               for m in np.arange(-1.5, 1.51, 0.5)})
        ax2.y_axis.add_labels({round(m - 0.4, 3): MathTex(f"{m:.1f}", font_size=22)
                               for m in np.arange(0.4, 1.61, 0.2)})

        def c2p(m):
            return ax2.c2p(m[0] + 1.5, m[1] - 0.4)

        x2 = MathTex(r"m_1\ \text{(intercept)}", color=C_M1, font_size=34)
        x2.next_to(ax2.x_axis, DOWN, buff=0.45)
        y2 = MathTex(r"m_2\ \text{(slope)}", color=C_M2, font_size=34).rotate(PI / 2)
        y2.next_to(ax2.y_axis, LEFT, buff=0.7)

        def ellipse(c, color):
            return ParametricFunction(
                lambda t: c2p(M + V[:, 0] * np.sqrt(c / w[0]) * np.cos(t)
                              + V[:, 1] * np.sqrt(c / w[1]) * np.sin(t)),
                t_range=[0, TAU], color=color, stroke_width=4)

        levels = [0.1, 0.4, 0.9, 1.6]
        cols = [YELLOW, ORANGE, "#e8743b", C_ERR]
        ells = VGroup(*[ellipse(c, col) for c, col in zip(levels, cols)])
        best = Dot(c2p(M), color=WHITE, radius=0.09)
        best_lab = Tex("least squares solution", font_size=26).move_to(c2p([0.95, 1.45]))
        best_arrow = Arrow(best_lab.get_left() + DOWN * 0.05, best.get_top() + UP * 0.02, buff=0.08,
                           stroke_width=3, max_tip_length_to_length_ratio=0.3)
        self.beat_seq("Geometrically, E is a quadratic bowl over the space of the model "
                      "parameters. Its contours are ellipses, centered on the least "
                      "squares solution. Each ellipse connects all the combinations of "
                      "intercept and slope that give the same misfit.",
                      [[*self.wipe()], [FadeIn(ax2), FadeIn(x2, y2)],
                       [LaggedStart(*[Create(e) for e in ells], lag_ratio=0.3)],
                       [FadeIn(best), FadeIn(best_lab), Create(best_arrow)]],
                      frac=0.85)

        valley = Tex(r"a long, thin valley: many $(m_1, m_2)$ fit almost equally well",
                     font_size=30, color=GREY_B).to_edge(UP, buff=0.4)
        self.beat("Notice how long and thin these ellipses are. Many different "
                  "combinations of intercept and slope fit the data almost equally "
                  "well, so noise in the data pushes the solution along the valley.",
                  FadeIn(valley), Indicate(ells[3], color=WHITE, scale_factor=1.05))

        self.beat("The matrix G transpose G sets this shape, and its inverse is what "
                  "carries noise from the data into the model. We will quantify that "
                  "in the next lecture.",
                  Indicate(ells[1], color=WHITE, scale_factor=1.05))

        # -------------------------------------------------------- summary
        rows = [
            ("stack the equations", MathTex(r"\mathbf{d} = \mathbf{G}\,\mathbf{m}", tex_to_color_map=BF)),
            ("minimize the misfit", MathTex(r"\mathbf{G}^T\mathbf{G}\,\mathbf{m} = \mathbf{G}^T\mathbf{d}", tex_to_color_map=BF)),
            ("solve for the model", MathTex(r"\mathbf{m} = \left(\mathbf{G}^T\mathbf{G}\right)^{-1}\mathbf{G}^T\mathbf{d}", tex_to_color_map=BF)),
        ]
        summary = VGroup()
        for i, (txt, eqn) in enumerate(rows):
            y = 1.7 - 1.5 * i
            lab = Text(txt, font_size=30, color=GREY_B).move_to(LEFT * 6.6 + UP * y, aligned_edge=LEFT)
            eqn.scale(1.15).move_to(RIGHT * 0.6 + UP * y, aligned_edge=LEFT)
            summary.add(lab, eqn)
        self.beat_seq("To summarize: stacking the equations gives d equals G m. Minimizing "
                      "the squared misfit gives the normal equations. And solving them "
                      "gives m equals G transpose G inverse, times G transpose d. The "
                      "same recipe works for any linear model with any number of "
                      "parameters. The only thing that changes is the matrix G.",
                      [[*self.wipe()], [LaggedStart(*[FadeIn(s, shift=RIGHT * 0.2) for s in summary],
                                                    lag_ratio=0.25)]], frac=0.7)

        self.finish("part2")
