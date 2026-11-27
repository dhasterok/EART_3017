import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # lecture_notes/source
from lecture_base import *


class Part1(Lecture):
    """Linear least squares, part 1: fit a line, define the misfit, minimize it."""

    def script(self):
        # ------------------------------------------------------------ title
        title = Text("Linear least squares", font_size=58, weight=BOLD)
        sub = Text("Part 1: fitting a line to data", font_size=32, color=GREY_B)
        VGroup(title, sub).arrange(DOWN, buff=0.4)
        self.beat("In this lecture we derive linear least squares from scratch. "
                  "We start with the simplest possible case, fitting a straight line "
                  "to a set of measurements. In part two, we will generalize the "
                  "result using matrices.",
                  Write(title), FadeIn(sub, shift=UP * 0.2), frac=0.4)

        # ------------------------------------------------------------- plot
        axes = Axes(x_range=[0, 6, 1], y_range=[0, 6, 1], x_length=6.0, y_length=4.0,
                    axis_config={"include_tip": False, "include_numbers": True,
                                 "font_size": 22, "color": GREY_B}
                    ).move_to(LEFT * 3.0 + UP * 0.7)
        xl = Tex(r"location, $x$", font_size=28).next_to(axes.x_axis, DOWN, buff=0.55)
        yl = Tex(r"observation, $d$", font_size=28).rotate(PI / 2)
        yl.next_to(axes.y_axis, LEFT, buff=0.6)
        dots = VGroup(*[Dot(axes.c2p(x, d), color=C_DATA, radius=0.09)
                        for x, d in zip(X, D)])
        lab1 = MathTex("(x_1, d_1)", font_size=26, color=C_DATA).next_to(dots[0], DR, buff=0.12)
        labN = MathTex("(x_N, d_N)", font_size=26, color=C_DATA).next_to(dots[-1], LEFT, buff=0.15)

        def L(m1, m2):
            return Line(axes.c2p(0, m1), axes.c2p(5.6, m1 + 5.6 * m2),
                        color=WHITE, stroke_width=4)

        def I(m1):
            return Dot(axes.c2p(0, m1), color=C_M1, radius=0.1)

        def S(m1, m2):
            return VGroup(*[Line(axes.c2p(x, d), axes.c2p(x, m1 + m2 * x),
                                 color=C_ERR, stroke_width=5)
                            for x, d in zip(X, D)])

        self.beat_seq("Suppose we make N measurements. Each observation, d sub i, "
                      "is made at a location, x sub i. When we plot them, they scatter "
                      "around a trend, because real measurements always contain noise.",
                      [[FadeOut(title, sub), FadeIn(axes), FadeIn(xl, yl)],
                       [LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.3)]],
                      frac=0.85)

        self.beat("The first observation, d sub one, was made at x sub one, and the "
                  "last, d sub N, at x sub N. Everything we do next will be expressed "
                  "in terms of these pairs.",
                  FadeIn(lab1), FadeIn(labN))

        # ------------------------------------------------------------ model
        model = MathTex("d", "=", "m_1", "+", "m_2", "x").scale(1.25)
        model[0].set_color(C_DATA); model[2].set_color(C_M1); model[4].set_color(C_M2)
        model.move_to(RIGHT * 3.7 + UP * 2.6)
        line, ic = L(0.2, 0.4), I(0.2)
        self.beat("We would like a simple model for the trend, so we choose a straight "
                  "line: d equals m one plus m two times x. The intercept, m one, and "
                  "the slope, m two, are the model parameters we want to find.",
                  Write(model), Create(line), FadeIn(ic), FadeOut(lab1, labN))

        self.beat_seq("Of course, many different lines are possible, depending on our "
                      "choice of m one and m two. Some clearly miss the data, while "
                      "others look much better. We need a rule for deciding which line "
                      "is best.",
                      [[Transform(line, L(2.0, 0.3)), Transform(ic, I(2.0))],
                       [Transform(line, L(0.5, 0.9)), Transform(ic, I(0.5))],
                       [Transform(line, L(0.8, 0.7)), Transform(ic, I(0.8))]],
                      frac=0.9)

        # ----------------------------------------------------------- system
        def sys_line(i):
            t = MathTex(f"d_{{{i}}}", "=", "m_1", "+", "m_2", f"x_{{{i}}}")
            t[0].set_color(C_DATA); t[2].set_color(C_M1); t[4].set_color(C_M2)
            return t

        system = VGroup(sys_line("1"), sys_line("2"), MathTex(r"\vdots"),
                        sys_line("N")).arrange(DOWN, buff=0.35).scale(1.05)
        system.move_to(RIGHT * 3.7 + UP * 0.35)
        note = Tex(r"$N$ equations, 2 unknowns", font_size=32)
        note.next_to(system, DOWN, buff=0.45)
        self.beat("Each measurement gives us one equation. The first point says d sub "
                  "one equals m one plus m two x sub one. The second gives another "
                  "equation, and so on, up to measurement N.",
                  LaggedStart(*[Write(s) if i != 2 else FadeIn(s)
                                for i, s in enumerate(system)], lag_ratio=0.5),
                  FadeOut(model), frac=0.7)

        self.beat("That is N equations, but only two unknowns. Because the data are "
                  "noisy, no single line passes through every point, so the equations "
                  "cannot all be satisfied. Instead, we look for the line that fits best.",
                  Write(note), Indicate(dots, color=C_DATA, scale_factor=1.15))

        # ----------------------------------------------------------- misfit
        segs = S(0.8, 0.7)
        e_lab = MathTex("e_3", color=C_ERR, font_size=30).next_to(segs[2], LEFT, buff=0.1)
        res_pos = RIGHT * 3.7 + DOWN * 0.1
        r1 = MathTex(r"e_i = d_i - \left(m_1 + m_2 x_i\right)", tex_to_color_map=CMAP)
        lhs_w = MathTex(r"E(m_1,m_2)").width
        r2 = MathTex(r"E(m_1,m_2) = \sum_{i=1}^{N} e_i^2", tex_to_color_map=CMAP)
        r3 = MathTex(r"= \sum_{i=1}^{N}\left(d_i - m_1 - m_2 x_i\right)^2",
                     tex_to_color_map=CMAP)
        res = VGroup(r1, r2, r3).arrange(DOWN, aligned_edge=LEFT, buff=0.5)
        res.scale(0.9).move_to(res_pos)

        self.beat_seq("To quantify how well a line fits, we measure the vertical "
                      "distance from each point to the line. This residual, e sub i, "
                      "is the observation minus the value predicted by the model.",
                      [[FadeOut(system, note)], [Create(segs), FadeIn(e_lab)], [Write(r1)]],
                      frac=0.85)

        self.beat("To summarize the misfit with a single number, we add up the squared "
                  "residuals. We call this sum E. It depends on our choice of m one "
                  "and m two.",
                  Write(r2))

        self.beat("Squaring does two useful things: positive and negative residuals "
                  "can no longer cancel each other, and E is a smooth function of the "
                  "parameters, so we can use calculus. Our goal is to choose m one "
                  "and m two so that E is as small as possible.",
                  Write(r3))

        # --------------------------------------------------- minimization
        plot_grp = VGroup(axes, xl, yl, dots, lab1, labN, line, ic, segs)
        E_top = MathTex(r"E(m_1,m_2) = \sum_{i=1}^{N}\left(d_i - m_1 - m_2 x_i\right)^2",
                        tex_to_color_map=CMAP).scale(0.85).move_to(UP * 3.1)
        dE1 = MathTex(r"\frac{\partial E}{\partial m_1} = -2\sum_{i=1}^{N}"
                      r"\left(d_i - m_1 - m_2 x_i\right) = 0", tex_to_color_map=CMAP)
        dE2 = MathTex(r"\frac{\partial E}{\partial m_2} = -2\sum_{i=1}^{N} x_i"
                      r"\left(d_i - m_1 - m_2 x_i\right) = 0", tex_to_color_map=CMAP)
        dE1.scale(0.9).move_to(UP * 1.5)
        dE2.scale(0.9).move_to(UP * 0.0)
        self.beat_seq("E depends on only two numbers, m one and m two. At the "
                      "minimum, the slope of E in each of those directions must be "
                      "zero. So we differentiate E with respect to each parameter, "
                      "and set the result equal to zero.",
                      [[FadeOut(plot_grp, e_lab, r1, r2, r3)], [Write(E_top)]],
                      frac=0.7)

        self.beat("Differentiating with respect to m one, the chain rule brings out a "
                  "factor of minus one from inside the bracket. We are left with minus "
                  "two times the sum of the residuals. Setting this to zero is our "
                  "first condition.",
                  Write(dE1))

        self.beat("Differentiating with respect to m two brings out x sub i instead. "
                  "So the second condition says that the residuals, each weighted by "
                  "its location, must also sum to zero.",
                  Write(dE2))

        n1 = MathTex(r"N\, m_1 + \left(\sum_{i=1}^{N} x_i\right) m_2 = \sum_{i=1}^{N} d_i",
                     tex_to_color_map=CMAP)
        n2 = MathTex(r"\left(\sum_{i=1}^{N} x_i\right) m_1 + \left(\sum_{i=1}^{N} x_i^2\right) m_2"
                     r" = \sum_{i=1}^{N} x_i d_i", tex_to_color_map=CMAP)
        fit(n1.scale(0.85)).move_to(UP * 1.5)
        fit(n2.scale(0.85)).move_to(UP * 0.0)
        self.beat("Now we move everything that contains m one or m two to the left, "
                  "and everything that does not to the right. The sum of m one over N "
                  "points is simply N times m one. We get two linear equations in the "
                  "two unknowns. These are called the normal equations.",
                  ReplacementTransform(dE1, n1), ReplacementTransform(dE2, n2),
                  frac=0.7)

        mat = MathTex(r"\begin{bmatrix} N & \sum x_i \\ \sum x_i & \sum x_i^2 \end{bmatrix}",
                      r"\begin{bmatrix} m_1 \\ m_2 \end{bmatrix}", "=",
                      r"\begin{bmatrix} \sum d_i \\ \sum x_i d_i \end{bmatrix}",
                      tex_to_color_map=CMAP).scale(0.95).move_to(DOWN * 1.75)
        box = SurroundingRectangle(mat, color=YELLOW, buff=0.2)
        self.beat("We can write the pair of equations compactly as a two by two matrix "
                  "equation. The matrix contains sums of the x values, and the vector "
                  "on the right contains sums of the data. Notice that the matrix is "
                  "symmetric. In part two, we will see where this structure comes from.",
                  Write(mat), Create(box), frac=0.5)

        # ------------------------------------------------ numbers + result
        num = MathTex(rf"\begin{{bmatrix}} {N} & {Sx:g} \\ {Sx:g} & {Sxx:g} \end{{bmatrix}}",
                      r"\begin{bmatrix} m_1 \\ m_2 \end{bmatrix}", "=",
                      rf"\begin{{bmatrix}} {Sd:g} \\ {Sxd:g} \end{{bmatrix}}",
                      tex_to_color_map=CMAP)
        fit(num, 6.4).move_to(LEFT * 3.4 + UP * 0.9)
        plot_grp.scale(0.85).move_to(RIGHT * 3.5 + UP * 0.5)
        self.beat_seq("For our five data points, N is five, the sum of x is fifteen, "
                      "the sum of x squared is fifty five, the sum of d is fifteen "
                      "point six, and the sum of x times d is fifty six point nine. "
                      "These are just numbers we can compute directly from the data.",
                      [[FadeOut(E_top, n1, n2, box), ReplacementTransform(mat, num)],
                       [FadeIn(plot_grp)]],
                      frac=0.7)

        sol = MathTex(f"m_1 = {M[0]:.2f}", r",\quad", f"m_2 = {M[1]:.2f}")
        sol[0].set_color(C_M1); sol[2].set_color(C_M2)
        sol.scale(1.1).move_to(LEFT * 3.4 + DOWN * 0.8)
        self.beat_seq("Solving this two by two system gives an intercept of about zero "
                      "point zero nine, and a slope of about one point zero one. The "
                      "line now runs through the data with small residuals, and no "
                      "other line has a smaller total squared misfit.",
                      [[Write(sol)],
                       [Transform(line, L(*M)), Transform(ic, I(M[0])),
                        Transform(segs, S(*M))]],
                      frac=0.8)

        end = Text("Next: the matrix formulation", font_size=40, color=GREY_B)
        self.beat("In part two, we rewrite all of this in matrix form. That version "
                  "works for any number of parameters, and it shows us what the inverse "
                  "solution really looks like.",
                  *self.wipe(), FadeIn(end, shift=UP * 0.2), frac=0.5)

        self.finish("part1")
