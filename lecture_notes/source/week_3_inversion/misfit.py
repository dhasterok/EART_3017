"""
Two-panel least-squares picture: data + line (left), misfit vs. slope (right).

    manim -qm misfit_sweep.py MisfitSweep        # 720p30
    manim -ql misfit_sweep.py MisfitSweep        # fast preview
    python misfit_sweep.py                       # same as -ql (see bottom of file)

Idea
----
The line is forced through the data mean (xbar, ybar), so its intercept is fixed
by its slope m:      yhat_i = ybar + m (x_i - xbar)
Rotating the line about the mean then changes ONE parameter, and the misfit

    phi^2(m) = sum_i (y_i - yhat_i)^2

is a parabola in m with its minimum at  mhat = Sxy / Sxx.  (Minimizing over the
intercept too gives exactly this curve, so it is the full least-squares misfit.)

Uncertainty: for known noise sigma, chi^2 = phi^2 / sigma^2 and
    phi^2(m) = phi^2_min + Sxx (m - mhat)^2
so the points with  phi^2 <= phi^2_min + sigma^2  (delta-chi^2 = 1) are
    m = mhat +/- sigma / sqrt(Sxx).
"""
#from manim import *
#import numpy as np
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # lecture_notes/source
from lecture_base import *
from lecture_frames import opening, recap, closing

BG = "#15171c"
config.background_color = BG

# ---- colors (same meaning as the lecture videos) ---------------------------
C_DATA = P.ink[2]      # observations
C_PRED = P.ink[3]      # model predictions  yhat_i
C_ERR = P.ink[5]       # residuals / misfit
C_M = P.ink[4]         # the model parameter (slope) and best fit
C_UNC = P.ink[1]       # uncertainty

# ---- timing knobs (seconds) -------------------------------------------------
T_FADE = 0.6            # ordinary fade in / out
T_SWEEP = 2.0           # time to rotate the line from one sample to the next
T_DROP = 0.5            # time to drop a dashed line + misfit point
T_MOVE = 1.6            # move/shrink of the left panel
HOLD = 1.0              # pauses

# ---- synthetic data (fixed seed, so every render is identical) -------------
rng = np.random.default_rng(7)
N, SIGMA, A_TRUE, B_TRUE = 15, 1.4, 4.0, 0.8
x = np.sort(rng.uniform(0.6, 9.4, N))
y = A_TRUE + B_TRUE * x + rng.normal(0.0, SIGMA, N)
xb, yb = x.mean(), y.mean()
Sxx = np.sum((x - xb) ** 2)
Sxy = np.sum((x - xb) * (y - yb))
m_hat = Sxy / Sxx
sig_m = SIGMA / np.sqrt(Sxx)


def E(m): #phi^2(m)
    """misfit for a line of slope m through the data mean"""
    return np.sum(((y - yb) - m * (x - xb)) ** 2)


E_min = E(m_hat)
E_thr = E_min + SIGMA ** 2                       # delta chi^2 = 1
OFFS = np.linspace(-0.5, 0.5, 7)
M_S = m_hat + OFFS                               # slopes where lines are dropped
for m in M_S:                                    # every line must stay on the axes
    assert 0 < yb - m * xb and yb + m * (10 - xb) < 14


class MisfitSweep(Lecture):
    # Narration audio: False = silent (word-count timing + captions), True = edge-tts
    # voice, None = follow the AUDIO environment variable (AUDIO=0 turns it off).
    AUDIO = True

    def script(self):
        fw = config.frame_width

        # Title screen and key points
        self.opening("Fitting models to data: Misfit",
                "Derrick Hasterok",
                caption="",
                logo="latex/au-logo-purple-horizontal.svg", unit="Unit 2: Inverse theory", chapter="19.8",
                key_points=[("Define the misfit",
                             "First we define the misfit between a line and the data."),
                            ("Minimize misfit",
                             "Then we minimize the misfit to find the optimal, *best*, model parameter."),
                            ("Measure the uncertainty",
                             "Finally we estimate how uncertain we are in the optimal model parameter.")])

        # ===============================================================
        # BUILD every object first (nothing is on screen yet).  The
        # beats below then reveal them, one narration chunk at a time.
        # ===============================================================
        ax = Axes(x_range=[0, 10, 2], y_range=[0, 14, 2], x_length=8.2, y_length=5.0,
                  axis_config={"include_tip": False, "font_size": 32, "color": GREY_B},
                  x_axis_config={"include_numbers": True},
                  y_axis_config={"include_numbers": True}).move_to(UP * 0.1)
        xl = MathTex("x").scale(1.3).next_to(ax.x_axis, DOWN, buff=0.4)
        yl = MathTex("y").scale(1.3).next_to(ax.y_axis, LEFT, buff=0.5)
        dots = VGroup(*[Dot(ax.c2p(a, b), radius=0.08, color=C_DATA) for a, b in zip(x, y)])
        mean_dot = Dot(ax.c2p(xb, yb), radius=0.1, color=YELLOW)
        label_mean = Tex(r"data mean $(\bar x,\bar y)$", font_size=30, color=YELLOW)
        label_mean.next_to(mean_dot, DR, buff=0.12)

        # --- things that follow the slope tracker (always_redraw) ------------
        L0 = ax.x_axis.get_length()                      # to keep marker sizes
        def fac():                                       # proportional after scaling
            return ax.x_axis.get_length() / L0

        m_t = ValueTracker(M_S[0])                       # current slope
        hl = ValueTracker(0)                             # 0 = thin white, 1 = bold orange

        def line_pts(m):
            return ax.c2p(0, yb - m * xb), ax.c2p(10, yb + m * (10 - xb))

        fit_line = always_redraw(lambda: Line(
            *line_pts(m_t.get_value()),
            stroke_width=4 + 5 * hl.get_value(),
            color=interpolate_color(WHITE, ManimColor(C_M), hl.get_value())))
        res_segs = always_redraw(lambda: VGroup(*[
            Line(ax.c2p(a, b), ax.c2p(a, yb + m_t.get_value() * (a - xb)),
                 color=C_ERR, stroke_width=3)
            for a, b in zip(x, y)]))
        yhat_dots = always_redraw(lambda: VGroup(*[
            Circle(radius=0.075 * fac(), color=C_PRED, stroke_width=3)
            .set_fill(BG, 1).move_to(ax.c2p(a, yb + m_t.get_value() * (a - xb)))
            for a in x]))

        eq_model = MathTex(r"\hat y_i = \bar y + m\,(x_i-\bar x)", font_size=38)
        eq_model.to_edge(UP, buff=0.55)

        # label one data point: y_i, yhat_i and the residual r_i
        yh0 = yb + M_S[0] * (x - xb)
        i0 = int(np.argmax(np.abs(y - yh0)))
        up = y[i0] > yh0[i0]
        P_y, P_yh = ax.c2p(x[i0], y[i0]), ax.c2p(x[i0], yh0[i0])
        lab_y = MathTex("y_i", color=C_DATA, font_size=34).next_to(P_y, UL if up else DR, buff=0.1)
        lab_yh = MathTex(r"\hat y_i = m\,x_i + y_0", color=C_PRED, font_size=34).next_to(P_yh, DR if up else UL, buff=0.1)

        # pieces:             0      1    2      3    4
        eq_residual = MathTex("r_i", "=", "y_i", "-", r"\hat y_i", color=C_ERR, font_size=30)
        eq_residual[0].set_color(C_ERR)
        eq_residual[2].set_color(C_DATA)
        eq_residual[4].set_color(C_PRED)
        
        eq_residual.move_to(ax.c2p(6.2, 12.9))             # empty region above the data, tied on by a leader line

        lead = Line(eq_residual.get_right() + RIGHT * 0.08, (P_y + P_yh) / 2, color=C_ERR, stroke_width=1.5)
        for t in (lab_y, lab_yh, eq_residual):
            t.set_stroke(BG, 6, background=True)     # keeps labels legible over data

        # for the move in section 3
        grp = VGroup(ax, xl, yl, dots, mean_dot, eq_residual)      # static parts only
        s = 0.45 * fw / grp.width
        target = np.array([-fw / 4, -0.15, 0])
        eq_model_target = eq_model.copy().scale(0.8).move_to([-fw / 4, 2.9, 0])

        # ===============================================================
        # NARRATED PART.  beat(text, anim, anim, ...)  plays the
        # animations TOGETHER while the text is spoken;  beat_seq(text,
        # [[step 1], [step 2]]) plays the steps ONE AFTER ANOTHER.  The
        # beat's length comes from the narration, so run_time= on the
        # animations is ignored here.
        # ===============================================================
        self.beat_seq("Let's say we have some data and we want to fit a line through it.  We'll label these data y sub i.",
                      [[FadeIn(ax), FadeIn(xl), FadeIn(yl)],
                       [LaggedStart(*[FadeIn(d, scale=0.5) for d in dots], lag_ratio=0.12)], FadeIn(lab_y)])

        self.beat("We'll make it simpler by forcing the line to go through the mean of the data.",
                  FadeIn(mean_dot, scale=0.5), FadeIn(label_mean))

        self.beat("Now we add a line through the mean, but since we don't know the optimal slope, let's choose with a random one.",
                  FadeOut(label_mean), FadeIn(fit_line), FadeIn(eq_model))

        self.beat_seq("Now for each data point, we project it onto the line we've just drawn to get a predicted value and label these points y hat sub i.",
                  [[FadeIn(yhat_dots)], [FadeIn(lab_yh)]])

        self.beat("Taking the difference between the data and the predicted values gives us the residuals, r sub i.",
                  FadeIn(res_segs), FadeIn(eq_residual), FadeIn(lead))

        self.beat("Our goal is to find the line that minimizes the misfit.",
                  FadeOut(lab_y), FadeOut(lab_yh), FadeOut(lead))

        self.play(grp.animate.scale(s).move_to(target),
                  Transform(eq_model, eq_model_target),run_time=T_MOVE)

        # ---- from here on: still silent (plain self.play), to be narrated next ----
        self.caption_off()
        self.wait(0.3)

        # ===============================================================
        # 4. RIGHT PANEL: misfit vs slope
        # ===============================================================
        x_lo = 0.2 * np.floor((m_hat - 0.65) / 0.2)
        x_hi = 0.2 * np.ceil((m_hat + 0.65) / 0.2)
        E_lo = 5 * np.floor((E_min - 12) / 5)
        E_hi = 5 * np.ceil(max(E(M_S[0]), E(M_S[-1])) / 5)
        ax_r = Axes(x_range=[x_lo, x_hi, 0.2], y_range=[E_lo, E_hi, 5],
                    x_length=0.92 * ax.x_axis.get_length(), y_length=ax.y_axis.get_length(),
                    axis_config={"include_tip": False, "font_size": 22, "color": GREY_B},
                    x_axis_config={"include_numbers": True,
                                   "decimal_number_config": {"num_decimal_places": 1}},
                    y_axis_config={"include_numbers": True,
                                   "decimal_number_config": {"num_decimal_places": 0}})
        ax_r.move_to(ax.get_center() + RIGHT * (fw / 2 + 0.4))
        xl_r = Tex(r"model parameter, slope $m$").next_to(ax_r.x_axis, DOWN, buff=0.5)
        xl_r.scale(0.9)
        yl_r = Tex(r"misfit, $\phi^2$").rotate(PI / 2).next_to(ax_r.y_axis, LEFT, buff=0.55)
        yl_r.scale(0.9)
        # narration shared out between the terms (one step per entry in order)
        eq_misfit = MathTex(r"\phi^2", "(", "m", ")", r"=\sum_{i=1}^{N}\,", "r_i^2", font_size=32)

        eq_misfit[0].set_color(C_ERR)      # phi^2
        eq_misfit[2].set_color(C_M)        # m
        eq_misfit[5].set_color(C_ERR)      # r_i

        eq_misfit.move_to([ax_r.get_center()[0], 0, 0])


        self.beat_seq("We square the residuals to make them positive, then sum them to obtain a single number that measures how well the line fits the data. We call this result the misfit.", 
                    self.reveal_steps(eq_misfit, order=[5, 4, [0, 1, 3], 2], rest="last"))

        self.play(eq_misfit.animate.move_to([ax_r.get_center()[0], 2.9, 0]))


        self.beat("Let's see what happens to the misfit as we vary the slope.", FadeIn(ax_r), FadeIn(xl_r), FadeIn(yl_r)) #run_time=T_FADE + 0.2)

        fan = VGroup()          # dashed lines + numbers on the left panel
        mis = VGroup()          # dots + numbers on the right panel

        def drop(k, with_dot=True):
            """dashed copy of the current line (left) + numbered misfit point (right)"""
            m = M_S[k]
            p0, p1 = line_pts(m)
            dash = DashedLine(p0, p1, dash_length=0.12, stroke_width=2.5, color=GREY_B)
            lab = Text(str(k + 1), font_size=14, color=WHITE).next_to(p1, RIGHT, buff=0.08)
            fan.add(dash, lab)
            parts = [FadeIn(dash), FadeIn(lab)]
            if with_dot:
                dot = Dot(ax_r.c2p(m, E(m)), radius=0.07, color=C_ERR)
                side = LEFT if k < 3 else (RIGHT if k > 3 else DOWN)
                num = Text(str(k + 1), font_size=18, color=WHITE).next_to(dot, side, buff=0.12)
                mis.add(dot, num)
                parts += [FadeIn(dot, scale=2.0), FadeIn(num)]
            return AnimationGroup(*parts, run_time=T_DROP)

        # the current line's misfit, plotted first
        cursor = always_redraw(lambda: Circle(radius=0.13, color=WHITE, stroke_width=3)
                               .move_to(ax_r.c2p(m_t.get_value(), E(m_t.get_value()))))
        dot0 = Dot(ax_r.c2p(M_S[0], E(M_S[0])), radius=0.07, color=C_ERR)
        num0 = Text("1", font_size=18).next_to(dot0, LEFT, buff=0.12)
        mis.add(dot0, num0)
        self.play(FadeIn(dot0, scale=2.0), FadeIn(num0), FadeIn(cursor), run_time=T_FADE)
        self.wait(HOLD)

        # ===============================================================
        # 5. rotate the line about the mean; drop dashed lines + misfit
        # points
        # ===============================================================
        self.beat("As we rotate the line about the mean, we can see how the misfit changes.")
        for k in range(len(M_S)):
            anims = [drop(k, with_dot=(k > 0))]                   # point 1 already plotted
            if k < len(M_S) - 1:
                anims.append(ApplyMethod(m_t.set_value, M_S[k + 1],
                                         run_time=T_SWEEP, rate_func=linear))
            self.play(*anims)
        self.wait(0.5)

        # the discrete samples trace out the misfit curve
        curve = ax_r.plot(E, x_range=[M_S[0], M_S[-1]], color=C_ERR, stroke_width=3)
        self.beat("Connecting the dots, we can trace out the misfit curve.", Create(curve))#, run_time=1.5)
        self.bring_to_front(mis)
        self.wait(HOLD)

        self.beat("If we had multiple model parameters that we use to fit the data, say including the intercept, the misfit would be a surface in a higher-dimensional space.")

        # ===============================================================
        # 6. the minimum: dphi/dm = 0, and the best-fit line
        # ===============================================================
        self.beat("To find the optimal slope, we find the minimum of the misfit function, which occurs when the derivative with respect to the slope is zero.",
                  m_t.animate.set_value(m_hat),
                  hl.animate.set_value(1),
                  fan.animate.set_opacity(0.3))#, run_time=2.0)
        min_dot = Dot(ax_r.c2p(m_hat, E_min), radius=0.1, color=C_M)
        flat = Line(ax_r.c2p(m_hat - 0.14, E_min),
                    ax_r.c2p(m_hat + 0.14, E_min),
                    color=C_M, stroke_width=4)
        d_lab = MathTex(r"\left.\frac{d\phi^2}{dm}\right|_{\hat m}=0", font_size=34, color=C_M)
        d_lab.move_to(ax_r.c2p(m_hat, E_min + 0.42 * (E_hi - E_min)))
        d_arrow = Arrow(d_lab.get_bottom(),
                        min_dot.get_top() + UP * 0.05,
                        buff=0.08,
                        color=C_M, stroke_width=3, max_tip_length_to_length_ratio=0.25)
        best_lab = Tex(r"best-fit line, slope $\hat m$", font_size=30, color=C_M)
        best_lab.next_to(xl, DOWN, buff=0.3)
        self.play(FadeIn(min_dot, scale=2.5), Create(flat), run_time=T_FADE)
        self.play(FadeIn(d_lab), Create(d_arrow), FadeIn(best_lab), run_time=T_FADE + 0.2)
        self.wait(2.0)

        # =====================================================================
        # 7. uncertainty: phi^2 <= phi^2_min + sigma^2   (delta chi^2 = 1)
        # =====================================================================
        thr = DashedLine(ax_r.c2p(x_lo, E_thr), ax_r.c2p(x_hi, E_thr),
                         dash_length=0.12, color=C_UNC, stroke_width=3)
        thr_lab = VGroup(MathTex(r"\phi^2_{\min}+\sigma^2", font_size=28, color=C_UNC),
                         MathTex(r"(\Delta\chi^2=1)", font_size=28, color=C_UNC)
                         ).arrange(DOWN, aligned_edge=RIGHT, buff=0.08)
        thr_lab.next_to(thr, DOWN, buff=0.1).align_to(thr, RIGHT)
        m_a, m_b = m_hat - sig_m, m_hat + sig_m
        v_a = DashedLine(ax_r.c2p(m_a, E_thr), ax_r.c2p(m_a, E_lo), dash_length=0.1,
                         color=C_UNC, stroke_width=3)
        v_b = DashedLine(ax_r.c2p(m_b, E_thr), ax_r.c2p(m_b, E_lo), dash_length=0.1,
                         color=C_UNC, stroke_width=3)
        y_arrow = E_lo + 0.25 * (E_thr - E_lo)
        span = DoubleArrow(ax_r.c2p(m_a, y_arrow), ax_r.c2p(m_b, y_arrow), buff=0,
                           color=C_UNC, stroke_width=3, tip_length=0.15)
        span_lab = MathTex(r"\pm\sigma_m", font_size=30, color=C_UNC).next_to(span, UP, buff=0.08)
        sig_eq = MathTex(r"\sigma_m=\frac{\sigma}{\sqrt{\sum_i (x_i-\bar x)^2}}",
                         font_size=30, color=C_UNC)
        sig_eq.move_to([-fw / 4, -3.35, 0])

        # left panel: the family of lines that fit "equally well"
        def tri(xv):
            return Polygon(ax.c2p(xb, yb),
                           ax.c2p(xv, yb + m_a * (xv - xb)),
                           ax.c2p(xv, yb + m_b * (xv - xb)),
                           color=C_UNC, fill_color=C_UNC, fill_opacity=0.28, stroke_width=0)
        wedge = VGroup(tri(0), tri(10))
        result = MathTex(rf"\hat m = {m_hat:.2f}\ \pm\ {sig_m:.2f}", font_size=36)
        result.next_to(xl_r, DOWN, buff=0.3)

        self.play(FadeOut(d_lab), FadeOut(d_arrow), FadeOut(flat), run_time=T_FADE)
        self.play(Create(thr), FadeIn(thr_lab), run_time=1.0)
        self.wait(0.5)
        self.play(Create(v_a), Create(v_b), run_time=1.0)
        self.play(FadeIn(span), FadeIn(span_lab), FadeIn(wedge), run_time=T_FADE + 0.2)
        self.beat("The uncertainty of the slope is determined by the range of slopes that lie in a relatively flat region of the misfit surface about the minimum.", FadeIn(sig_eq), FadeIn(result))#, run_time=T_FADE + 0.2)

        self.beat("What we have performed here is a grid search, where we evaluate the misfit at a discrete set of slopes.  While this can be useful to understand our model, with several hundred or thousand parameters, this approach becomes computationally expensive.  In practice, we would use a more efficient method to find the minimum and uncertainty.  ", FadeOut(wedge), FadeOut(span), FadeOut(span_lab), FadeOut(v_a), FadeOut(v_b), FadeOut(thr), FadeOut(thr_lab), FadeOut(sig_eq))#, run_time=T_FADE + 0.2)

        self.beat("Now, we will start to explore such methods.  These methods, while the same, have been given different names and terminology depending on the field: *regression* in statistics, *parameter estimation* in physics, and {C_M|*inversion*} in geophysics.")
        self.wait(3.0)

        self.clear_all()

        # Common misfit forms
        eq_rms = MathTex(r"\phi(m) = ", r"\Big(", r"\frac{1}{N} \sum_{i=1}^{N}", r"r_i^2", r"\Big)^{1/2}", font_size=36)
        eq_rms.move_to(UP * 2.9)

        self.beat("Let's look at three common forms of the misfit.")
        self.beat_seq("The first is very similar to the misfit that we used earlier, though we normalize by the number of data and take the square root.", self.reveal_steps(eq_rms, [0, 3, 2, (1, 4)]))
        self.beat("We call this form the *root-mean-square*, or **RMS**, misfit. Minimizing it gives exactly the same model, because the square root and the factor of one over N don't move the minimum. The difference is that the value now has the same units as the data, and represents a typical distance between the data and the model, which makes it easier to interpret.")

        eq_chi_sq = MathTex(r"\chi^2(m) =", r"\sum_{i=1}^{N}", r"\frac{r_i^2}{\sigma_i^2}", font_size=36)
        eq_chi_sq.move_to(ORIGIN)

        self.beat_seq("In the second form, we divide each residual by the uncertainty of that datum, sigma sub i, before squaring.", self.reveal_steps(eq_chi_sq, [0, 2, 1]))
        self.beat("We call this the *chi-squared* misfit. Each residual is now measured in standard deviations, so the misfit is dimensionless. Data with small uncertainties count for more, so unless all of the uncertainties are equal, minimizing chi-squared gives a different model than minimizing the RMS misfit.")

        self.beat("If the model is right and the uncertainties are correct, each term in the sum is about one on average, so chi-squared should be close to the number of degrees of freedom, not to one.")

        eq_red_chi_sq = MathTex(r"\chi^2_\nu(m) =", r"\frac{1}{\nu}", r"\sum_{i=1}^{N}", r"\frac{r_i^2}{\sigma_i^2}",
                                r",\qquad \nu = N - M", font_size=36)
        eq_red_chi_sq.move_to(DOWN * 2.9)
        self.beat_seq("In the final form, we divide chi-squared by the number of degrees of freedom, nu, which is the number of data, N, minus the number of model parameters, M.", self.reveal_steps(eq_red_chi_sq, [0, 3, 2, 1, 4]))
        self.beat("This is the *reduced chi-squared* misfit, which in geochronology is called the mean square weighted deviation, or **MSWD**. A value near one means the model fits the data about as well as their uncertainties allow.")

        self.beat("A value much greater than one means the data are over-dispersed: either the model is missing something, or the uncertainties are underestimated. A value much less than one means the data are under-dispersed: the model may be over-fitting the data, or the uncertainties are overestimated. Because it accounts for the number of parameters, reduced chi-squared is also useful for comparing models with different numbers of parameters.")

        # Recap
        eq = MathTex("r", "=", "y", "-", r"\hat y"); eq[0].set_color(C_M2)

        self.recap([("The misfit is the sum of squared residuals",
            "The misfit is the sum of the squared residuals either normalized or not."),
            (["Its minimum gives the best slope", eq],
             "The goal of any inversion is to find the model that minimizes the misfit.")])
        
        # Credits
        self.closing(logo="latex/au-logo-purple-horizontal.svg", year=2027)
        self.finish("MisfitSweep", "Least squares: fitting a line", "Derrick Hasterok")

# Lets `python misfit_sweep.py` render too (the usual way is the `manim` command).
if __name__ == "__main__":
    config.quality = "low_quality"
    MisfitSweep().render()
