"""
Manim how-to demos for the lecture videos.  Render one scene at a time:

    manim -ql manim_howto.py TimingDemo      # -ql = fast low-quality preview
    manim -qm manim_howto.py RearrangeDemo   # -qm = 720p30, what the lectures use

Three ideas:
  1. TIMING      every animation takes `run_time` seconds; you control it.
  2. FADE        FadeIn / LaggedStart instead of Write (which draws, then fills).
  3. REARRANGE   keep the SAME mobjects on screen and slide them, annotate
                 both sides, cross out cancelled terms, use arrows.
                 (ReplacementTransform / Transform morph one thing into another,
                 which is the "dissolve" look.  Avoid them for algebra.)
"""
from manim import *

config.background_color = "#15171c"
YEL = YELLOW


# --------------------------------------------------------------------------
class TimingDemo(Scene):
    def construct(self):
        eq = MathTex("d", "=", "m_1", "+", "m_2", "x").scale(1.4)

        # (a) Write: draws strokes then fills.  Its default run_time grows with
        #     the number of strokes, which is why long equations feel slow.
        #     Pass run_time to override it.
        self.play(Write(eq, run_time=0.6))
        self.wait(0.5)

        # (b) several animations inside ONE self.play() run at the same time and
        #     share run_time.
        self.play(eq[2].animate.set_color(BLUE), eq[4].animate.set_color(ORANGE),
                  run_time=0.4)

        # (c) LaggedStart: run_time is the TOTAL.  lag_ratio is how much each
        #     start is delayed relative to the previous one
        #     (0 = all together, 1 = strictly one after another).
        extra = VGroup(*[MathTex(f"d_{i}").scale(0.9) for i in range(1, 5)])
        extra.arrange(RIGHT, buff=0.8).next_to(eq, DOWN, buff=1)
        self.play(LaggedStart(*[FadeIn(e) for e in extra], lag_ratio=0.25),
                  run_time=1.0)

        # (d) rate_func changes the easing: smooth (default), linear, there_and_back...
        self.play(extra.animate.shift(UP * 0.5), run_time=0.7, rate_func=linear)

        # (e) self.wait(t) just holds the picture for t seconds.
        self.wait(1)


# --------------------------------------------------------------------------
class FadeDemo(Scene):
    def construct(self):
        eq = MathTex("d", "=", "m_1", "+", "m_2", "x").scale(1.4)
        eq[0].set_color(GREEN); eq[2].set_color(BLUE); eq[4].set_color(ORANGE)

        # Whole equation at once, with a slight upward drift:
        self.play(FadeIn(eq, shift=UP * 0.2), run_time=0.6)
        self.wait(0.5)
        self.play(FadeOut(eq), run_time=0.4)

        # Term by term (each string you pass to MathTex is its own submobject,
        # eq[0], eq[1], ...).  This is the "build it as I speak" look:
        self.play(LaggedStart(*[FadeIn(part, shift=RIGHT * 0.15) for part in eq],
                              lag_ratio=0.35), run_time=1.5)
        self.wait(0.5)

        # Reveal only SOME parts in step with the narration:
        eq2 = MathTex("e", "=", "d", "-", "m_1", "-", "m_2", "x").scale(1.4)
        eq2.shift(DOWN * 1.5)
        self.play(FadeIn(eq2[0:3]), run_time=0.5)    # "the residual is the data..."
        self.play(FadeIn(eq2[3:]), run_time=0.5)     # "...minus the prediction"
        self.wait(1)


# --------------------------------------------------------------------------
class RearrangeDemo(Scene):
    """Solve  d = m1 + m2 x  for m2, doing the same thing to both sides."""
    def construct(self):
        # The trick: build the equation you are GOING TO and use it only as a
        # map of where each existing piece should slide to.
        eq1 = MathTex("d", "=", "m_1", "+", "m_2 x").scale(1.5)
        eq1[2].set_color(BLUE)
        self.play(FadeIn(eq1), run_time=0.6)
        self.wait(0.5)

        # Step 1: subtract m1 from both sides ---------------------------------
        eq2 = MathTex("d", "-m_1", "=", "m_1", "+", "m_2 x", "-m_1").scale(1.5)
        eq2[1].set_color(YEL); eq2[6].set_color(YEL); eq2[3].set_color(BLUE)
        label = Tex("subtract $m_1$ from both sides", color=YEL, font_size=34)
        label.to_edge(UP, buff=0.8)

        # existing pieces SLIDE (move_to) -- nothing dissolves -- and the new
        # yellow pieces fade in at both ends:
        self.play(eq1[0].animate.move_to(eq2[0]),
                  eq1[1].animate.move_to(eq2[2]),
                  eq1[2].animate.move_to(eq2[3]),
                  eq1[3].animate.move_to(eq2[4]),
                  eq1[4].animate.move_to(eq2[5]),
                  FadeIn(label), run_time=0.7)
        self.play(FadeIn(eq2[1], shift=LEFT * 0.2), FadeIn(eq2[6], shift=LEFT * 0.2),
                  run_time=0.6)
        self.wait(0.5)

        # cross out the pair that cancels, then remove them
        cross = VGroup(Cross(eq1[2], stroke_color=RED, stroke_width=5),
                       Cross(eq2[6], stroke_color=RED, stroke_width=5))
        self.play(Create(cross), run_time=0.5)
        eq3 = MathTex("d", "-m_1", "=", "m_2 x").scale(1.5)
        eq3[1].set_color(YEL)
        self.play(FadeOut(cross), FadeOut(eq1[2], eq1[3], eq2[6]),
                  eq1[0].animate.move_to(eq3[0]),
                  eq2[1].animate.move_to(eq3[1]),
                  eq1[1].animate.move_to(eq3[2]),
                  eq1[4].animate.move_to(eq3[3]),
                  run_time=0.8)
        self.wait(0.5)

        # Step 2: divide both sides by x --------------------------------------
        # Re-use pieces: eq1[0] 'd', eq2[1] '-m_1', eq1[1] '=', eq1[4] 'm_2 x'
        L = VGroup(eq1[0], eq2[1])            # the left side as one group
        R = eq1[4]
        bar_L = Line(LEFT, RIGHT, stroke_width=3)
        eq4 = MathTex(r"\frac{d - m_1}{x}", "=", "m_2").scale(1.5)
        label2 = Tex("divide both sides by $x$", color=YEL, font_size=34)
        label2.to_edge(UP, buff=0.8)
        # show the operation under each side, then the result
        opL = MathTex(r"\div\, x", color=YEL).scale(1.2).next_to(L, DOWN, buff=0.5)
        opR = MathTex(r"\div\, x", color=YEL).scale(1.2).next_to(R, DOWN, buff=0.5)
        self.play(FadeOut(label), FadeIn(label2), run_time=0.4)
        self.play(FadeIn(opL, shift=UP * 0.2), FadeIn(opR, shift=UP * 0.2), run_time=0.6)
        self.wait(0.5)
        self.play(FadeOut(L, eq1[1], R, opL, opR), FadeIn(eq4), run_time=0.7)
        self.wait(1)


# --------------------------------------------------------------------------
class ArrowDemo(Scene):
    """Move a term across the equals sign, with a curved arrow and a sign flip."""
    def construct(self):
        eq1 = MathTex("m_1", "+", "m_2 x", "=", "d").scale(1.5)
        eq1[0].set_color(BLUE)
        eq2 = MathTex("m_2 x", "=", "d", "-", "m_1").scale(1.5)
        eq2[4].set_color(BLUE); eq2[3].set_color(YEL)
        self.play(FadeIn(eq1), run_time=0.6)
        self.wait(0.4)

        # CurvedArrow(start, end, angle=...): negative angle bends upward here
        arrow = CurvedArrow(eq1[0].get_top() + UP * 0.1, eq2[4].get_top() + UP * 0.1,
                            angle=-TAU / 4, color=YEL)
        note = Tex("move across the equals sign, flip the sign", color=YEL,
                   font_size=32).next_to(arrow, UP, buff=0.2)
        self.play(Create(arrow), FadeIn(note), run_time=3.0)

        self.play(eq1[2].animate.move_to(eq2[0]),
                  eq1[3].animate.move_to(eq2[1]),
                  eq1[4].animate.move_to(eq2[2]),
                  eq1[0].animate.move_to(eq2[4]),
                  FadeOut(eq1[1]),
                  FadeIn(eq2[3]),               # the new minus sign
                  run_time=1.0)
        self.play(FadeOut(arrow), FadeOut(note), run_time=0.6)
        self.wait(1)
