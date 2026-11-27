# Manim + Lecture Base Cheat Sheet

Geophysics 3A lecture videos · Nov 19, 2026

## 1. Run and render

Render drafts at low quality, check stills, and render the full video once at the end.

```bash
manim -ql misfit_sweep.py MisfitSweep      # 480p15 draft (fast)
manim -qm misfit_sweep.py MisfitSweep      # 720p30
manim -qh misfit_sweep.py MisfitSweep      # 1080p60 final
manim -ql -s misfit_sweep.py MisfitSweep   # last frame only, as a PNG
python misfit_sweep.py                     # runs the __main__ block at the bottom (low quality)
```

| Flag | Does | Notes |
| --- | --- | --- |
| `-ql` / `-qm` / `-qh` / `-qp` / `-qk` | Quality preset | 480p15 / 720p30 / 1080p60 / 1440p60 / 4K60 |
| `-s` | Save the last frame as a PNG | Pair with `STOP=n` to see the frame after beat n |
| `-p` | Open the result when done |  |
| `--fps 30` | Override the frame rate | 30 is plenty for lectures |
| `-r 1920,1080` | Custom resolution (width,height) |  |
| `-t` | Transparent background | Use with `--format mov` for overlays |
| `--disable_caching` | Re-render every animation | Use if a cached clip looks stale |
| `-n 5,9` | Render only animations 5 to 9 | Good for tuning one section |

Output files (all under `lecture_notes/media/<week>/`, where `<week>` is the folder the scene file sits in, e.g. `source/week_3_inversion/` → `media/week_3_inversion/`; it doesn't matter which directory you run from):

- Videos: `videos/<file>/<resolution>/<Scene>.mp4` (when launched with `python file.py`, they land in `videos/<resolution>/`).
- Stills: `images/<file>/`.
- Narration script and subtitles: `narration/<name>_script.md` and `narration/<name>.srt`, written by `self.finish(name)`.
- Cached audio: `audio_cache/`.

A typical draft loop is `STOP=8 AUDIO=0 manim -ql -s file.py Scene`: build everything up to beat 8, silent, and save the last frame.

## 2. Lecture base (`lecture_base.py`)

A lecture is a `Lecture` subclass whose `script()` builds objects first and then reveals them in beats; each beat pairs one chunk of narration with its animations.

```python
from lecture_base import *            # also gives you manim, numpy as np, colors

class Part3(Lecture):                 # subclass Lecture, not Scene
    AUDIO = None                      # None = follow AUDIO env var; True/False forces it

    def script(self):                 # script(), not construct()
        # 1. BUILD (nothing on screen yet)
        ax = Axes(...); dots = VGroup(...); eq = MathTex(...)

        # 2. NARRATE + REVEAL
        self.beat("First chunk of narration.", FadeIn(ax), FadeIn(eq))
        self.beat_seq("Second chunk, two steps.",
                      [[FadeIn(dots)], [Create(line)]])
        self.caption_off()            # drop the caption for a silent stretch
        self.finish("part3")          # last line: writes the .srt and script.md
```

| Call | What it does |
| --- | --- |
| `self.beat(text, *anims, frac=0.55)` | Plays all `anims` together during the first `frac` of the narration, then pauses for the rest |
| `self.beat_seq(text, [[a, b], [c]], frac=0.8)` | Plays each inner list in turn, splitting `frac` of the narration equally between steps |
| `self.caption_off()` | Removes the current caption |
| `self.beat(text, *self.wipe(keep1))` | `wipe()` returns FadeOuts for everything except the caption and what you pass in `keep` |
| `self.finish(name)` | Writes `media/<week>/narration/<name>_script.md` and `<name>.srt` (phrase-level cues) |
| `fit(mob, maxw=12.6)` | Shrinks a mobject to fit the frame width |
| `chunk(text, max_words=7)` | Preview how a narration string splits into caption phrases |

Controls (environment variables unless noted):

| Setting | Values | Effect |
| --- | --- | --- |
| `CAPTIONS` | `1` (default) / `0` | Phrase captions on or off |
| `STOP` | integer n | Stop after beat n; combine with `-s` for a still |
| `AUDIO` | `1` (default) / `0` | Synthesized narration on or off |
| `AUDIO = True/False` (class attribute) |  | Forces audio for one scene, overriding the env var |
| `VOICE` | e.g. `en-AU-NatashaNeural` | edge-tts voice |
| `WPS` (class attribute) | default 2.6 | Words per second when no audio is used, about 155 wpm |

How a beat is timed:

- Without audio the duration is `words / WPS`, at least 1.4 s. With audio it is the clip length plus 0.35 s.
- Any `run_time=` you pass inside a beat is overridden. Change the duration by changing the narration, `frac`, or `WPS`.
- The caption is split into phrases of up to 7 words and timed by character count. It appears as the beat starts.
- Code that sits between beats as plain `self.play(...)` or `self.wait(...)` runs with no narration and no audio.

Conventions in the base file:

- Colors: `C_DATA` green (observations), `C_M1` blue (intercept), `C_M2` orange (slope), `C_ERR` red (misfit and residuals), background `BG`.
- Fonts: body text uses Helvetica (`SANS`); math uses Fourier, matching the printed notes.
- Keep `lecture_base.py` and `phrase_captions.py` in the same folder as your scene files.

## 3. Animations and timing

Every animation takes `run_time=` in seconds (default 1). Outside a beat, set it per `self.play`; inside a beat, the narration sets it.

```python
self.play(FadeIn(a), FadeIn(b), run_time=0.6)        # together
self.play(FadeIn(a)); self.play(FadeIn(b))           # one after the other
self.play(LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.12), run_time=1.6)
self.play(AnimationGroup(FadeIn(a), Create(b), lag_ratio=0.5))
self.play(a.animate.shift(RIGHT).set_color(C_ERR))   # animate any change to a mobject
self.wait(1.0)                                       # pause
```

| Animation | Use for | Notes |
| --- | --- | --- |
| `FadeIn(m)` / `FadeOut(m)` | Appearing and leaving | `FadeIn(m, shift=UP*0.3)`, `FadeIn(m, scale=0.5)` add motion |
| `Create(m)` | Drawing a line, curve, or axes | For outlines; use `FadeIn` for filled text |
| `Write(m)` | Handwriting-style text | Slow; we prefer `FadeIn` |
| `m.animate.method()` | Move, scale, recolor | `.animate.move_to(p)`, `.scale(0.5)`, `.set_opacity(0.3)` |
| `Transform(a, b)` | Morph a into b | Turns `a` into `b`; `a` stays on screen. Avoid for algebra. |
| `LaggedStart(*anims, lag_ratio=0.1)` | Staggered reveal | Smaller `lag_ratio` means more overlap |
| `Indicate(m)` / `Circumscribe(m)` | Draw attention | `Flash(point)` for a point |
| `ApplyMethod(tracker.set_value, v)` | Drive a `ValueTracker` | Pass `rate_func=linear` for a steady sweep |

Rate functions (`rate_func=`): `smooth` (default, eases in and out), `linear` (constant speed), `rush_into`, `rush_from`, `there_and_back`.

Quick wins when a video feels slow:

- Lower `run_time` (0.4 to 0.6 s is enough for most fades).
- Use `FadeIn` instead of `Write`.
- Group related reveals into one `play`, or one beat, instead of several.
- Cut `self.wait()` calls that follow a narrated beat; its tail already pauses.

## 4. Objects, placement and text

The frame is about 14.2 wide by 8 tall, with (0, 0) at the center; `UP`, `DOWN`, `LEFT`, `RIGHT` are unit vectors.

```python
m.move_to([2, 1, 0])               # absolute position
m.to_edge(UP, buff=0.5)            # against a frame edge
m.next_to(other, DOWN, buff=0.3)   # relative to another object
m.align_to(other, LEFT)            # share an edge
m.shift(RIGHT * 2)                 # relative move
m.scale(0.8)                       # or m.scale_to_fit_width(6)
VGroup(a, b, c).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
m.set_color(C_ERR); m.set_opacity(0.3); m.set_stroke(BG, 6, background=True)
```

| Need | Object | Example |
| --- | --- | --- |
| Math | `MathTex` | `MathTex(r"\hat y_i = \bar y + m\,(x_i-\bar x)", font_size=38)` |
| Text with inline math | `Tex` | `Tex(r"slope $m$", font_size=30)` |
| Plain text (system fonts) | `Text` | `Text("Part 1", font_size=48, weight=BOLD)` |
| Point, circle | `Dot`, `Circle` | `Dot(p, radius=0.08, color=C_DATA)` |
| Lines | `Line`, `DashedLine`, `Arrow`, `DoubleArrow` | `DashedLine(p0, p1, dash_length=0.12)` |
| Brace, box | `Brace`, `SurroundingRectangle` | `SurroundingRectangle(eq, color=C_ERR)` |
| Group | `VGroup` | `VGroup(a, b).arrange(RIGHT)` |

Tips:

- `MathTex` is for math only. For words with a symbol, use `Tex(r"best-fit line, slope $\hat m$")`.
- Always write TeX in raw strings (`r"..."`); otherwise `\f`, `\b`, `\t` are read as escape characters.
- `font_size` is in points: 38 to 44 for display equations, 26 to 30 for labels, 19 to 22 for axis numbers at full size.
- To color part of a formula, split it into pieces (`MathTex(r"\hat y", r"=", r"m x")`) and call `eq[0].set_color(C_M2)`, or use `tex_to_color_map={"m": C_M2}`.
- A label on top of data needs a halo: `label.set_stroke(BG, 6, background=True)`.
- `self.bring_to_front(m)` or `m.set_z_index(5)` changes draw order.

## 5. Axes, plots and live updating

Axes convert data coordinates to screen positions; trackers and `always_redraw` make an object follow a changing value.

```python
ax = Axes(x_range=[0, 10, 2], y_range=[0, 14, 2], x_length=8.2, y_length=5.0,
          axis_config={"include_tip": False, "font_size": 32, "color": GREY_B},
          x_axis_config={"include_numbers": True},
          y_axis_config={"include_numbers": True})

P = ax.c2p(3.0, 7.5)                 # data coords -> screen point  (point to coords: p2c)
dot  = Dot(ax.c2p(a, b), radius=0.08, color=C_DATA)
curve = ax.plot(lambda t: t**2, x_range=[0, 3], color=C_ERR)
seg  = Line(ax.c2p(x1, y1), ax.c2p(x1, y2), color=C_ERR)    # residual

m_t = ValueTracker(1.0)              # a number you can animate
line = always_redraw(lambda: Line(ax.c2p(0, 0), ax.c2p(10, m_t.get_value() * 10)))
self.play(m_t.animate.set_value(2.0), run_time=2, rate_func=linear)   # line follows
```

| Pattern | Use for |
| --- | --- |
| `ValueTracker` + `always_redraw` | A line, label, or residual set that depends on a parameter |
| `ApplyMethod(t.set_value, v, run_time=2, rate_func=linear)` | A tracker change you want to combine in one `play` with other animations |
| `ax.get_area(curve, x_range=[a, b])` | Shaded region under a curve |
| `ax.plot_line_graph(xs, ys)` | Polyline through data |
| `ax.get_vertical_line(point)` | Drop line to the x-axis (pass \`line\_func=DashedLine\` for dashes) |

Hints that matter:

- When axes do not include zero, they cross at the range minimum. Use `c2p` for everything so positions stay correct.
- Scaling or moving a group that contains axes does not change `always_redraw` formulas; they read the new positions every frame, so they follow automatically. Sizes you hard-code (a radius of 0.075) do not scale; multiply by the ratio of the current axis length to the original.
- A line that must stay inside the plot needs its data limits checked in code; the misfit scene uses an `assert` for this.
- An object created with `always_redraw` still has to be added with `FadeIn` or `self.add`.

## 6. Equations and derivations

Split an equation into parts so each piece can be colored, moved, or acted on separately. Parts are indexed in the order you pass the strings.

```python
eq1 = MathTex(r"y", r"=", r"m", r"x", r"+", r"b")        # eq1[0] is y, eq1[5] is b
eq1[2].set_color(C_M2)                                    # color one piece
eq1 = MathTex(r"d_i = m_1 + m_2 x_i", tex_to_color_map={"m_1": C_M1, "m_2": C_M2})
```

### Rearranging: slide the pieces

Write the final form as a second equation and use it as a map: each piece of the first slides to its place in the second. Nothing dissolves, so students can follow every term.

```python
eq1 = MathTex(r"y", r"=", r"m", r"x", r"+", r"b").move_to(UP)
eq2 = MathTex(r"y", r"-", r"b", r"=", r"m", r"x").move_to(UP)   # target layout
self.play(FadeIn(eq1))
self.play(
    eq1[0].animate.move_to(eq2[0]),      # y stays left
    eq1[5].animate.move_to(eq2[2]),      # b crosses the equals sign
    eq1[1].animate.move_to(eq2[3]),      # =
    eq1[2].animate.move_to(eq2[4]),      # m
    eq1[3].animate.move_to(eq2[5]),      # x
    FadeOut(eq1[4]),                     # the + disappears ...
    FadeIn(eq2[1]),                      # ... and a - appears
    run_time=1.0)
```

### Same operation on both sides

```python
op_l = MathTex(r"-\,b", color=C_M1).next_to(eq1[3], DOWN)    # under the left side
op_r = MathTex(r"-\,b", color=C_M1).next_to(eq1[5], DOWN)    # under the right side
self.play(FadeIn(op_l), FadeIn(op_r))
self.play(Create(Cross(VGroup(eq1[4], eq1[5], op_r), stroke_color=C_ERR)))
```

### Arrows between steps

```python
Arrow(eq1.get_bottom(), eq2.get_top(), buff=0.15, color=GREY_B)     # step to the next line
CurvedArrow(eq1[5].get_top(), eq2[2].get_top(), angle=-PI/2)        # "b moves across"
step = Arrow(eq1.get_bottom(), eq2.get_top(), buff=0.15, color=GREY_B)
note = Tex(r"subtract $b$", font_size=26).next_to(step, RIGHT)
```

Practical notes:

- `Transform`/`ReplacementTransform` dissolves one equation into the other and loses the story; we avoid them for algebra.
- Moving a piece with `move_to` centers it on the target piece, so give both versions the same font size.
- If the indices look wrong, run `for i, p in enumerate(eq): print(i, p.tex_string)`.
- Line up multi-line derivations with `eq2.next_to(eq1, DOWN, aligned_edge=LEFT)` or `eq2.align_to(eq1[1], LEFT)` so the equals signs line up.

## 7. Figures and images

```python
img = ImageMobject("figures/gravity_map.png")   # path relative to where you run manim
img.set_height(4).to_edge(LEFT, buff=0.6)
self.play(FadeIn(img))

fig = SVGMobject("figures/schematic.svg", height=4)   # vector, parts can be animated
self.play(FadeIn(fig)); self.play(fig[3].animate.set_color(C_ERR))
```

| Source | How | Notes |
| --- | --- | --- |
| PNG / JPG | `ImageMobject` | Save at least 2x the on-screen pixels; `set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])` keeps gridded data crisp |
| SVG | `SVGMobject` | Convert text to paths first; recolor with `.set_color` |
| PDF | Convert to SVG, then `SVGMobject` | `pdftocairo -svg fig.pdf fig.svg` or `dvisvgm --pdf fig.pdf` |
| matplotlib | Save SVG or PNG | `mpl.rcParams["svg.fonttype"] = "path"`; `savefig(..., transparent=True)`; use our color hex codes |
| TikZ | `Tex` with a `TexTemplate` that loads `tikz`, or compile to PDF and convert to SVG | Convert complex diagrams; keep `Tex` for simple ones |

- Draw order follows the order added; fix it with `self.bring_to_front(fig)` or `fig.set_z_index(2)`.
- Highlight a region of a figure with `SurroundingRectangle(fig, color=C_UNC)` or a semi-transparent `Rectangle` on top.
- `ImageMobject` cannot be cropped inside Manim; crop the file beforehand.

## 8. Narration audio

With audio on, each beat is synthesized once, cached by voice and text, and added to the video at the start of the beat; the beat lasts as long as the clip plus 0.35 s.

```bash
pip install edge-tts
edge-tts --list-voices | grep en-AU          # find voices
VOICE=en-AU-NatashaNeural manim -qm part3.py Part3
AUDIO=0 manim -ql part3.py Part3             # silent draft, word-count timing
rm -r audio_cache                            # force every beat to be re-synthesized
```

| Task | How |
| --- | --- |
| Silent draft | `AUDIO=0`, or `AUDIO = False` in the class |
| Hear only the first beats | `STOP=3 manim -ql part3.py Part3` |
| Change the voice | `VOICE=...` (edge-tts), or `VOICE_ID` in the ElevenLabs version of `speak()` |
| Change the speed | `rate="-5%"` or `"+10%"` in `edge_tts.Communicate(...)` |
| Switch to ElevenLabs | Replace only the body of `speak(text)`; it returns `(mp3_path, duration_seconds)` |

Workflow:

1. Write and time the video silently (`AUDIO=0`) until the pictures and wording are final.
2. Listen to two or three beats with `STOP`.
3. Render once with audio. Editing a beat's text re-synthesizes only that beat, because the cache key is the voice plus the text.

Notes:

- edge-tts uses an unofficial Microsoft interface; use it for testing, and a licensed voice service for the released course videos.
- If a symbol is mispronounced, respell it in the narration string ("d sub i", "x bar"); the caption shows the same wording.
- Narration only plays inside `beat`/`beat_seq`. Plain `self.play` stretches are silent.

## 9. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `AttributeError: ... has no attribute 'beat'` | Class inherits `Scene` | `class X(Lecture)` with `from lecture_base import *` |
| `ModuleNotFoundError: lecture_base` (or `phrase_captions`) | Files not in the folder you run from | Put both next to the scene file, or run from their folder |
| Whole script plays, then the drawing | Beats have no animations; the `self.play` calls come after | Pass the animations into the beat that narrates them |
| `Beats and captions misbehave, or the .srt is empty` | Code is in `construct()` | Rename to `script()` |
| `latex error converting to dvi` | A missing LaTeX package or a TeX typo | Open the log named in the error (`media/Tex/*.log`); install the package (for example `fourier`) or fix the TeX |
| TeX string looks garbled | Backslashes read as escapes | Use raw strings: `r"\hat y"` |
| `python file.py` makes no video | No `__main__` block | Add `config.quality="low_quality"; Scene().render()` at the bottom |
| Old animation shows after an edit | Cached partial movie | `--disable_caching` |
| Two renders at once crash | They share the cache folder | Render one at a time |
| No `.srt` or script file | `finish()` never called | Add `self.finish("name")` as the last line of `script()` |
| Caption overlaps the x label | Axes too low in the frame | Move axes up (`move_to(UP*0.1)`) or reduce caption `buff` |
| Labels unreadable over data | No halo | `label.set_stroke(BG, 6, background=True)` |
| Marker sizes wrong after scaling | Hard-coded radii | Multiply by axis length ratio (`fac()` in `misfit_sweep.py`) |
| No audio | Network blocked, or ffmpeg missing | edge-tts needs internet; check `ffprobe -version` |

When something looks wrong, render a still first (`STOP=n manim -ql -s file.py Scene`), look at the PNG, and fix it before rendering video.
