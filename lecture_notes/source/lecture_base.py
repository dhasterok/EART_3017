"""
Shared style + narration helper for the Geophysics 3A lecture videos.

Color conventions (keep these constant across the whole course so students
learn to read them):
    green  = observations / data      d
    blue   = first model parameter    m1 (intercept)
    orange = second model parameter   m2 (slope)
    red    = misfit / residuals       e, E

Narration
---------
Every `beat()` call pairs one chunk of narration with the animations that
accompany it.  Without a voice engine the beat lasts as long as the text takes
to speak (WPS words per second) and the text is shown as a caption.  Every
beat is also logged so that `finish()` can write
    media/<week>/narration/<name>_script.md   (the narration, with timestamps)
    media/<week>/narration/<name>.srt         (captions / subtitle track)

Layout
------
    lecture_notes/source/              this file and the other shared modules
    lecture_notes/source/week_N_*/     the scene scripts for each week
    lecture_notes/media/week_N_*/      everything they produce: manim output,
                                       audio_cache/, narration/

The week is taken from the folder of the scene file being rendered, so output
goes to the right place whichever directory you run manim from.

To switch to synthesized audio later, only `beat_seq` has to change: replace
the estimated duration with the duration reported by the voiceover service
(e.g. manim-voiceover's `tracker.duration`) and the animations stretch to fit.
"""
import os
import pathlib
import sys
import textwrap

import numpy as np
from manim import *
from phrase_captions import PhraseCaption, parse_markup
from lecture_frames import opening, recap, closing, clear_all
from reveal import reveal, reveal_steps          # with the other imports
from gp3a_colors import P, heat_image            # GP3A palette (PALETTE=kingfisher|roller|iceland|wheatfield)

BG = P.bg                                        # GP3A palette: near-black #0F0F0F
config.background_color = BG

# ---------------------------------------------------------------- paths
SOURCE = pathlib.Path(__file__).resolve().parent     # lecture_notes/source
NOTES = SOURCE.parent                                # lecture_notes
REPO = NOTES.parent                                  # repo root


def _week():
    """Name of the week folder holding the scene file being rendered
    (found on the command line: `manim .../week_3_inversion/x.py` or
    `python .../week_3_inversion/x.py`); "misc" if there isn't one."""
    for arg in sys.argv:
        if arg.endswith(".py"):
            p = pathlib.Path(arg).resolve()
            if p.parent.parent == SOURCE:
                return p.parent.name
    return "misc"


WEEK = _week()
MEDIA = NOTES / "media" / WEEK                       # all output for this week
if config.media_dir == "./media":                              # leave an explicit --media_dir alone
    config.media_dir = str(MEDIA)

# ---------------------------------------------------------------- fonts
# Match the course notes (notes.sty): Fourier/Utopia math, Helvetica sans.
# Body text in Tex() is set in sans (easier to read on screen); math stays in
# Fourier so the symbols look the same as in the printed notes.
SANS = "Helvetica"

TEMPLATE = TexTemplate(
    preamble=r"""
\usepackage[T1]{fontenc}
\usepackage{fourier}
\usepackage[scaled=0.875]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath,amssymb,bm}
\usepackage{mathtools}
"""
)
config.tex_template = TEMPLATE

# Pango-rendered text (Text, MarkupText, Paragraph): titles, captions, etc.
Text.set_default(font=SANS)
MarkupText.set_default(font=SANS)
Paragraph.set_default(font=SANS)
# GP3A palette: default text/equation color is P.text (#D3D3D3), not pure white
for _cls in (Text, MarkupText, Paragraph, Tex, MathTex):
    _cls.set_default(color=P.text)

# ---- font sizes -------------------------------------------------------------
# Use these instead of point sizes, e.g. MathTex("x", font_size=FS_SMALL).
# Everything is set from two numbers: change FS_NORMAL or FS_STEP to rescale all.
FS_NORMAL = 32
FS_STEP = 4
FS_TINY = FS_NORMAL - 2 * FS_STEP      # 24
FS_SMALL = FS_NORMAL - FS_STEP         # 28
FS_LARGE = FS_NORMAL + FS_STEP         # 36
FS_HUGE = FS_NORMAL + 2 * FS_STEP      # 40

# ---- line weights -------------------------------------------------------------
# Use these instead of numbers, e.g. Line(a, b, stroke_width=LW_LIGHT).
# Each weight is LW_RATIO times the next lighter one: we judge differences in
# weight by ratio, not by difference, so equal ratios look like equal steps.
# Change LW_REGULAR or LW_RATIO to rescale all.
LW_REGULAR = 4
LW_RATIO = 1.7
LW_HAIRLINE = LW_REGULAR / LW_RATIO ** 2   # 1.4
LW_LIGHT = LW_REGULAR / LW_RATIO           # 2.4
LW_HEAVY = LW_REGULAR * LW_RATIO           # 6.8
LW_VHEAVY = LW_REGULAR * LW_RATIO ** 2     # 11.6

C_DATA = "#5fd38d"
C_M1 = "#5aa9ff"
C_M2 = "#ffa94d"
C_ERR = "#ff6b6b"

CAPTIONS = os.environ.get("CAPTIONS", "1") == "1"
STOP = int(os.environ.get("STOP", "9999"))      # stop after beat n (for stills)
# ONLY=potential,gravity  renders just those sections (see Lecture.section); the
# others still run, so everything is in place, but nothing of them is written.
ONLY = {s.strip() for s in os.environ.get("ONLY", "").split(",") if s.strip()}

# ---------------------------------------------------------------- data set
X = np.array([1, 2, 3, 4, 5], float)
D = np.array([1.2, 1.9, 3.4, 3.8, 5.3])
N = len(X)
G = np.column_stack([np.ones(N), X])
GTG = G.T @ G
GTd = G.T @ D
M = np.linalg.solve(GTG, GTd)
RES = D - G @ M
Sx, Sxx, Sd, Sxd = X.sum(), (X ** 2).sum(), D.sum(), (X * D).sum()
DET = N * Sxx - Sx ** 2

# numbers quoted in the narration are checked here, so text and math can't drift
assert abs(M[0] - 0.09) < 0.005 and abs(M[1] - 1.01) < 0.005
assert abs(Sd - 15.6) < 1e-9 and abs(Sxd - 56.9) < 1e-9 and abs(DET - 50) < 1e-9
assert abs(RES.sum()) < 1e-9 and abs((X * RES).sum()) < 1e-9

CMAP = {"m_1": C_M1, "m_2": C_M2, "d_i": C_DATA, "e_i": C_ERR, "E": C_ERR}


def fit(mob, maxw=12.6):
    """Shrink a mobject so it fits inside the frame."""
    if mob.width > maxw:
        mob.scale_to_fit_width(maxw)
    return mob


def E(*parts, size=FS_NORMAL, colors=None):
    """MathTex from several strings; `colors` maps piece index -> color."""
    m = MathTex(*parts, font_size=size)
    for i, c in (colors or {}).items():
        m[i].set_color(c)
    return m


def clear(scene, *keep, t=0.8):
    """Fade out everything on screen except the caption and `keep`."""
    anims = scene.wipe(*keep)
    if anims:
        scene.play(*anims, run_time=t)
        scene._t += t


def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


class _Stop(Exception):
    pass


class Lecture(Scene):
    WPS = 2.6          # speaking rate, words per second (~155 wpm)
    AUDIO = None       # None = follow the AUDIO env var; True/False forces it
                       # for one scene (set as a class attribute in the subclass)
    CAPTION_H = 1.0    # height of the caption strip below the content area

    # title card, recap and end card (see lecture_frames.py)
    opening = opening
    recap = recap
    closing = closing
    clear_all = clear_all    # fade out everything, caption off

    reveal = staticmethod(reveal)                # self.reveal(eq, order=[...])
    reveal_steps = staticmethod(reveal_steps)    # self.beat_seq(text, self.reveal_steps(eq, ...))


    def setup(self):
        # Reserve a caption strip by widening the camera's view downward.  The
        # layout frame (config.frame_height = 8, used by to_edge, fit, etc.)
        # is untouched, so everything in y in [-4, 4] stays clear of the
        # captions; the whole picture just renders ~10% smaller.
        if CAPTIONS and self.CAPTION_H > 0:
            h = config.frame_height + self.CAPTION_H
            self.camera.frame_height = h
            self.camera.frame_width = h * config.frame_width / config.frame_height
            self.camera.frame_center = DOWN * self.CAPTION_H / 2
        self.cues = []
        self.srt_cues = []         # phrase-level cues for the .srt
        self._cap = None
        self._n = 0
        self._t = 0.0
        self._voiced = False       # True once a beat has used synthesized audio

    # ----------------------------------------------------------- sections
    def section(self, name, fn, *args, **kw):
        """Run one section of the video:  self.section("potential", self.potential).

        With ONLY=name[,name...] set, the other sections are still run (so every
        object they leave behind exists and is in place), but none of their
        animations are written, and narration is silent while ONLY is set
        (skipped time would put any audio out of step with the picture).  The
        captions file from such a partial render is a preview only."""
        skip = bool(ONLY) and name not in ONLY
        print(f"SECTION {name}" + ("  (skipped)" if skip else ""))
        self.next_section(name, skip_animations=skip)
        return fn(*args, **kw)

    def step(self, *anims, t=0.8):
        """Play animations between beats (no narration), keeping the caption
        clock in step."""
        self.play(*anims, run_time=t)
        self._t += t

    # subclasses implement script()
    def construct(self):
        try:
            self.script()
        except _Stop:
            pass

    # ------------------------------------------------------------ captions
    def _caption(self, text):
        mob = Text(textwrap.fill(text, 96), font_size=21, color=P.dim,
                   line_spacing=0.9)
        if self.CAPTION_H > 0:
            # centre in the reserved strip, below the layout frame
            mob.move_to(DOWN * (config.frame_height + self.CAPTION_H) / 2)
            if mob.height > self.CAPTION_H - 0.1:
                mob.scale_to_fit_height(self.CAPTION_H - 0.1)
        else:
            mob.to_edge(DOWN, buff=0.18)    # old behaviour: overlay the content
        return mob

    CAPTION_COLORS = {}  # extra names for {name|words} caption markup

    def caption_colors(self):
        """Names usable in {name|words} caption markup: every C_* constant in
        this file and in the scene's own module (so a scene's C_PRED etc. work
        too), plus anything in CAPTION_COLORS."""
        names = {}
        for mod in (sys.modules[__name__], sys.modules[type(self).__module__]):
            names.update({k: v for k, v in vars(mod).items()
                          if k.startswith("C_") and isinstance(v, str)})
        names.update(self.CAPTION_COLORS)
        return names

    # --------------------------------------------------------------- beats
    def beat(self, text, *anims, frac=0.55):
        """One narration chunk with its animations (played together).

        Parameters
        ----------
        text :
        *anims :
        frac : 
        """
        self.beat_seq(text, [list(anims)] if anims else [], frac=frac)

    def beat_seq(self, text, steps, frac=0.8):
        """One narration chunk; `steps` is a list of animation lists played
        one after another inside the time the narration takes.
        
        Parameters
        ----------
        text : 
        steps :
        frac : 
        """
        self._n += 1
        print(f"BEAT {self._n}: {text[:60]}")

        if self._n > STOP:
            raise _Stop
        colors = self.caption_colors()
        plain, _ = parse_markup(text, colors)   # markup stripped: spoken + logged
        use_audio = (AUDIO if self.AUDIO is None else self.AUDIO) and not ONLY
        if use_audio:
            path, adur = speak(plain)
            self._voiced = True
            dur = adur + 0.35               # breathing room between beats
            self.add_sound(path)            # starts at the current scene time
        else:
            dur = max(len(plain.split()) / self.WPS, 1.4)   # silent preview as before

        if CAPTIONS:
            # one phrase at a time (see phrase_captions.py), centred in the strip
            mid = (DOWN * (config.frame_height + self.CAPTION_H) / 2
                   if self.CAPTION_H > 0 else None)
            new = PhraseCaption(text, dur, center=mid, colors=colors, color=P.text)
            if self._cap is not None:
                self.remove(self._cap)
            self.add(new)
            self._cap = new
            self.srt_cues.extend(new.cues(self._t, dur))
        self.cues.append((self._t, self._t + dur, plain))
        # a bare animation counts as a one-animation step: [[A], B] == [[A], [B]]
        # GP3A: a step may be (animations, weight) to get a longer or shorter share of the
        #       narration time; (None, weight) is a pause (a hold with nothing moving).
        wts = []
        norm = []
        for s in steps:
            w = 1.0
            if isinstance(s, tuple) and len(s) == 2 and isinstance(s[1], (int, float)) \
                    and (s[0] is None or isinstance(s[0], (list, tuple, Animation))):
                s, w = s
            if s is None:
                norm.append([]); wts.append(w); continue
            s = list(s) if isinstance(s, (list, tuple)) else [s]
            norm.append(s); wts.append(w)
        steps = norm
        if any(steps) or any(w for w in wts):
            tot = sum(wts)
            for s, w in zip(steps, wts):
                each = dur * frac * w / tot
                if s:
                    self.play(*s, run_time=each)
                else:
                    self.wait(each)
            self.wait(dur * (1 - frac))
        else:
            self.wait(dur)
        self._t += dur

    @staticmethod
    def reveal_steps(mob, order, rest="last", anim=FadeIn):
        """Steps for beat_seq that reveal the pieces of `mob` (e.g. a MathTex
        built from several strings) in the given order.

            order = [5, 6, 4, [0, 1, 3], 2]   one step per entry; a list entry
                                              reveals those pieces together
            rest  = "last" | "first" | None   where pieces missing from `order`
                                              go (None: never shown)
        
        Parameters
        ----------
        order :
        rest :
        anim :

        Returns
        -------
        """
        groups = [[i] if isinstance(i, int) else list(i) for i in order]
        used = {i for g in groups for i in g}
        bad = sorted(i for i in used if not 0 <= i < len(mob))
        if bad:
            raise IndexError(f"reveal_steps: pieces {bad} don't exist; this "
                             f"mobject has pieces 0..{len(mob) - 1}")
        left = [i for i in range(len(mob)) if i not in used]
        if left and rest == "last":
            groups[-1] += left
        elif left and rest == "first":
            groups.insert(0, left)
        return [[anim(mob[i]) for i in g] for g in groups]

    def voice_credit(self):
        """Name of the text-to-speech service actually used for this scene's
        narration, or None if it was rendered silent (for the closing credits)."""
        return TTS_NAMES.get(TTS, TTS) if self._voiced else None

    def caption_off(self):
        """Remove the caption (use after the last narrated beat of a silent section)."""
        if self._cap is not None:
            self.remove(self._cap)
            self._cap = None

    def wipe(self, *keep):
        """FadeOut animations for everything on stage except the caption
        (and anything passed in `keep`)."""
        return [FadeOut(m) for m in self.mobjects
                if m is not self._cap and m not in keep]

    # -------------------------------------------------------------- output
    def finish(self, name, title=None, author=None):
        """Write the narration script and .srt for this scene to media/<week>/narration/.
        
        Parameters
        ----------
        name:
        title:
        author:
        """
        self.wait(1.0)
        out = MEDIA / "narration"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f"{name}_script.md", "w") as f:
            f.write(f"# {title or name}: narration script\n\n")
            if author:
                f.write(f"*{author}*\n\n")
            for a, b, text in self.cues:
                f.write(f"**[{int(a // 60)}:{a % 60:04.1f}]** {text}\n\n")
        with open(out / f"{name}.srt", "w") as f:
            for i, (a, b, text) in enumerate(self.srt_cues or self.cues, 1):
                f.write(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n"
                        f"{textwrap.fill(text, 60)}\n\n")
        print(f"FINISHED {name}: {self._t:.1f} s of narration, "
              f"{len(self.cues)} beats")

#============================
# Text-to-speech.  Pick the service with the TTS environment variable (or by
# editing the default below):
#
#   TTS=edge         Microsoft Edge voices via edge-tts: free, no key needed
#   TTS=elevenlabs   ElevenLabs: needs an API key and a voice ID (e.g. your clone)
#
#   VOICE            the voice to use; defaults depend on the service
#   AUDIO=0          no audio at all: timing estimated from word count,
#                    narration shown as captions only
#
# Audio files are cached in media/<week>/audio_cache/ by service + voice + text, so only
# beats whose text has changed are synthesized again (and cost credits).
#============================
import asyncio, subprocess, pathlib, hashlib

TTS = os.environ.get("TTS", "edge").lower()
TTS_NAMES = {"edge": "Microsoft Edge text-to-speech", "elevenlabs": "ElevenLabs"}   # for the credits

if TTS == "elevenlabs":
    VOICE   = os.environ.get("VOICE", os.environ.get("ELEVEN_VOICE_ID", ""))  # an ElevenLabs voice ID
    API_KEY = os.environ.get("ELEVEN_API_KEY", "")
    MODEL   = os.environ.get("ELEVEN_MODEL", "eleven_multilingual_v2")      # check docs for the current model
elif TTS == "edge":
    VOICE   = os.environ.get("VOICE", "en-AU-WilliamNeural")   # try en-US-AndrewNeural, en-AU-NatashaNeural, en-US-AriaNeural
    API_KEY = None                                              # not needed
else:
    raise ValueError(f"TTS={TTS!r}: use 'edge' or 'elevenlabs'")

AUDIO = os.environ.get("AUDIO", "1") != "0"
if AUDIO and TTS == "elevenlabs" and not (VOICE and API_KEY):
    print("WARNING: TTS=elevenlabs needs ELEVEN_API_KEY and VOICE (or ELEVEN_VOICE_ID); "
          "rendering without audio.")
    AUDIO = False


def _duration(f):
    return float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(f)]))


def speak(text):
    """Return (mp3_path, duration_s) for one beat of narration.
    
    Parameters
    ----------
    text: 
        text to be converted to speech audio
    """
    d = MEDIA / "audio_cache"; d.mkdir(parents=True, exist_ok=True)
    f = d / (hashlib.sha1(f"{TTS}|{VOICE}|{text}".encode()).hexdigest()[:16] + ".mp3")
    if not f.exists():
        if TTS == "elevenlabs":
            import requests
            r = requests.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE}",
                headers={"xi-api-key": API_KEY},
                json={"text": text, "model_id": MODEL,
                      "voice_settings": {"stability": 0.5, "similarity_boost": 0.8}},
                timeout=120)
            r.raise_for_status()
            f.write_bytes(r.content)
        else:
            import edge_tts
            asyncio.run(edge_tts.Communicate(text, VOICE, rate="+0%").save(str(f)))
    return str(f), _duration(f)
