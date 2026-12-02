#!/usr/bin/env python3
"""
Batch-narrate text scripts in your own cloned voice with Chatterbox (local).

Setup (Apple Silicon, Python 3.11):
    conda create -yn chatterbox python=3.11 && conda activate chatterbox
    pip install chatterbox-tts

Usage:
    python narrate.py --ref my_voice.wav --in scripts/ --out audio/
    python narrate.py --ref my_voice.wav --in lecture1.txt --out audio/

Each .txt file becomes a .wav with the same name.
"""
import argparse
import re
from pathlib import Path

import torch
import torchaudio as ta

# ---- device selection -------------------------------------------------------
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

# Chatterbox checkpoints were saved on CUDA; remap tensors to the local device
# when loading, otherwise torch.load fails on MPS/CPU.
_orig_load = torch.load


def _load_mapped(*args, **kwargs):
    kwargs.setdefault("map_location", torch.device(DEVICE))
    return _orig_load(*args, **kwargs)


torch.load = _load_mapped

from chatterbox.tts import ChatterboxTTS  # noqa: E402  (import after the patch)

# ---- optional pronunciation fixes ------------------------------------------
# Respell jargon the model mispronounces. Extend as you discover problems.
RESPELL = {
    "Bouguer": "Boo-gay",
    "magnetotelluric": "mag-net-oh-tell-yoor-ic",
    "geotherm": "gee-oh-therm",
}


def apply_respelling(text: str) -> str:
    for word, repl in RESPELL.items():
        text = re.sub(rf"\b{re.escape(word)}\b", repl, text)
    return text


def chunk_text(text: str, max_chars: int = 250) -> list[str]:
    """Split into sentence-based chunks; long generations drift, short ones don't."""
    text = re.sub(r"\s+", " ", text.strip())
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) + 1 > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="reference WAV of your voice (10-30 s)")
    ap.add_argument("--in", dest="inp", required=True, help=".txt file or folder of .txt files")
    ap.add_argument("--out", default="audio", help="output folder")
    ap.add_argument("--exaggeration", type=float, default=0.5, help="expressiveness (0.25-1.0)")
    ap.add_argument("--cfg", type=float, default=0.5, help="cfg_weight; lower = slower pacing")
    ap.add_argument("--pause", type=float, default=0.25, help="seconds of silence between chunks")
    args = ap.parse_args()

    inp = Path(args.inp)
    files = sorted(inp.glob("*.txt")) if inp.is_dir() else [inp]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading Chatterbox on {DEVICE} ...")
    model = ChatterboxTTS.from_pretrained(device=DEVICE)
    silence = torch.zeros(1, int(args.pause * model.sr))

    for f in files:
        chunks = chunk_text(apply_respelling(f.read_text(encoding="utf-8")))
        pieces = []
        for i, c in enumerate(chunks, 1):
            print(f"[{f.name}] {i}/{len(chunks)}: {c[:60]}...")
            wav = model.generate(
                c,
                audio_prompt_path=args.ref,
                exaggeration=args.exaggeration,
                cfg_weight=args.cfg,
            )
            pieces += [wav.cpu(), silence]
        ta.save(str(out / f"{f.stem}.wav"), torch.cat(pieces, dim=1), model.sr)
        print(f"  -> {out / (f.stem + '.wav')}")


if __name__ == "__main__":
    main()
