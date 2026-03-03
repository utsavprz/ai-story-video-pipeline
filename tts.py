#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Coqui XTTS v2 – Chunked TTS Generator (portable paths)

- Uses PROJECT_ROOT so paths work no matter where you run from
- Splits script.txt into ~WORDS_PER_CHUNK word chunks (sentence-aware when spaCy is available)
- Requires a 5–15s reference clip at voices/my_reference_voice_clean.wav
"""
import os
from pathlib import Path

import os
import sys
import time
import pathlib
import traceback
import torch
import json


# Optional: sentence splitting with spaCy if available
try:
    import spacy
    _HAS_SPACY = True
except Exception:
    _HAS_SPACY = False

from TTS.api import TTS

# -------- Trust old torch.load (you trust model source) ----------
_original_torch_load = torch.load
def _trusted_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)
torch.load = _trusted_torch_load
# ----------------------------------------------------------------


# =========================
# CONFIG (edit as needed)
# =========================
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent


VIDEO_TITLE = os.environ["VIDEO_TITLE"]
VIDEO_SLUG  = os.environ["VIDEO_SLUG"]
VIDEO_DIR   = Path(os.environ["VIDEO_DIR"])

AUDIO_DIR = VIDEO_DIR / "audio"
AUDIO_CHUNKS_FILE = VIDEO_DIR / "audio_chunks.json"
AUDIO_DIR.mkdir(exist_ok=True)


MODEL_NAME         = "tts_models/multilingual/multi-dataset/xtts_v2"
SOURCE_SCRIPT_FILE = VIDEO_DIR / "script.txt"
OUTPUT_FOLDER      = VIDEO_DIR / "audio"
SPEAKER_WAV        = PROJECT_ROOT / "voices" / "elevenlabsDemo.wav"

LANGUAGE           = "en"      # e.g., "en", "hi", "es", etc.
WORDS_PER_CHUNK    = 200       # target words per audio part
SPEED              = 0.70      # 1.0 normal; <1.0 slower; >1.0 faster
EMOTION            = "neutral" # neutral/happy/sad/... (XTTS supports a few; neutral is safest)
# =========================


def load_spacy():
    """Try to load spaCy en_core_web_sm; return nlp or None."""
    if not _HAS_SPACY:
        print("[i] spaCy not installed; falling back to naive sentence split.")
        return None
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        # Try to download on the fly (works if internet is allowed; otherwise prints hint)
        print("[i] spaCy model en_core_web_sm not found. Attempting to download...")
        try:
            import subprocess
            subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
            return spacy.load("en_core_web_sm")
        except Exception:
            print("[!] Could not auto-install spaCy model. Falling back to naive sentence split.")
            return None
    except Exception as e:
        print(f"[!] spaCy load error: {e}\nFalling back to naive sentence split.")
        return None


def split_sentences(text: str):
    """
    Sentence list using spaCy if available; otherwise a safe naive split.
    """
    nlp = load_spacy()
    if nlp is not None:
        doc = nlp(text)
        sents = [s.text.strip() for s in doc.sents if s.text.strip()]
        if sents:
            return sents

    # Fallback: naive split on ., !, ? while keeping it simple
    import re
    rough = re.split(r'(?<=[\.\!\?])\s+', text.strip())
    return [s.strip() for s in rough if s.strip()]


def smart_chunk(sentences, words_per_chunk: int):
    """
    Pack sentences into chunks near the target word count.
    Ensures very short last chunk is merged back.
    """
    chunks, curr, count = [], [], 0
    for s in sentences:
        w = len(s.split())
        if curr and count + w > words_per_chunk:
            chunks.append(" ".join(curr).strip())
            curr, count = [s], w
        else:
            curr.append(s)
            count += w
    if curr:
        chunks.append(" ".join(curr).strip())
    # merge dangling tiny last chunk
    if len(chunks) > 1 and len(chunks[-1].split()) < 10:
        chunks[-2] = (chunks[-2] + " " + chunks[-1]).strip()
        chunks.pop()
    return chunks


def main():
    print("--- Coqui XTTS v2: Audio Generator ---")

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[i] Using device: {device}")
    if device == "cpu":
        print("[!] WARNING: XTTS is much slower on CPU.")

    # Validate inputs/paths
    if not SOURCE_SCRIPT_FILE.exists():
        print(f"[x] ERROR: Source script not found: {SOURCE_SCRIPT_FILE}")
        sys.exit(1)

    if not SPEAKER_WAV.exists():
        print(f"[x] ERROR: Speaker reference not found at: {SPEAKER_WAV}")
        print("    Provide a 5–15s WAV/MP3 reference clip for XTTS-v2.")
        sys.exit(1)

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    # Read script
    script = SOURCE_SCRIPT_FILE.read_text(encoding="utf-8").strip()
    if not script:
        print("[x] ERROR: Source script is empty.")
        sys.exit(1)

    # Split and chunk
    print("[i] Splitting script into sentences...")
    sentences = split_sentences(script)
    print(f"[i] Found {len(sentences)} sentences. Chunking to ~{WORDS_PER_CHUNK} words...")

    # Flatten script words for indexing
    all_words = script.split()
    current_word_index = 0

    audio_chunk_map = []

    text_chunks = smart_chunk(sentences, WORDS_PER_CHUNK)
    print(f"[i] Split into {len(text_chunks)} audio parts.")

    # Load TTS
    print(f"\n[i] Loading TTS model: {MODEL_NAME} ...")
    try:
        tts = TTS(model_name=MODEL_NAME, progress_bar=True).to(device)
    except Exception as e:
        print(f"[x] Failed to load TTS model:\n{e}")
        sys.exit(1)
    print("[i] TTS model loaded successfully.")

    # XTTS-v2 requires a reference speaker_wav
    speaker_kwargs = {"speaker_wav": str(SPEAKER_WAV)}

    # Synthesize
    failures = 0
    t0 = time.time()

    for idx, chunk in enumerate(text_chunks, start=1):
        out_path = OUTPUT_FOLDER / f"audio_part_{idx:03d}.wav"

        chunk_words = chunk.split()
        start_word = current_word_index
        end_word = current_word_index + len(chunk_words)

        print(f"\n--- Part {idx}/{len(text_chunks)} ---")
        print(f"  -> Words: {len(chunk_words)}")
        print(f"  -> Word range: {start_word} → {end_word}")
        print("  -> Synthesizing...")

        try:
            tts.tts_to_file(
                text=chunk,
                file_path=str(out_path),
                language=LANGUAGE,
                speed=SPEED,
                emotion=EMOTION,
                **speaker_kwargs
            )

            audio_chunk_map.append({
                "file": out_path.name,
                "start_word": start_word,
                "end_word": end_word
            })

            current_word_index = end_word
            print(f"  -> Saved: {out_path}")

        except Exception as e:
            print(f"  -> Error during synthesis: {e}")
            traceback.print_exc()
            time.sleep(0.5)


    dt = time.time() - t0
    AUDIO_CHUNKS_FILE.write_text(
        json.dumps(audio_chunk_map, indent=2),
        encoding="utf-8"
    )

    print(f"[i] Audio chunk map written → {AUDIO_CHUNKS_FILE}")

    print("\n--- Done ---")
    print(f"[i] Output folder: {OUTPUT_FOLDER}")
    print(f"[i] Parts generated: {len(text_chunks)} | Failures: {failures}")
    print(f"[i] Elapsed: {int(dt)}s")

if __name__ == "__main__":
    main()
