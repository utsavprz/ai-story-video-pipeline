#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import time
import wave
import hashlib
from pathlib import Path
from typing import Dict, Any, List

import requests

# ===============================
# CONFIG
# ===============================

MAX_IMAGE_VIDEO_SECONDS = 30 * 60   # 1800 seconds total visuals
MIN_SCENE_DURATION = 5.0            # seconds (safety)

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")

VIDEO_DIR = Path(os.environ["VIDEO_DIR"])
REF_DIR   = Path(os.getenv("REF_DIR", str(VIDEO_DIR)))

AUDIO_DIR = VIDEO_DIR / "audio"

SCRIPT_FILE = VIDEO_DIR / "script.txt"
AUDIO_CHUNKS_FILE = VIDEO_DIR / "audio_chunks.json"

NOTES_PATH = REF_DIR / "knowledge_notes.txt"

PROMPT_OUTPUT_FILE = VIDEO_DIR / "image_prompts.txt"
SCENES_OUTPUT_FILE = VIDEO_DIR / "scenes.json"
CACHE_FILE         = VIDEO_DIR / "scene_cache.json"

REQUEST_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "120"))
SLEEP_BETWEEN_CALLS = float(os.getenv("SLEEP_BETWEEN_CALLS", "0.25"))

# Channel-level style (GLOBAL BRAND)
CHANNEL_STYLE = (
    "stylized historical illustration, painterly digital art, soft brush strokes, "
    "subtle paper-like texture, muted color palette, consistent proportions, "
    "no modern elements, no text"
)

# ===============================
# OLLAMA SYSTEM PROMPTS
# ===============================
VIDEO_CONTEXT_SYSTEM = """Extract a strict VISUAL CONTEXT for this video.

The VIDEO TITLE defines the primary topic and domain.
The KNOWLEDGE NOTES refine details.

CRITICAL SCHEMA RULES:
- culture MUST be a single string.
- geography MUST be a single string representing a place or region.
- era MUST be a single string.
- allowed_people MUST be an ARRAY of general visual categories.
- allowed_environments MUST be an ARRAY of general place categories.
- allowed_objects MUST be an ARRAY of general object categories.
- forbidden_elements MUST be an ARRAY.

IMPORTANT CONTENT RULES:
- Do NOT list named individuals, gods, heroes, or artifacts.
- Use GENERAL categories only (e.g. "mythical beings", "religious figures").
- Do NOT assume mythology, history, or science unless clearly indicated by the title.
- Do NOT forbid all real-world locations; only forbid contradictory ones (e.g. modern cities).
- Do NOT include art styles.
- Do NOT include narration or explanations.

Return STRICT JSON ONLY with these keys:
culture
geography
era
allowed_people
allowed_environments
allowed_objects
forbidden_elements
"""






SCENE_SPLIT_SYSTEM = """Split narration into literal visual scenes.

Rules:
- Each scene must be a single physical situation.
- Split only when location, subject, or action changes.
- Scenes must be visually distinct.
- No art style words.
- No emotions, symbolism, or narration concepts.
- No text, signs, or symbols.

Return a numbered list.
"""

VIDEO_STYLE_SYSTEM = """You generate a short video-level art style description.

Rules:
- Describe only color palette, texture, lighting/contrast, atmosphere.
- No objects, people, places, actions, or story.
- No metaphors.
- Under 12 words.
- No text or symbols.

Output only the style description.
"""

# ===============================
# HELPERS
# ===============================

def sha_key(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()

def normalize(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s

def sanitize_scene(s: str) -> str:
    s = normalize(s)
    banned = [
        r"\bcinematic\b", r"\bdramatic\b", r"\bepic\b", r"\bmoody\b",
        r"\batmospheric\b", r"\bultra[- ]detailed\b", r"\b8k\b",
        r"\bimax\b", r"\bfilm\b", r"\blens\b"
    ]
    for b in banned:
        s = re.sub(b, "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(text|letters|subtitle|caption|logo|watermark|signage)\b", "", s, flags=re.IGNORECASE)
    s = normalize(s)
    if len(s) > 240:
        s = s[:240].rsplit(" ", 1)[0]
    return s

def sanitize_style(s: str) -> str:
    s = normalize(s)
    s = re.sub(r"[\"{}\[\]]", "", s)
    if len(s.split()) > 12:
        s = " ".join(s.split()[:12])
    return s

def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default

def save_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def ollama_chat(system_prompt: str, user_text: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "options": {"temperature": 0.5, "top_p": 0.9},
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return (r.json()["message"]["content"] or "").strip()

def get_video_context(notes: str, cache: Dict[str, Any]) -> Dict[str, Any]:
    key = sha_key("video_context_v1", notes[:4000])

    if key in cache:
        return cache[key]["video_context"]

    raw = ollama_chat(
        VIDEO_CONTEXT_SYSTEM,
        f"VIDEO TITLE:\n{os.environ.get('VIDEO_TITLE', '')}\n\n"
        f"KNOWLEDGE NOTES:\n{notes}\n"
    )


    try:
        context = json.loads(raw)
    except json.JSONDecodeError:
        raise RuntimeError("Failed to parse video context JSON")

    cache[key] = {"video_context": context}
    return context


def get_wav_duration_seconds(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())

def load_script_words() -> List[str]:
    return SCRIPT_FILE.read_text(encoding="utf-8", errors="ignore").split()

def extract_text_by_word_range(words: List[str], start_word: int, end_word: int) -> str:
    return normalize(" ".join(words[start_word:end_word]))

def write_image_prompts_txt(prompts: List[str]):
    with open(PROMPT_OUTPUT_FILE, "w", encoding="utf-8") as f:
        for p in prompts:
            f.write("Image Prompt:\n")
            f.write(p.strip() + "\n\n")

def normalize_context_schema(ctx: dict) -> dict:
    """
    Ensures correct types without changing meaning.
    """

    def ensure_list(v):
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return []

    ctx["allowed_people"] = ensure_list(ctx.get("allowed_people"))
    ctx["allowed_environments"] = ensure_list(ctx.get("allowed_environments"))
    ctx["allowed_objects"] = ensure_list(ctx.get("allowed_objects"))
    ctx["forbidden_elements"] = ensure_list(ctx.get("forbidden_elements"))

    # Geography must be a place, not an adjective
    geo = ctx.get("geography", "")
    if isinstance(geo, str) and geo.lower().endswith("ese"):
        ctx["geography"] = geo[:-3]  # "Japanese" → "Japan"

    return ctx


# ===============================
# MAIN
# ===============================

def main():
    if not SCRIPT_FILE.exists():
        raise FileNotFoundError(f"Missing {SCRIPT_FILE}")
    if not AUDIO_CHUNKS_FILE.exists():
        raise FileNotFoundError(f"Missing {AUDIO_CHUNKS_FILE}")

    words = load_script_words()
    chunks = load_json(AUDIO_CHUNKS_FILE, [])
    notes = NOTES_PATH.read_text(encoding="utf-8", errors="ignore") if NOTES_PATH.exists() else ""

    cache: Dict[str, Any] = load_json(CACHE_FILE, {})

    video_context = get_video_context(notes, cache)
    video_context = normalize_context_schema(video_context) 

    print("🧭 Video context:")
    print(json.dumps(video_context, indent=2))


    # Video-level style (once)
    style_key = sha_key("video_style", notes[:4000])
    if style_key in cache:
        video_style = cache[style_key]["video_style"]
    else:
        raw = ollama_chat(
                VIDEO_STYLE_SYSTEM,
                f"Generate a visual style suitable for {video_context.get('culture')} mythology.\n{notes}"
            )
        video_style = sanitize_style(raw) or "neutral tones, subtle texture"
        cache[style_key] = {"video_style": video_style}

    print(f"🎨 Video style: {video_style}")
    print(f"🏷 Channel style: {CHANNEL_STYLE}")

    prompts_out = []
    scenes_out = []
    used_time = 0.0
    scene_index = 1

    for ch in chunks:
        wav_path = AUDIO_DIR / ch["file"]
        if not wav_path.exists():
            raise FileNotFoundError(f"Missing audio file: {wav_path}")

        duration = get_wav_duration_seconds(wav_path)
        chunk_text = extract_text_by_word_range(words, ch["start_word"], ch["end_word"])

        # Split into ALL literal scenes
        context_prompt = (
            "You MUST obey this visual context:\n"
            f"Culture: {video_context.get('culture')}\n"
            f"Geography: {video_context.get('geography')}\n"
            f"Era: {video_context.get('era')}\n"
            f"Allowed people: {', '.join(video_context.get('allowed_people', []))}\n"
            f"Allowed environments: {', '.join(video_context.get('allowed_environments', []))}\n"
            f"Allowed objects: {', '.join(video_context.get('allowed_objects', []))}\n"
            f"Forbidden elements: {', '.join(video_context.get('forbidden_elements', []))}\n\n"
            f"NARRATION:\n{chunk_text}\n"
        )

        raw = ollama_chat(SCENE_SPLIT_SYSTEM, context_prompt)

        scenes = []
        for line in raw.splitlines():
            if line.strip() and line.strip()[0].isdigit():
                scene = sanitize_scene(line.split(".", 1)[-1])
                if scene:
                    scenes.append(scene)

        if not scenes:
            scenes = [sanitize_scene(chunk_text)]

        per_scene_duration = max(duration / len(scenes), MIN_SCENE_DURATION)

        for scene in scenes:
            if used_time >= MAX_IMAGE_VIDEO_SECONDS:
                print("⏹ Reached 30-minute image limit. Stopping.")
                write_image_prompts_txt(prompts_out)
                save_json(SCENES_OUTPUT_FILE, scenes_out)
                save_json(CACHE_FILE, cache)
                return

            remaining = MAX_IMAGE_VIDEO_SECONDS - used_time
            scene_duration = min(per_scene_duration, remaining)

            final_prompt = normalize(
                f"{scene}, {video_context.get('culture')} mythology setting, "
                f"{video_style}, {CHANNEL_STYLE}"
            )

            prompts_out.append(final_prompt)
            scenes_out.append({
                "index": scene_index,
                "audio_file": ch["file"],
                "duration": scene_duration,
                "literal_scene": scene,
                "final_prompt": final_prompt,
            })

            print(f"✅ Scene {scene_index}: {scene_duration:.2f}s | {scene}")
            scene_index += 1
            used_time += scene_duration
            time.sleep(SLEEP_BETWEEN_CALLS)

    write_image_prompts_txt(prompts_out)
    save_json(SCENES_OUTPUT_FILE, scenes_out)
    save_json(CACHE_FILE, cache)

    print(f"\n📄 Wrote prompts: {PROMPT_OUTPUT_FILE}")
    print(f"🧾 Wrote scenes : {SCENES_OUTPUT_FILE}")
    print(f"🖼 Total images: {len(prompts_out)}")

if __name__ == "__main__":
    main()
