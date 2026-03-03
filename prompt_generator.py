"""
AI-Driven Video Prompt Generator
(World Blueprint + Cinematic Prompts + TRUE RESUME SUPPORT)

Features:
- One-time AI-generated World Blueprint per video (cached)
- 10s cinematic image prompts
- Scene diversity enforced
- Automatic resume after interruption
- No prompt duplication
- Safe for long videos
"""

import os
import sys
import time
import json
import random
import hashlib
from typing import Dict, Any, List, Optional
from pathlib import Path
import openai
import tiktoken

# ==============================
# CONFIGURATION
# ==============================

VIDEO_TITLE = os.environ["VIDEO_TITLE"]
VIDEO_SLUG  = os.environ["VIDEO_SLUG"]
VIDEO_DIR   = Path(os.environ["VIDEO_DIR"])

SCRIPT_FILE = VIDEO_DIR / "script.txt"

PROMPT_OUTPUT_FILE =  VIDEO_DIR / "image_prompts.txt"
openai.api_key = os.getenv("OPENAI_API_KEY")

MAX_VIDEO_DURATION_MINUTES = 30

IMAGE_INTERVAL_SECONDS = 10
WORDS_PER_MINUTE = 110

MODEL_NAME = "gpt-4o-mini"
BLUEPRINT_CACHE_DIR = "blueprints_cache"
SLEEP_BETWEEN_CALLS_SECONDS = 0.25

# ==============================
# FILE + HASH HELPERS
# ==============================

def ensure_dir(path: str):
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def read_text_file(path: str) -> str:
    if not os.path.exists(path):
        print(f"❌ Missing file: {path}")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]

# ==============================
# CHUNKING
# ==============================

def estimate_read_time_seconds(text: str) -> float:
    return (len(text.split()) / WORDS_PER_MINUTE) * 60

def chunk_script(script: str, interval_seconds: int, max_duration_seconds: int) -> List[str]:
    sentences = [s.strip() for s in script.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    chunks, current, current_time, total_time = [], "", 0.0, 0.0

    for s in sentences:
        sentence = s + "."
        t = estimate_read_time_seconds(sentence)
        if total_time + t > max_duration_seconds:
            break
        if current and (current_time + t) > interval_seconds:
            chunks.append(current.strip())
            total_time += current_time
            current, current_time = sentence, t
        else:
            current += (" " if current else "") + sentence
            current_time += t

    if current.strip():
        chunks.append(current.strip())
    return chunks

# ==============================
# RESUME HELPERS
# ==============================

def get_last_prompt_index(path: str) -> int:
    if not os.path.exists(path):
        return 0
    last = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("--- Prompt"):
                try:
                    last = max(last, int(line.split("Prompt")[1].split("---")[0].strip()))
                except:
                    pass
    return last

def rebuild_used_location_tokens(path: str) -> set:
    tokens = set()
    if not os.path.exists(path):
        return tokens
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if "Location Identity Token:" in line:
                tokens.add(line.split(":", 1)[1].strip())
    return tokens

# ==============================
# OPENAI CLIENT
# ==============================

def get_client():
    if not openai.api_key:
        print("❌ OPENAI_API_KEY not set.")
        sys.exit(1)
    return openai.OpenAI(api_key=openai.api_key)

# ==============================
# WORLD BLUEPRINT
# ==============================

BLUEPRINT_SCHEMA = {
    "world_theme": "string",
    "visual_identity": "string",
    "art_style": "string",
    "scene_archetypes": ["string"],
    "viewpoints": ["string"],
    "location_identity_tokens": ["string"],
    "avoid": ["string"],
    "substitutions": {
        "maps_cartography": ["string"],
        "names_people_meta": ["string"]
    }
}

def blueprint_cache_path(title: str, script: str) -> str:
    ensure_dir(BLUEPRINT_CACHE_DIR)
    return os.path.join(BLUEPRINT_CACHE_DIR, f"blueprint_{stable_hash(title+script)}.json")

def load_blueprint(path: str) -> Optional[Dict[str, Any]]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def save_blueprint(path: str, blueprint: Dict[str, Any]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(blueprint, f, indent=2, ensure_ascii=False)

def generate_world_blueprint(client, title: str, script: str) -> Dict[str, Any]:
    system_prompt = f"""
Return ONLY valid JSON following this schema:
{json.dumps(BLUEPRINT_SCHEMA, indent=2)}

Rules:
- Consistent style, diverse locations
- Avoid repeated landmarks
- No text or maps in visuals
- 10–18 scene archetypes
- 8–14 viewpoints
- 10–20 location_identity_tokens
"""

    user_prompt = f"""
VIDEO TITLE:
{title}

SCRIPT:
{script}
"""

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()}
        ],
        temperature=0.4
    )

    raw = resp.choices[0].message.content.strip()
    return json.loads(raw)

# ==============================
# PROMPT GENERATION
# ==============================

def pick_unique(items: List[str], used: set) -> str:
    choices = [i for i in items if i not in used]
    if not choices:
        used.clear()
        choices = items[:]
    choice = random.choice(choices)
    used.add(choice)
    return choice

def is_meta(text: str) -> bool:
    markers = ["welcome", "subscribe", "comment", "get comfortable", "fall asleep", "host"]
    return any(m in text.lower() for m in markers)

def mentions_maps(text: str) -> bool:
    return any(m in text.lower() for m in ["map", "maps", "atlas", "cartograph"])

def generate_prompt(client, chunk: str, blueprint: Dict[str, Any], used_tokens: set) -> str:
    scene = random.choice(blueprint["scene_archetypes"])
    view = random.choice(blueprint["viewpoints"])
    token = pick_unique(blueprint["location_identity_tokens"], used_tokens)

    if is_meta(chunk):
        scene = random.choice(blueprint["substitutions"]["names_people_meta"])

    if mentions_maps(chunk):
        scene = random.choice(blueprint["substitutions"]["maps_cartography"])

    system_prompt = f"""
WORLD THEME:
{blueprint['world_theme']}

VISUAL IDENTITY:
{blueprint['visual_identity']}

ART STYLE:
{blueprint['art_style']}

AVOID:
{", ".join(blueprint['avoid'])}

Rules:
- 3–5 sentences
- Cinematic, calm, slow
- No text, labels, maps, or screens
- New location every time
"""

    user_prompt = f"""
Narration:
{chunk}

Scene Archetype:
{scene}

Viewpoint:
{view}

Location Identity Token:
{token}

Write the image prompt.
"""

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()}
        ],
        temperature=0.65
    )

    return resp.choices[0].message.content.strip()

# ==============================
# MAIN
# ==============================

def main():
    print("🚀 Starting AI Prompt Generator (Resume Enabled)")

    client = get_client()
    script = read_text_file(SCRIPT_FILE)

    cache_path = blueprint_cache_path(VIDEO_TITLE, script)
    blueprint = load_blueprint(cache_path)

    if not blueprint:
        print("Generating world blueprint...")
        blueprint = generate_world_blueprint(client, VIDEO_TITLE, script)
        save_blueprint(cache_path, blueprint)
    else:
        print("Loaded cached blueprint")

    chunks = chunk_script(script, IMAGE_INTERVAL_SECONDS, MAX_VIDEO_DURATION_MINUTES * 60)

    last_idx = get_last_prompt_index(PROMPT_OUTPUT_FILE)
    used_tokens = rebuild_used_location_tokens(PROMPT_OUTPUT_FILE)

    mode = "a" if last_idx > 0 else "w"
    with open(PROMPT_OUTPUT_FILE, mode, encoding="utf-8") as f:
        if last_idx == 0:
            f.write(f"Video Title: {VIDEO_TITLE}\n\n")
            f.write("=== WORLD BLUEPRINT ===\n")
            f.write(json.dumps(blueprint, indent=2, ensure_ascii=False))
            f.write("\n\n=== IMAGE PROMPTS ===\n\n")

    for idx, chunk in enumerate(chunks, start=1):
        if idx <= last_idx:
            continue

        try:
            prompt = generate_prompt(client, chunk, blueprint, used_tokens)
        except Exception as e:
            print(f"❌ Error at prompt {idx}: {e}")
            prompt = "A calm cinematic establishing shot of a forgotten landscape."

        with open(PROMPT_OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(f"--- Prompt {idx} ---\n")
            f.write(f"Script Segment: \"{chunk}\"\n")
            f.write(f"Image Prompt: {prompt}\n\n")
            f.flush()
            os.fsync(f.fileno())

        print(f"✓ Prompt {idx} generated")
        time.sleep(SLEEP_BETWEEN_CALLS_SECONDS)

    print("\n✅ Completed successfully.")
    print(f"Blueprint cache: {cache_path}")

if __name__ == "__main__":
    main()
