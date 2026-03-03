import os
import re
import json
import time
import math
import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from openai import OpenAI
from openai import RateLimitError, APITimeoutError, APIConnectionError


# =========================
# ENV / PATHS
# =========================

VIDEO_TITLE = os.environ["VIDEO_TITLE"]
VIDEO_SLUG  = os.environ["VIDEO_SLUG"]
VIDEO_DIR   = Path(os.environ["VIDEO_DIR"])

SCRIPT_FILE = VIDEO_DIR / "script.txt"
PROMPT_OUTPUT_FILE = VIDEO_DIR / "image_prompts.txt"
SCENE_CACHE_FILE = VIDEO_DIR / "scene_cache.json"

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY is not set"


# =========================
# CONFIG
# =========================

MODEL = os.getenv("PROMPT_MODEL", "gpt-4.1")

# If you know the audio duration (minutes), set AUDIO_MINUTES env var, and we'll compute WPM from script.
# Otherwise we use DEFAULT_WPM.
DEFAULT_WPM = float(os.getenv("DEFAULT_WPM", "123"))

# Hard rules requested
MAX_IMAGE_SECONDS = float(os.getenv("MAX_IMAGE_SECONDS", "10"))
VISUAL_CUTOFF_MINUTES = float(os.getenv("VISUAL_CUTOFF_MINUTES", "30"))

# Safety / batching
MAX_RETRIES = 6
TIMEOUT_SECONDS = 40

# Scene detection cadence: after how many shots should we consider re-checking scene?
SCENE_RECHECK_EVERY_N_SHOTS = 8 # check every shot (best continuity)
 

# Negative prompt consistency (good for SDXL/Flux/HiDream pipelines)
NEGATIVE_PROMPT = (
    "cartoon, illustration, anime, CGI look, plastic, low detail, soft focus, "
    "blurry subject, unrealistic anatomy, extra limbs, duplicate body parts, "
    "bad proportions, distorted perspective, oversaturated, watermark, logo, text"
)

# Prompt “style lock” (global)
STYLE_LOCK = (
    "hyper-realistic, photorealistic, documentary-style realism, cinematic lighting, "
    "natural film grain, realistic materials, physically accurate light, "
    "shallow depth of field where appropriate"
)


# =========================
# DATA STRUCTURES
# =========================

@dataclass
class CharacterBible:
    character_id: str
    role: str
    fixed_description: str  # ALWAYS included verbatim
    clothing: str
    face_hair: str
    hair: str
    age_range: str

@dataclass
class SceneBible:
    scene_id: str
    location: str
    era: str
    architecture_materials: str
    lighting: str
    atmosphere: str
    props_allowed: str
    camera_language: str  # e.g., "documentary handheld, wide/close coverage"
    continuity_rules: str  # explicit "do not change X"

@dataclass
class PromptMeta:
    prompt_index: int
    scene_id: str
    start_word: int
    end_word: int
    seconds_est: float
    seed: int
    scene_seed: int


# =========================
# UTILITIES
# =========================

def sha_seed(s: str, mod: int = 2_000_000_000) -> int:
    h = hashlib.sha256(s.encode("utf-8")).hexdigest()
    return int(h[:12], 16) % mod

def clean_text(t: str) -> str:
    t = t.strip()
    t = re.sub(r"\s+", " ", t)
    return t

def split_sentences(text: str) -> List[str]:
    # A decent sentence splitter without external libs
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“])', text.strip())
    return [p.strip() for p in parts if p.strip()]

def count_words(text: str) -> int:
    return len(text.split())

def compute_wpm(script_text: str) -> float:
    audio_minutes = os.getenv("AUDIO_MINUTES")
    if audio_minutes:
        minutes = float(audio_minutes)
        words = count_words(script_text)
        return words / minutes if minutes > 0 else DEFAULT_WPM
    return DEFAULT_WPM

def words_to_seconds(word_count: int, wpm: float) -> float:
    return (word_count / wpm) * 60.0

def cutoff_word_index(wpm: float, minutes: float) -> int:
    return int(wpm * minutes)

def truncate_script_to_words(script_text: str, max_words: int) -> str:
    words = script_text.split()
    return " ".join(words[:max_words])

def backoff_sleep(attempt: int):
    # exponential backoff with jitter
    base = min(2 ** attempt, 30)
    jitter = (sha_seed(f"jitter-{attempt}") % 1000) / 1000.0
    time.sleep(base + jitter)

def safe_openai_json(system: str, user: str, schema_hint: str = "") -> dict:
    """
    Calls OpenAI and expects JSON back. Retries on rate/network issues.
    """
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user + (f"\n\nReturn JSON only.\nSchema hint:\n{schema_hint}" if schema_hint else "\n\nReturn JSON only.")}
                ],
                temperature=0.3,
                timeout=TIMEOUT_SECONDS,
            )
            content = resp.choices[0].message.content.strip()
            # Robust JSON extraction if model wraps it
            m = re.search(r"\{.*\}", content, flags=re.S)
            if not m:
                raise ValueError(f"Expected JSON, got: {content[:200]}")
            return json.loads(m.group(0))
        except (RateLimitError, APITimeoutError, APIConnectionError) as e:
            last_err = e
            print(f"⚠️ OpenAI transient error: {type(e).__name__}. Retry {attempt+1}/{MAX_RETRIES}")
            backoff_sleep(attempt)
        except Exception as e:
            last_err = e
            print(f"⚠️ OpenAI JSON parse/other error: {e}. Retry {attempt+1}/{MAX_RETRIES}")
            backoff_sleep(attempt)
    raise RuntimeError(f"OpenAI call failed after retries: {last_err}")

def safe_openai_text(system: str, user: str) -> str:
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ],
                temperature=0.7,
                timeout=TIMEOUT_SECONDS,
            )
            return resp.choices[0].message.content.strip()
        except (RateLimitError, APITimeoutError, APIConnectionError) as e:
            last_err = e
            print(f"⚠️ OpenAI transient error: {type(e).__name__}. Retry {attempt+1}/{MAX_RETRIES}")
            backoff_sleep(attempt)
        except Exception as e:
            last_err = e
            print(f"⚠️ OpenAI error: {e}. Retry {attempt+1}/{MAX_RETRIES}")
            backoff_sleep(attempt)
    raise RuntimeError(f"OpenAI call failed after retries: {last_err}")


# =========================
# RESUME SUPPORT
# =========================

def get_resume_state(output_path: Path) -> Tuple[int, int]:
    """
    Returns (last_prompt_index, last_end_word).
    We store a Meta line per prompt:
      Meta: {"prompt_index":..,"end_word":..}
    """
    if not output_path.exists():
        return 0, 0

    text = output_path.read_text(encoding="utf-8", errors="ignore")
    prompt_nums = [int(x) for x in re.findall(r"--- Prompt (\d+) ---", text)]
    last_prompt = max(prompt_nums) if prompt_nums else 0

    meta_matches = re.findall(r"Meta:\s*(\{.*?\})", text, flags=re.S)
    last_end_word = 0
    if meta_matches:
        try:
            metas = [json.loads(m) for m in meta_matches]
            # pick max end_word
            last_end_word = max(int(mm.get("end_word", 0)) for mm in metas)
        except Exception:
            last_end_word = 0

    return last_prompt, last_end_word


# =========================
# SCENE MANAGER (CACHE + CONTINUITY)
# =========================

def load_scene_cache(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

def save_scene_cache(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def init_character_bible(video_title: str) -> CharacterBible:
    """
    Create a stable protagonist profile based on title (and you can override later).
    This becomes the 'character locking token' we include in every prompt.
    """
    # deterministic but simple; you can later swap this with a custom static profile.
    cid = "PROTAGONIST"
    return CharacterBible(
        character_id=cid,
        role="main character",
        fixed_description=(
            "Same protagonist in every shot: male, early 30s, dark wavy hair, "
            "short unkempt beard, tired eyes, slim build, wearing simple worn clothing."
        ),
        clothing="simple worn clothing, muted earth tones, no modern logos",
        face_hair="short unkempt beard",
        hair="dark wavy hair, slightly messy",
        age_range="early 30s"
    )

SCENE_SYSTEM = (
    "You are a continuity supervisor for a documentary-style cinematic video.\n"
    "Your job is to keep location, era, materials, lighting, props, and character appearance consistent.\n"
    "You must NEVER introduce modern interiors or unrelated environments unless the narration explicitly changes scene.\n"
    "Return JSON only."
)

SCENE_SCHEMA_HINT = """
{
  "scene_change": true/false,
  "reason": "short",
  "scene_bible": {
    "scene_id": "S1",
    "location": "...",
    "era": "...",
    "architecture_materials": "...",
    "lighting": "...",
    "atmosphere": "...",
    "props_allowed": "...",
    "camera_language": "...",
    "continuity_rules": "..."
  }
}
"""

def detect_or_update_scene(
    cache: dict,
    current_scene_id: Optional[str],
    character: CharacterBible,
    recent_text: str,
    last_scene_bible: Optional[SceneBible]
) -> SceneBible:
    """
    Uses LLM to decide if scene changes. Caches by a rolling hash key so resume is stable.
    """
    key = hashlib.sha1(clean_text(recent_text).encode("utf-8")).hexdigest()[:12]
    if key in cache.get("scene_decisions", {}):
        sb = cache["scene_decisions"][key]["scene_bible"]
        return SceneBible(**sb)

    # Heuristic quick check (fallback): strong location/time jump words
    heuristic_change = bool(re.search(r"\b(years later|later that day|meanwhile|outside|suddenly|in the city|in a different|the next morning|back in)\b", recent_text, re.I))

    # Ask LLM with strong constraints
    last_scene_json = asdict(last_scene_bible) if last_scene_bible else None
    user = {
        "video_title": VIDEO_TITLE,
        "character_lock": asdict(character),
        "current_scene_id": current_scene_id,
        "last_scene_bible": last_scene_json,
        "recent_narration_window": recent_text,
        "instruction": (
            "Decide if the narration implies a NEW scene/location/time/era. "
            "If not, keep the same scene bible and refine it slightly if needed. "
            "If yes, create a new coherent scene bible. "
            "Continuity is more important than creativity."
        ),
        "heuristic_change_signal": heuristic_change
    }

    data = safe_openai_json(
        system=SCENE_SYSTEM,
        user=json.dumps(user, ensure_ascii=False),
        schema_hint=SCENE_SCHEMA_HINT
    )

    sb = data.get("scene_bible") or {}
    # If model fails to provide scene_id, assign deterministically
    if not sb.get("scene_id"):
        next_id = "S1" if not last_scene_bible else f"S{int(last_scene_bible.scene_id[1:]) + 1}"
        sb["scene_id"] = next_id

    scene_bible = SceneBible(
        scene_id=sb["scene_id"],
        location=sb.get("location", last_scene_bible.location if last_scene_bible else "unspecified location"),
        era=sb.get("era", last_scene_bible.era if last_scene_bible else "unspecified era"),
        architecture_materials=sb.get("architecture_materials", last_scene_bible.architecture_materials if last_scene_bible else "unspecified materials"),
        lighting=sb.get("lighting", last_scene_bible.lighting if last_scene_bible else "natural neutral lighting"),
        atmosphere=sb.get("atmosphere", last_scene_bible.atmosphere if last_scene_bible else "neutral atmosphere"),
        props_allowed=sb.get("props_allowed", last_scene_bible.props_allowed if last_scene_bible else "only historically plausible props"),
        camera_language=sb.get("camera_language", "documentary cinematic coverage: wide, medium, close-up, consistent lens language"),
        continuity_rules=sb.get(
            "continuity_rules",
            "Do not change location/era/materials/lighting; do not introduce modern objects; keep protagonist consistent."
        )
    )

    cache.setdefault("scene_decisions", {})[key] = {
        "scene_change": bool(data.get("scene_change", False)),
        "reason": data.get("reason", ""),
        "scene_bible": asdict(scene_bible)
    }
    return scene_bible


# =========================
# SHOT GENERATION (CONSISTENT PROMPTING)
# =========================

PROMPT_SYSTEM = (
    "You are an expert cinematic image prompt engineer.\n"
    "You must generate prompts that preserve strict continuity across shots.\n"
    "You must NOT change environment, era, materials, lighting direction, or character identity.\n"
    "Each output must be ONE shot description, not multiple.\n"
    "No text overlays.\n"
)

def build_shot_prompt(scene: SceneBible, character: CharacterBible, script_segment: str, shot_hint: str) -> str:
    """
    This is the most important part: we FORCE continuity by repeating locks verbatim.
    """
    return f"""
SCENE BIBLE (must remain consistent):
- Scene ID: {scene.scene_id}
- Location: {scene.location}
- Era: {scene.era}
- Architecture/Materials: {scene.architecture_materials}
- Lighting: {scene.lighting}
- Atmosphere: {scene.atmosphere}
- Allowed props: {scene.props_allowed}
- Continuity rules: {scene.continuity_rules}

CHARACTER LOCK (must remain consistent):
- {character.fixed_description}
- Clothing: {character.clothing}
- Hair: {character.hair}
- Facial hair: {character.face_hair}
- Age range: {character.age_range}

STYLE LOCK:
- {STYLE_LOCK}

NEGATIVE PROMPT (avoid these):
- {NEGATIVE_PROMPT}

SHOT TASK:
Create ONE hyper-realistic cinematic shot that illustrates this narration moment WITHOUT changing the scene or character.
Only vary camera angle, framing, lens choice, or distance. Keep everything else consistent.
Shot hint: {shot_hint}

NARRATION SEGMENT:
{script_segment}

Output only the final image prompt text (no headings, no bullet list).
""".strip()

def generate_shot_image_prompt(scene: SceneBible, character: CharacterBible, script_segment: str, shot_hint: str) -> str:
    user = build_shot_prompt(scene, character, script_segment, shot_hint)
    return safe_openai_text(PROMPT_SYSTEM, user)


# =========================
# SEGMENTATION (10s MAX + WORD INDEX TRACKING)
# =========================

def make_shots_from_script(script_text: str, wpm: float) -> List[Tuple[str, int, int]]:
    """
    Returns list of (shot_text, start_word_idx, end_word_idx) for <=10 sec per shot.
    We keep continuity by not letting shots balloon.
    """
    max_words_per_shot = max(5, int((MAX_IMAGE_SECONDS / 60.0) * wpm))
    sentences = split_sentences(script_text)

    shots = []
    current = []
    current_words = 0
    # word index tracking
    all_words = script_text.split()
    # We'll approximate start/end word indices by counting words as we add sentences
    word_cursor = 0

    def sentence_word_count(s: str) -> int:
        return len(s.split())

    for s in sentences:
        w = sentence_word_count(s)

        if current_words + w > max_words_per_shot and current:
            shot_text = " ".join(current).strip()
            start = word_cursor - current_words
            end = word_cursor
            shots.append((shot_text, start, end))
            current = [s]
            current_words = w
        else:
            current.append(s)
            current_words += w

        word_cursor += w

    if current:
        shot_text = " ".join(current).strip()
        start = word_cursor - current_words
        end = word_cursor
        shots.append((shot_text, start, end))

    # Safety: if a single sentence is longer than max_words_per_shot, hard split by words
    normalized = []
    for shot_text, start, end in shots:
        if count_words(shot_text) <= max_words_per_shot * 2:
            normalized.append((shot_text, start, end))
            continue

        # hard split
        words = shot_text.split()
        chunk_start = start
        for i in range(0, len(words), max_words_per_shot):
            chunk = " ".join(words[i:i+max_words_per_shot])
            chunk_end = min(end, chunk_start + len(chunk.split()))
            normalized.append((chunk, chunk_start, chunk_end))
            chunk_start = chunk_end

    return normalized


# =========================
# MAIN
# =========================

def main():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    script_text_full = SCRIPT_FILE.read_text(encoding="utf-8").strip()
    script_text_full = clean_text(script_text_full)

    # Compute WPM (either from AUDIO_MINUTES or default)
    wpm = compute_wpm(script_text_full)
    print(f"🧠 Using WPM = {wpm:.2f}")

    # Cut script at the exact 30-min mark by word count
    cutoff_words = cutoff_word_index(wpm, VISUAL_CUTOFF_MINUTES)
    script_text_cut = truncate_script_to_words(script_text_full, cutoff_words)
    print(f"⏱ Visual cutoff @ {VISUAL_CUTOFF_MINUTES} min ≈ {cutoff_words} words (script truncated)")

    # Build shots (<=10 seconds each)
    shots = make_shots_from_script(script_text_cut, wpm)
    print(f"🎬 Shots to generate (<= {MAX_IMAGE_SECONDS}s each): {len(shots)}")

    # Resume state
    last_prompt_written, last_end_word = get_resume_state(PROMPT_OUTPUT_FILE)
    mode = "a" if last_prompt_written > 0 else "w"
    print(f"♻️ Resume: last_prompt={last_prompt_written}, last_end_word={last_end_word}")

    # Load cache
    cache = load_scene_cache(SCENE_CACHE_FILE)

    # Initialize character bible (locked)
    character = init_character_bible(VIDEO_TITLE)

    # Current scene state
    current_scene: Optional[SceneBible] = None
    current_scene_id: Optional[str] = None

    prompt_index = 1

    with open(PROMPT_OUTPUT_FILE, mode, encoding="utf-8") as out:
        for i, (shot_text, start_w, end_w) in enumerate(shots, start=1):
            # Skip already processed content by word index
            if end_w <= last_end_word:
                prompt_index += 1
                continue

            # Decide/refresh scene bible using a small narration window
            # Use the shot text + a small lookback to give stability
            lookback_text = shot_text
            if i > 1:
                lookback_text = shots[i-2][0] + " " + shot_text

            # On first run or frequent recheck, update scene
            if current_scene is None or (prompt_index % SCENE_RECHECK_EVERY_N_SHOTS == 0):

                current_scene = detect_or_update_scene(
                    cache=cache,
                    current_scene_id=current_scene_id,
                    character=character,
                    recent_text=lookback_text,
                    last_scene_bible=current_scene
                )
                current_scene_id = current_scene.scene_id

            # Deterministic seeds (key for consistent generation later)
            scene_seed = sha_seed(f"{VIDEO_SLUG}|scene|{current_scene.scene_id}")
            seed = sha_seed(f"{VIDEO_SLUG}|prompt|{prompt_index}")

            seconds_est = words_to_seconds(count_words(shot_text), wpm)

            # Shot hint to encourage camera variation without breaking continuity
            shot_hint = "Vary camera framing only (wide/medium/close), keep same set and same protagonist."
            if i % 3 == 0:
                shot_hint = "Close-up detail shot within the same environment (textures, hands, dust, stone), same lighting."
            elif i % 3 == 1:
                shot_hint = "Wide establishing shot inside the same environment, emphasize scale and architecture."
            else:
                shot_hint = "Medium shot featuring the protagonist within the same space, consistent wardrobe and lighting."

            # Generate prompt
            print(f"🧠 Prompt {prompt_index}: scene={current_scene.scene_id} words={count_words(shot_text)} (~{seconds_est:.1f}s)")
            image_prompt = generate_shot_image_prompt(current_scene, character, shot_text, shot_hint)

            scene_seed = sha_seed(f"{VIDEO_SLUG}|scene|{current_scene.scene_id}")
            seed = sha_seed(f"{VIDEO_SLUG}|prompt|{prompt_index}")

            meta = PromptMeta(
                prompt_index=prompt_index,
                scene_id=current_scene.scene_id,
                start_word=start_w,
                end_word=end_w,
                seconds_est=seconds_est,
                seed=seed,
                scene_seed=scene_seed
            )

            out.write(f"--- Prompt {prompt_index} ---\n")
            out.write("Script Segment:\n")
            out.write(shot_text + "\n\n")
            out.write("Image Prompt:\n")
            out.write(image_prompt + "\n\n")
            out.write("Meta:\n")
            out.write(json.dumps(asdict(meta), ensure_ascii=False) + "\n\n")

            prompt_index += 1

        # Save cache often
        cache["character_bible"] = asdict(character)
        save_scene_cache(SCENE_CACHE_FILE, cache)

        # Final summary visual for remainder of video
        # Only add if not already present (by checking last prompt in file after resume)
        # If resuming and summary already exists, it will be skipped naturally because end_word won't change,
        # so we explicitly check by prompt header presence.
        existing_text = PROMPT_OUTPUT_FILE.read_text(encoding="utf-8", errors="ignore") if PROMPT_OUTPUT_FILE.exists() else ""
        summary_exists = bool(re.search(r"Script Segment:\s*\n" + re.escape(VIDEO_TITLE), existing_text))

        if not summary_exists:
            print("🧩 Generating FINAL summary image prompt for the remaining duration...")
            # Summary should be “neutral” and reusable for 30–60 minutes of video.
            # We still lock style and avoid random modern objects.
            summary_scene = SceneBible(
                scene_id="SUMMARY",
                location="a neutral cinematic tableau representing the video’s main theme",
                era="timeless, documentary presentation (no modern clutter unless title implies it)",
                architecture_materials="consistent with the video theme; realistic materials",
                lighting="cinematic, neutral, high-clarity lighting with realistic shadows",
                atmosphere="subtle, calm, minimal motion cues",
                props_allowed="only theme-relevant props, no random furniture",
                camera_language="clean documentary composition, high readability, thumbnail-safe framing",
                continuity_rules="Do not introduce unrelated settings; keep it theme-coherent and realistic."
            )

            summary_scene_seed = sha_seed(f"{VIDEO_SLUG}|scene|SUMMARY")
            summary_seed = sha_seed(f"{VIDEO_SLUG}|prompt|SUMMARY")

            summary_segment = (
                f"VIDEO TITLE: {VIDEO_TITLE}\n"
                "Create one timeless, neutral visual that can stay on screen for the remaining half of the video.\n"
                "It should clearly match the theme without looking like a random new location."
            )

            summary_prompt = generate_shot_image_prompt(
                summary_scene,
                character,
                summary_segment,
                shot_hint="Iconic, theme-defining shot. Neutral and reusable for long duration. No text overlay."
            )

            meta = PromptMeta(
                prompt_index=prompt_index,
                scene_id="SUMMARY",
                start_word=cutoff_words,
                end_word=cutoff_words,
                seconds_est=0.0,
                seed=summary_seed,
                scene_seed=summary_scene_seed
            )

            out.write(f"--- Prompt {prompt_index} ---\n")
            out.write("Script Segment:\n")
            out.write(f"{VIDEO_TITLE}\n\n")
            out.write("Image Prompt:\n")
            out.write(summary_prompt + "\n\n")
            out.write("Meta:\n")
            out.write(json.dumps(asdict(meta), ensure_ascii=False) + "\n\n")

    # Persist cache
    save_scene_cache(SCENE_CACHE_FILE, cache)

    print(f"✅ Done. Prompts written → {PROMPT_OUTPUT_FILE}")
    print(f"🗂 Scene cache → {SCENE_CACHE_FILE}")


if __name__ == "__main__":
    main()
