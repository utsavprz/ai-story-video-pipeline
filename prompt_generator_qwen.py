#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
prompt_generator_openai_narration_first.py

Purpose:
- Generate image prompts directly grounded in the exact narration being spoken.
- Keep visuals varied WITHOUT drifting away from the script.
- Avoid repeated researchers, pointing, architectural models, canals, mooring anchors, and same-looking people.
- Avoid literal cameras appearing in images.
- Fix long image durations by allowing enough image prompts per long audio chunk.

Generates:
- visual_bible.json
- scene_cards.json
- scenes.json
- image_prompts.txt

Required environment variables:
- VIDEO_DIR
- OPENAI_API_KEY

Optional environment variables:
- OPENAI_MODEL              default: gpt-4o-mini
- TARGET_IMAGE_DURATION     default: 7.0
- MAX_SCENES_PER_CHUNK      default: 30
- MAX_IMAGE_VIDEO_SECONDS   default: 1800
"""

import os
import re
import json
import time
import wave
import math
import hashlib
from pathlib import Path
from typing import Dict, Any, List

from openai import OpenAI


# ===============================
# CONFIG
# ===============================

MAX_IMAGE_VIDEO_SECONDS = int(os.getenv("MAX_IMAGE_VIDEO_SECONDS", str(30 * 60)))

# Average target time per generated image.
TARGET_IMAGE_DURATION = float(os.getenv("TARGET_IMAGE_DURATION", "7.0"))

# Used only for scene-count safety calculation.
MIN_IMAGE_DURATION = float(os.getenv("MIN_IMAGE_DURATION", "4.0"))

# Important: old cap of 6 caused 95 sec chunks to become 15–16 sec per image.
MAX_SCENES_PER_CHUNK = int(os.getenv("MAX_SCENES_PER_CHUNK", "30"))

SCENE_CARD_MAX_RETRIES = int(os.getenv("SCENE_CARD_MAX_RETRIES", "5"))
OPENAI_TIMEOUT = int(os.getenv("OPENAI_TIMEOUT", "120"))
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

SLEEP_BETWEEN_CALLS = float(os.getenv("SLEEP_BETWEEN_CALLS", "0.10"))

VIDEO_DIR = Path(os.environ["VIDEO_DIR"])
REF_DIR = Path(os.getenv("REF_DIR", str(VIDEO_DIR)))

AUDIO_DIR = VIDEO_DIR / "audio"

SCRIPT_FILE = VIDEO_DIR / "script.txt"
AUDIO_CHUNKS_FILE = VIDEO_DIR / "audio_chunks.json"
NOTES_PATH = REF_DIR / "knowledge_notes.txt"

PROMPT_OUTPUT_FILE = VIDEO_DIR / "image_prompts.txt"
SCENES_OUTPUT_FILE = VIDEO_DIR / "scenes.json"
CACHE_FILE = VIDEO_DIR / "scene_cache.json"
VISUAL_BIBLE_FILE = VIDEO_DIR / "visual_bible.json"
SCENE_CARDS_FILE = VIDEO_DIR / "scene_cards.json"

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))




# ===============================
# GLOBAL CHANNEL STYLE
# ===============================

GLOBAL_CHANNEL_STYLE = (
    "realistic historical documentary reenactment, archival reconstruction, "
    "35mm documentary still, natural lighting, muted earth tones, subtle film grain, "
    "grounded textures, realistic human faces, practical costumes, believable human scale, "
    "slightly imperfect framing, serious documentary tone"
)

# Do NOT add this list to the positive prompt. Put a similar list into your image generator negative prompt.
GLOBAL_NEGATIVE_STYLE = (
    "cartoon, anime, fantasy art, painterly illustration, digital painting, "
    "video game concept art, plastic skin, exaggerated costumes, fantasy armor, "
    "magical glow, glowing portal, purple fantasy sky, dragons, demons, monsters, "
    "random creatures, superhero pose, readable text, letters, words, captions, "
    "subtitles, signage, labels, watermark, logo, filming equipment, photographer, tripod"
)


# ===============================
# SCENE TYPE ROTATION
# ===============================

SCENE_TYPES = [
    "establishing_environment",
    "infrastructure_overview",
    "close_evidence_detail",
    "worker_activity",
    "transport_logistics",
    "construction_activity",
    "archive_evidence",
    "abandoned_remains",
    "underground_system",
    "rooftop_system",
    "street_life",
    "aftermath_scene",
    "mechanical_detail",
    "human_scale_comparison",
]

GENERIC_ACTION_TERMS = [
    "pointing",
    "discussing",
    "analyzing",
    "examining",
    "observing",
    "taking notes",
    "standing",
    "looking at",
]

OVERUSED_OBJECT_TERMS = [
    "architectural model",
    "model",
    "anchor",
    "anchor point",
    "airship",
    "mooring",
    "blueprint",
    "map",
]

BAD_ANCHOR_PHRASES = [
    "historical mystery",
    "advanced infrastructure",
    "life in tartaria",
    "before the reset",
    "physical evidence",
    "the narration",
    "this narration",
    "the script",
    "the video",
]


# ===============================
# OPENAI SYSTEM PROMPTS
# ===============================

VISUAL_BIBLE_SYSTEM = """Create a universal VISUAL BIBLE for image generation from this video script and notes.

Your job is to understand the video world before any image prompts are made.

Return STRICT JSON ONLY.

Required keys:
core_topic
topic_domain
visual_genre
era
geography
main_human_roles
main_nonhuman_entities
key_technologies
key_events_or_concepts
recurring_locations
recurring_objects
ambiguous_terms
forbidden_visuals
default_visual_strategy

Schema:
- core_topic: string, one sentence explaining what the video is actually about.
- topic_domain: string, such as hidden history, ancient astronaut mystery, mythology, lost civilization, historical conspiracy, animal story, creature mystery, ancient technology, etc.
- visual_genre: string, content genre only, not art style.
- era: string.
- geography: string.

- main_human_roles: array of general human roles visible in the video.
  Do not include a narrator/host unless the script clearly requires the host to appear visually.
  Prefer roles like archivists, workers, researchers, engineers, priests, soldiers, villagers, astronomers, laborers, scribes, surveyors, builders, clerks, merchants, canal workers, masons.

- main_nonhuman_entities: array of objects. Use this ONLY for living or being-like entities.
  Each object must include:
  - term
  - actual_interpretation
  - visual_description
  - show_mode: one of ["direct", "implied", "symbolic", "do_not_show"]
  - forbidden_interpretations

- key_technologies: array of objects. Use this for machines, vehicles, infrastructure, devices, artifacts, buildings, tools, ships, airships, advanced systems, or unknown machinery.
  Each object must include:
  - term
  - actual_interpretation
  - visual_description
  - show_mode: one of ["direct", "implied", "partial", "symbolic"]
  - forbidden_interpretations

- key_events_or_concepts: array of objects. Use this for abstract ideas, historical events, erasure, war, reset, disappearance, collapse, migration, suppression, prophecy, contact, return, or cover-up.
  Each object must include:
  - term
  - actual_interpretation
  - visual_strategy
  - forbidden_interpretations

- recurring_locations: array of physical locations that should appear in images.
- recurring_objects: array of physical props or evidence objects that should appear in images.
- ambiguous_terms: object mapping risky words from the script to correct visual meanings.
- forbidden_visuals: array of things that should not appear unless directly required by the script.
- default_visual_strategy: string explaining what to show when narration is abstract.

Critical rules:
- Do NOT put technologies, vehicles, buildings, artifacts, infrastructure, or events into main_nonhuman_entities.
- main_nonhuman_entities is ONLY for beings, creatures, gods, aliens, giants, spirits, animals, or humanoid entities.
- If the video has no beings or creatures, main_nonhuman_entities must be an empty array.
- If the script uses a word like inhuman metaphorically, explain that in ambiguous_terms.
- If the script says war but means suppression, bureaucracy, or aftermath, explain that in ambiguous_terms.
- If the script says Reset, treat it as an event/concept, not an entity.
- If the script says airship, machine, structure, device, infrastructure, or artifact, put it in key_technologies.
- If a being is uncertain or speculative, prefer implied visuals, silhouettes, artifacts, evidence, scale clues, or aftermath instead of literal monsters.
- Always separate: humans, non-human beings, technologies, concepts/events, locations, and objects.
- Do not include art style words here.
- Do not include narration or explanation outside JSON.
"""

SCENE_CARD_SYSTEM = """Create one structured scene card for image generation.

Return STRICT JSON ONLY as ONE object.

Required keys:
narration_anchor
why_this_matches_narration
scene_goal
visual_type
visible_subject
main_subject
action
setting
people
foreground_objects
background_objects
objects
technology_or_artifact
nonhuman_entity
event_or_concept
required_visual_anchor
shot_type
framing
view_angle
lighting
composition
forbidden_visuals

Narration-first rules:
- The image must be directly based on the NARRATION SLICE, not just the general visual bible.
- narration_anchor must quote or closely paraphrase the specific idea from the narration slice.
- why_this_matches_narration must explain how the visible scene represents that exact narration slice.
- Do not introduce canals, airships, researchers, architectural models, streetcars, archives, tunnels, or workers unless the narration slice or exact visual logic makes them relevant to this moment.
- Visual variety is secondary to narration accuracy.
- If the narration slice describes a specific object, location, action, or historical claim, that must become the main subject.
- If the narration slice is abstract, convert the exact idea into physical evidence, not a random recurring object.
- The scene must clearly answer: "What specific line or idea from the narration is this image showing?"

Shot rules:
- visible_subject must be 35 to 85 words.
- visible_subject must be a literal physical shot, not an abstract concept.
- visible_subject must describe:
  - what is visible
  - what physical action or infrastructure is shown
  - where the shot happens
  - the main evidence object
  - 2 to 4 supporting physical details
  - shot type or viewing angle
- Do NOT mention a physical camera, photographer, lens, tripod, or filming equipment.
- Do NOT write phrases like "the camera is positioned", "captured by a camera", or "camera is placed".
- Use shot terms only: close-up, medium shot, wide shot, overhead view, eye-level view, low-angle view, high-angle view.

Scene variety rules:
- Do not default to researchers, historians, or investigators in every scene.
- Only include researchers when the narration specifically requires investigation, archive comparison, or analysis.
- Many scenes should show the world itself without researchers.
- Only include people when they actively contribute to the scene's meaning.
- Prefer workers, builders, canal workers, masons, surveyors, clerks, merchants, transport operators, maintenance crews, townspeople, or no people when appropriate.
- Vary age, facial hair, hairstyle, clothing silhouette, group size, body pose, and role when people appear.
- Do not repeatedly use the same trio composition.
- Do not default to "two men and one woman".
- Do not repeatedly stage groups standing and pointing at objects.

Action rules:
- Action must be specific and physical.
- Avoid generic actions like discussing, analyzing, examining, observing, pointing, or taking notes unless the narration truly requires it.
- Prefer concrete actions: measuring, lifting, carrying, unloading, constructing, operating, cleaning, surveying, opening, descending, repairing, aligning, tightening, hauling, assembling, checking valves, lowering a hatch, moving cargo, guiding a streetcar, adjusting a hoist.

Visual variety rules:
- Use the requested preferred_scene_type only if it fits the narration slice.
- Avoid repeating recent scene types, recent actions, recent focal objects, and recent staging patterns.
- Do not overuse anchor rings, airships, architectural models, blueprints, maps, or pointing researchers unless the narration explicitly requires them.
- If those motifs were recently used, choose a different evidence object such as canal locks, pipe valves, brick tunnels, rooftop beams, utility access points, stone brackets, masonry joints, hoists, rail alignment, drainage tunnel, support beams, signal hardware, cargo crates, scaffolding, stairways, maintenance corridors, gas pipes, streetcar rails.

Content rules:
- scene_goal may be abstract, but visible_subject must be literal and physical.
- If narration is abstract, convert it into a physical evidence scene.
- Use the visual bible to resolve ambiguous words.
- If the video implies a being but does not want it shown directly, respect that.
- Do not use maps, pages, blueprints, ledgers, charts, diagrams, or papers as the main subject unless the narration specifically needs records; when used, they must have no readable writing.
- No dragons, monsters, demons, fantasy armor, magical skies, anime/cartoon elements, or unrelated dramatic elements.
- No readable text, letters, numbers, labels, captions, logos, or watermarks.
- No markdown.
"""


# ===============================
# HELPERS
# ===============================

def normalize(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def sha_key(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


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


def reset_prompt_file():
    PROMPT_OUTPUT_FILE.write_text("", encoding="utf-8")


def append_image_prompt_txt(prompt: str):
    with open(PROMPT_OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write("Image Prompt:\n")
        f.write(prompt.strip() + "\n\n")
        f.flush()


def calculate_scene_count(duration: float) -> int:
    """
    Decides how many images are needed for this audio chunk.
    Fixes 15+ second images by allowing enough prompts for long chunks.
    """
    if duration <= 0:
        return 1

    count = math.ceil(duration / TARGET_IMAGE_DURATION)
    max_count_by_min_duration = max(1, math.floor(duration / MIN_IMAGE_DURATION))

    count = max(1, min(count, max_count_by_min_duration))
    count = min(count, MAX_SCENES_PER_CHUNK)

    return count


def slice_text_for_scene(chunk_text: str, scene_index: int, scene_count: int) -> str:
    words = chunk_text.split()

    if not words:
        return chunk_text

    start = int(len(words) * scene_index / scene_count)
    end = int(len(words) * (scene_index + 1) / scene_count)

    start = max(0, start - 14)
    end = min(len(words), end + 14)

    return normalize(" ".join(words[start:end]))


def choose_scene_type(global_scene_index: int, recent_context: Dict[str, List[str]]) -> str:
    recent_types = recent_context.get("scene_types", [])[-4:]

    for offset in range(len(SCENE_TYPES)):
        candidate = SCENE_TYPES[(global_scene_index + offset) % len(SCENE_TYPES)]
        if candidate not in recent_types:
            return candidate

    return SCENE_TYPES[global_scene_index % len(SCENE_TYPES)]


def recent_context_text(recent_context: Dict[str, List[str]]) -> str:
    return json.dumps(
        {
            "recent_scene_types": recent_context.get("scene_types", [])[-8:],
            "recent_actions": recent_context.get("actions", [])[-8:],
            "recent_main_subjects": recent_context.get("main_subjects", [])[-8:],
            "recent_objects": recent_context.get("objects", [])[-12:],
            "recent_people": recent_context.get("people", [])[-10:],
            "recent_narration_anchors": recent_context.get("narration_anchors", [])[-8:],
        },
        ensure_ascii=False,
        indent=2,
    )


def update_recent_context(recent_context: Dict[str, List[str]], card: dict):
    recent_context.setdefault("scene_types", []).append(str(card.get("visual_type", "")))
    recent_context.setdefault("actions", []).append(str(card.get("action", "")))
    recent_context.setdefault("main_subjects", []).append(str(card.get("main_subject", "")))
    recent_context.setdefault("narration_anchors", []).append(str(card.get("narration_anchor", "")))

    for obj in card.get("objects", [])[:3]:
        recent_context.setdefault("objects", []).append(str(obj))

    for person in card.get("people", [])[:3]:
        recent_context.setdefault("people", []).append(str(person))

    for k in list(recent_context.keys()):
        recent_context[k] = recent_context[k][-16:]


def make_empty_recent_context() -> Dict[str, List[str]]:
    return {
        "scene_types": [],
        "actions": [],
        "main_subjects": [],
        "objects": [],
        "people": [],
        "narration_anchors": [],
    }


def rebuild_recent_context_from_scenes(scenes: List[dict]) -> Dict[str, List[str]]:
    recent_context = make_empty_recent_context()

    for scene in sorted(scenes, key=lambda x: int(x.get("index", 0))):
        card = scene.get("scene_card", {})
        if isinstance(card, dict):
            update_recent_context(recent_context, card)

    return recent_context


def count_completed_by_audio(scenes: List[dict]) -> Dict[str, int]:
    completed: Dict[str, int] = {}

    for scene in scenes:
        audio_file = str(scene.get("audio_file", ""))
        if audio_file:
            completed[audio_file] = completed.get(audio_file, 0) + 1

    return completed


def rebuild_prompt_file_from_scenes(scenes: List[dict]):
    with open(PROMPT_OUTPUT_FILE, "w", encoding="utf-8") as f:
        for scene in sorted(scenes, key=lambda x: int(x.get("index", 0))):
            prompt = str(scene.get("final_prompt", "")).strip()
            if prompt:
                f.write("Image Prompt:\n")
                f.write(prompt + "\n\n")
                f.flush()


def save_progress(scenes_out: List[dict], cache: Dict[str, Any]):
    save_json(SCENES_OUTPUT_FILE, scenes_out)
    save_json(SCENE_CARDS_FILE, [s["scene_card"] for s in scenes_out])
    save_json(CACHE_FILE, cache)
    rebuild_prompt_file_from_scenes(scenes_out)


# ===============================
# OPENAI JSON CALLS
# ===============================

def openai_json(system_prompt: str, user_text: str, max_retries: int = 3) -> dict:
    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                temperature=0.25,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text},
                ],
                timeout=OPENAI_TIMEOUT,
            )

            content = resp.choices[0].message.content or "{}"
            return json.loads(content)

        except Exception as e:
            last_error = e
            print(f"⚠️ OpenAI JSON attempt {attempt}/{max_retries} failed: {e}")
            time.sleep(2 * attempt)

    raise RuntimeError(f"OpenAI JSON failed after {max_retries} attempts: {last_error}")


# ===============================
# VISUAL BIBLE
# ===============================

def validate_visual_bible(bible: dict) -> dict:
    for k in [
        "main_human_roles",
        "main_nonhuman_entities",
        "key_technologies",
        "key_events_or_concepts",
        "recurring_locations",
        "recurring_objects",
        "forbidden_visuals",
    ]:
        if not isinstance(bible.get(k), list):
            bible[k] = []

    if isinstance(bible.get("ambiguous_terms"), list):
        converted = {}
        for item in bible.get("ambiguous_terms", []):
            if isinstance(item, dict):
                term = str(item.get("term", "")).strip()
                meaning = item.get("correct_visual_meaning") or item.get("actual_interpretation") or item.get("visual_strategy") or ""
                do_not_show = item.get("do_not_show", [])
                if term:
                    converted[term] = {
                        "correct_visual_meaning": meaning,
                        "do_not_show": do_not_show,
                    }
        bible["ambiguous_terms"] = converted

    if not isinstance(bible.get("ambiguous_terms"), dict):
        bible["ambiguous_terms"] = {}

    cleaned_roles = []
    for role in bible.get("main_human_roles", []):
        r = str(role)
        if "host" in r.lower() or "ethan" in r.lower() or "narrator" in r.lower():
            continue
        cleaned_roles.append(r)
    bible["main_human_roles"] = cleaned_roles

    base_forbidden = [
        "cartoon style",
        "anime style",
        "video game concept art",
        "random fantasy creatures",
        "random monsters",
        "dragons unless explicitly required",
        "demons unless explicitly required",
        "fantasy armor unless explicitly required",
        "glowing magic unless explicitly required",
        "purple fantasy skies unless explicitly required",
        "readable text",
        "logos",
        "watermarks",
        "filming equipment",
        "photographer",
        "tripod",
    ]

    existing = [str(x) for x in bible.get("forbidden_visuals", [])]
    bible["forbidden_visuals"] = list(dict.fromkeys(existing + base_forbidden))

    return bible


def get_visual_bible(script_text: str, notes: str, cache: Dict[str, Any]) -> Dict[str, Any]:
    key = sha_key("visual_bible_openai_v5_narration_first", os.environ.get("VIDEO_TITLE", ""), script_text[:12000], notes[:6000])

    if key in cache:
        return cache[key]["visual_bible"]

    bible = openai_json(
        VISUAL_BIBLE_SYSTEM,
        f"""
VIDEO TITLE:
{os.environ.get('VIDEO_TITLE', '')}

FULL SCRIPT:
{script_text[:12000]}

KNOWLEDGE NOTES:
{notes[:6000]}
"""
    )

    bible = validate_visual_bible(bible)

    cache[key] = {"visual_bible": bible}
    return bible


# ===============================
# SCENE CARD VALIDATION / CLEANING
# ===============================

BAD_VISUAL_TERMS = [
    "dragon", "dragons",
    "monster", "monsters",
    "demon", "demons",
    "beast", "beasts",
    "wizard", "spell",
    "magic portal", "glowing portal",
    "fantasy armor", "golden armor",
    "anime", "cartoon",
    "video game",
    "purple sky",
    "ritual circle",
]

BAD_STYLE_TERMS = [
    "anime",
    "cartoon",
    "video game",
]

CONDITIONAL_ENTITY_TERMS = [
    "dragon", "dragons",
    "monster", "monsters",
    "demon", "demons",
    "beast", "beasts",
    "wizard", "spell",
    "magic portal", "glowing portal",
    "fantasy armor", "golden armor",
    "purple sky",
    "ritual circle",
]

CAMERA_OBJECT_TERMS = [
    "camera",
    "photographer",
    "tripod",
    "lens",
    "filming equipment",
    "film crew",
]

GENERIC_STAGING_PHRASES = [
    "group of researchers",
    "group of historians",
    "two men and a woman",
    "two men and one woman",
    "pointing at",
    "taking notes",
    "discussing",
    "analyzing",
]


def clean_scene_card(card: dict) -> dict:
    replacements = {
        "symbols": "surface markings",
        "symbol": "surface marking",
        "glyphs": "surface markings",
        "glyph": "surface marking",
        "carved date": "worn surface detail",
        "date of": "worn surface detail",
        "1847": "",
        "1850": "",
        "1890": "",
        "1890s": "",
        "red markings": "faint markings",
        "red dots": "small pins",
        "readable text": "",
        "labeled": "",
        "labelled": "",
        "modern highways": "old distant roads",
        "modern city": "old city",
        "side-by-side comparison": "archive table with multiple reference photographs",
        "invisible grid lines": "faint alignment marks",
        "airship docking symbols": "worn mechanical markings",
        "etched measurements": "faint surface markings",
        "annotated": "marked with non-readable details",
        "imperial units": "faint measurement marks",
        "numbered": "faintly marked",
        "numbers": "faint marks",
        "letters": "surface marks",
        "words": "surface marks",
        "Ethan Brooks": "a researcher",
        "Ethan": "a researcher",
        "camera is positioned": "view is framed",
        "camera positioned": "view framed",
        "captured by a camera": "shown",
        "camera is placed": "view is framed",
        "demon": "ominous figure",
"demons": "ominous figures",
"demonic": "ominous",
"monster": "unknown figure",
"monsters": "unknown figures",
"dragon": "large shadow",
"dragons": "large shadows",
"fantasy armor": "period clothing",
"magic portal": "dark opening",
"glowing portal": "dark opening",
"beast": "large figure",
"beasts": "large figures",
    }

    string_keys = [
        "narration_anchor", "why_this_matches_narration",
        "scene_goal", "visible_subject", "main_subject", "action",
        "setting", "required_visual_anchor", "shot_type", "framing",
        "view_angle", "lighting", "composition"
    ]

    for key in string_keys:
        value = str(card.get(key, ""))
        for bad, good in replacements.items():
            value = re.sub(re.escape(bad), good, value, flags=re.I)
        card[key] = normalize(value)

    list_keys = ["people", "foreground_objects", "background_objects", "objects", "forbidden_visuals"]
    for list_key in list_keys:
        val = card.get(list_key, [])
        if not isinstance(val, list):
            val = []
        cleaned = []
        for item in val:
            item = str(item)
            for bad, good in replacements.items():
                item = re.sub(re.escape(bad), good, item, flags=re.I)
            item = normalize(item)
            if item:
                cleaned.append(item)
        card[list_key] = cleaned[:6]

    if not isinstance(card.get("technology_or_artifact"), dict):
        card["technology_or_artifact"] = {
            "present": False,
            "term": "",
            "depiction": "",
            "show_mode": "do_not_show",
        }

    if not isinstance(card.get("nonhuman_entity"), dict):
        card["nonhuman_entity"] = {
            "present": False,
            "term": "",
            "depiction": "",
            "show_mode": "do_not_show",
        }

    if not isinstance(card.get("event_or_concept"), dict):
        card["event_or_concept"] = {
            "present": False,
            "term": "",
            "visual_strategy": "",
        }

    # Migration for old cache if cache was not deleted
    if "camera" in card and "shot_type" not in card:
        card["shot_type"] = str(card.get("camera", "")).replace("camera", "shot")
    if "camera_distance" in card and "framing" not in card:
        card["framing"] = str(card.get("camera_distance", ""))
    if "view_angle" not in card:
        card["view_angle"] = "eye-level view"

    return card


def scene_card_has_bad_visual_terms(card: dict, visual_bible: dict) -> bool:
    """
    Checks only fields that describe what should visibly appear in the image.
    Does NOT check narration_anchor, why_this_matches_narration, scene_goal,
    or forbidden_visuals, because those may mention bad things as warnings.
    """

    fields_to_check = [
        "visible_subject",
        "main_subject",
        "action",
        "setting",
        "required_visual_anchor",
        "shot_type",
        "framing",
        "view_angle",
        "lighting",
        "composition",
    ]

    parts = []

    for key in fields_to_check:
        parts.append(str(card.get(key, "")))

    for key in ["foreground_objects", "background_objects", "objects", "people"]:
        value = card.get(key, [])
        if isinstance(value, list):
            parts.extend([str(x) for x in value])

    tech = card.get("technology_or_artifact", {}) or {}
    if tech.get("present") is True:
        parts.append(str(tech.get("term", "")))
        parts.append(str(tech.get("depiction", "")))

    nonhuman = card.get("nonhuman_entity", {}) or {}

    # Only check nonhuman fields if the card says a nonhuman entity is actually present.
    if nonhuman.get("present") is True:
        parts.append(str(nonhuman.get("term", "")))
        parts.append(str(nonhuman.get("depiction", "")))

    text = " ".join(parts).lower()

    allowed_entities = json.dumps(
        visual_bible.get("main_nonhuman_entities", []),
        ensure_ascii=False
    ).lower()

    for term in BAD_VISUAL_TERMS:
        if term in text and term not in allowed_entities:
            print(f"⚠️ Bad visual term found in visible fields: {term}")
            return True

    return False


def contains_camera_object_terms(card: dict) -> bool:
    text = " ".join([
        str(card.get("visible_subject", "")),
        str(card.get("main_subject", "")),
        str(card.get("action", "")),
        " ".join([str(x) for x in card.get("objects", [])]) if isinstance(card.get("objects"), list) else "",
        " ".join([str(x) for x in card.get("foreground_objects", [])]) if isinstance(card.get("foreground_objects"), list) else "",
    ]).lower()

    return any(term in text for term in CAMERA_OBJECT_TERMS)


def overuses_generic_staging(card: dict, recent_context: Dict[str, List[str]]) -> bool:
    text = " ".join([
        str(card.get("visible_subject", "")),
        str(card.get("action", "")),
        str(card.get("main_subject", "")),
    ]).lower()

    if any(phrase in text for phrase in GENERIC_STAGING_PHRASES):
        recent_actions = " ".join(recent_context.get("actions", [])[-4:]).lower()
        recent_subjects = " ".join(recent_context.get("main_subjects", [])[-4:]).lower()
        if any(g in recent_actions or g in recent_subjects for g in GENERIC_ACTION_TERMS):
            return True

    return False


def repeats_overused_object(card: dict, recent_context: Dict[str, List[str]]) -> bool:
    current = " ".join([
        str(card.get("visible_subject", "")),
        str(card.get("main_subject", "")),
        " ".join([str(x) for x in card.get("objects", [])]) if isinstance(card.get("objects"), list) else "",
    ]).lower()

    recent = " ".join(recent_context.get("objects", [])[-8:] + recent_context.get("main_subjects", [])[-4:]).lower()

    for term in OVERUSED_OBJECT_TERMS:
        if term in current and term in recent:
            return True

    return False


def anchor_is_too_generic(card: dict) -> bool:
    anchor = str(card.get("narration_anchor", "")).strip().lower()
    why = str(card.get("why_this_matches_narration", "")).strip().lower()

    if len(anchor) < 18:
        return True

    for bad in BAD_ANCHOR_PHRASES:
        if anchor == bad or anchor.startswith(bad):
            return True

    if len(why) < 30:
        return True

    return False


def validate_scene_card(card: dict, visual_bible: dict, recent_context: Dict[str, List[str]]) -> bool:
    required = [
        "narration_anchor", "why_this_matches_narration",
        "scene_goal", "visual_type", "visible_subject", "main_subject", "action",
        "setting", "people", "foreground_objects", "background_objects", "objects",
        "technology_or_artifact", "nonhuman_entity", "event_or_concept",
        "required_visual_anchor", "shot_type", "framing", "view_angle", "lighting",
        "composition", "forbidden_visuals"
    ]

    for key in required:
        if key not in card:
            print(f"⚠️ Scene card missing key: {key}")
            return False

    for list_key in ["people", "objects", "foreground_objects", "background_objects"]:
        if not isinstance(card.get(list_key), list):
            print(f"⚠️ Scene card {list_key} is not list")
            return False

    for dict_key in ["technology_or_artifact", "nonhuman_entity", "event_or_concept"]:
        if not isinstance(card.get(dict_key), dict):
            print(f"⚠️ Scene card {dict_key} is not dict")
            return False

    if anchor_is_too_generic(card):
        print("⚠️ Scene card narration anchor is too generic")
        return False

    vs = str(card.get("visible_subject", "")).strip()
    if len(vs) < 35:
        print("⚠️ Scene card visible_subject too short")
        return False

    bad_starters = [
        "investigate", "reveal", "showcase", "highlight", "illustrate",
        "explore", "expose", "demonstrate", "suggest", "symbolize", "represent"
    ]
    if any(vs.lower().startswith(x) for x in bad_starters):
        print("⚠️ Scene card visible_subject starts with abstract verb")
        return False

    if scene_card_has_bad_visual_terms(card, visual_bible):
        print("⚠️ Scene card contains fantasy/creature terms — cleaned and allowed")

    if contains_camera_object_terms(card):
        print("⚠️ Scene card mentions physical camera / filming equipment")
        return False

    if overuses_generic_staging(card, recent_context):
        print("⚠️ Scene card repeats generic researcher/pointing staging")
        return False

    if repeats_overused_object(card, recent_context):
        print("⚠️ Scene card repeats recently overused focal object — allowing because narration match is more important")

    return True


# ===============================
# SCENE CARD GENERATION
# ===============================

def get_single_scene_card(
    chunk_text: str,
    visual_bible: dict,
    scene_index: int,
    scene_count: int,
    global_scene_index: int,
    preferred_scene_type: str,
    recent_context: Dict[str, List[str]],
    cache: Dict[str, Any],
) -> dict:
    scene_text = slice_text_for_scene(chunk_text, scene_index, scene_count)

    # Include prompt version and recent context in key so old off-topic cards do not come back.
    key = sha_key(
        "single_scene_card_openai_v6_narration_first",
        json.dumps(visual_bible, sort_keys=True)[:5000],
        scene_text,
        str(scene_index),
        str(scene_count),
        str(global_scene_index),
        preferred_scene_type,
        json.dumps(recent_context, sort_keys=True)[-1200:],
    )

    if key in cache:
        return cache[key]["scene_card"]

    user_text = f"""
VISUAL BIBLE:
{json.dumps(visual_bible, indent=2, ensure_ascii=False)}

NARRATION SLICE FOR THIS IMAGE:
{scene_text}

Create image {scene_index + 1} of {scene_count} for this narration chunk.

PREFERRED SCENE TYPE:
{preferred_scene_type}

RECENT SCENE MEMORY TO AVOID REPEATING:
{recent_context_text(recent_context)}

Priority order:
1. Match the narration slice exactly.
2. Convert the narration into a literal physical visual.
3. Use the preferred scene type only if it fits the narration.
4. Avoid repeating recent subjects/actions/objects.
5. Do not add unrelated Tartaria motifs just for variety.

The scene must clearly answer:
"What specific line or idea from the narration is this image showing?"

Return one detailed JSON object only.
"""

    last_error = None

    for attempt in range(1, SCENE_CARD_MAX_RETRIES + 1):
        try:
            card = openai_json(SCENE_CARD_SYSTEM, user_text)
            card = clean_scene_card(card)

            if not validate_scene_card(card, visual_bible, recent_context):
                raise ValueError("Scene card failed validation")

            cache[key] = {"scene_card": card}
            save_json(CACHE_FILE, cache)
            print(f"   ✅ Generated card {scene_index + 1}/{scene_count}: {card.get('visible_subject', '')[:100]}")
            return card

        except Exception as e:
            last_error = e
            print(
                f"⚠️ Scene card {scene_index + 1}/{scene_count} attempt "
                f"{attempt}/{SCENE_CARD_MAX_RETRIES} failed: {e}"
            )
            time.sleep(1.5 * attempt)

    raise RuntimeError(
        f"❌ Failed to generate valid scene card {scene_index + 1}/{scene_count}. Last error: {last_error}"
    )


def get_scene_cards(
    chunk_text: str,
    visual_bible: dict,
    scene_count: int,
    global_scene_start_index: int,
    recent_context: Dict[str, List[str]],
    cache: Dict[str, Any],
) -> List[dict]:
    cards = []

    for i in range(scene_count):
        global_scene_index = global_scene_start_index + i
        preferred_scene_type = choose_scene_type(global_scene_index, recent_context)

        card = get_single_scene_card(
            chunk_text=chunk_text,
            visual_bible=visual_bible,
            scene_index=i,
            scene_count=scene_count,
            global_scene_index=global_scene_index,
            preferred_scene_type=preferred_scene_type,
            recent_context=recent_context,
            cache=cache,
        )

        cards.append(card)
        update_recent_context(recent_context, card)

    return cards


# ===============================
# FINAL PROMPT BUILDER
# ===============================

def build_final_prompt(scene_card: dict, visual_bible: dict) -> str:
    people = scene_card.get("people", [])
    foreground = scene_card.get("foreground_objects", [])
    background = scene_card.get("background_objects", [])
    objects = scene_card.get("objects", [])

    tech = scene_card.get("technology_or_artifact", {}) or {}
    nonhuman = scene_card.get("nonhuman_entity", {}) or {}
    concept = scene_card.get("event_or_concept", {}) or {}

    tech_rule = ""
    if tech.get("present") is True:
        tech_rule = (
            f"technology or artifact: {tech.get('term', '')}, "
            f"depiction: {tech.get('depiction', '')}, "
            f"show mode: {tech.get('show_mode', '')}, "
        )

    nonhuman_rule = ""
    if nonhuman.get("present") is True:
        nonhuman_rule = (
            f"non-human entity: {nonhuman.get('term', '')}, "
            f"depiction: {nonhuman.get('depiction', '')}, "
            f"show mode: {nonhuman.get('show_mode', '')}, "
        )
    else:
        nonhuman_rule = "human-only scene unless the visual bible explicitly requires a non-human entity, "

    concept_rule = ""
    if concept.get("present") is True:
        concept_rule = (
            f"event or concept: {concept.get('term', '')}, "
            f"visual strategy: {concept.get('visual_strategy', '')}, "
        )

    people_text = ", ".join([str(x) for x in people]) if people else "none or only background figures if needed"

    prompt = normalize(
        f"{scene_card.get('visible_subject', '')}, "
        f"visual must directly represent this narration idea: {scene_card.get('narration_anchor', '')}, "
        f"main subject: {scene_card.get('main_subject', '')}, "
        f"action: {scene_card.get('action', '')}, "
        f"setting: {scene_card.get('setting', '')}, "
        f"era and geography: {visual_bible.get('era', '')}, {visual_bible.get('geography', '')}, "
        f"people visible: {people_text}, "
        f"foreground details: {', '.join([str(x) for x in foreground])}, "
        f"background details: {', '.join([str(x) for x in background])}, "
        f"visible objects: {', '.join([str(x) for x in objects])}, "
        f"{tech_rule}"
        f"{nonhuman_rule}"
        f"{concept_rule}"
        f"scene goal: {scene_card.get('scene_goal', '')}, "
        f"required visual anchor: {scene_card.get('required_visual_anchor', '')}, "
        f"shot type: {scene_card.get('shot_type', '')}, "
        f"framing: {scene_card.get('framing', '')}, "
        f"view angle: {scene_card.get('view_angle', '')}, "
        f"lighting: {scene_card.get('lighting', '')}, "
        f"composition: {scene_card.get('composition', '')}, "
        f"{GLOBAL_CHANNEL_STYLE}, "
        f"strictly realistic historical documentary scene, "
        f"plain period-accurate clothing, practical tools, grounded architecture, "
        f"clear focal subject, realistic physical scale, "
        f"no filming equipment, no photographer, no tripod, "
        f"no readable text, no letters, no words, no numbers, "
        f"no captions, no subtitles, no labels, no logos, no watermark"
    )

    return prompt


# ===============================
# MAIN
# ===============================

def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Set it before running this script.")

    if not SCRIPT_FILE.exists():
        raise FileNotFoundError(f"Missing {SCRIPT_FILE}")
    if not AUDIO_CHUNKS_FILE.exists():
        raise FileNotFoundError(f"Missing {AUDIO_CHUNKS_FILE}")

    words = load_script_words()
    chunks = load_json(AUDIO_CHUNKS_FILE, [])
    notes = NOTES_PATH.read_text(encoding="utf-8", errors="ignore") if NOTES_PATH.exists() else ""

    cache: Dict[str, Any] = load_json(CACHE_FILE, {})

    script_text_full = SCRIPT_FILE.read_text(encoding="utf-8", errors="ignore")

    visual_bible = get_visual_bible(script_text_full, notes, cache)

    VISUAL_BIBLE_FILE.write_text(
        json.dumps(visual_bible, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("🧭 Visual bible:")
    print(json.dumps(visual_bible, indent=2, ensure_ascii=False))

    if SCENES_OUTPUT_FILE.exists():
        scenes_out = load_json(SCENES_OUTPUT_FILE, [])

        if not isinstance(scenes_out, list):
            scenes_out = []

        scenes_out = sorted(scenes_out, key=lambda x: int(x.get("index", 0)))

        prompts_out = [
            str(s.get("final_prompt", ""))
            for s in scenes_out
            if str(s.get("final_prompt", "")).strip()
        ]

        used_time = sum(float(s.get("duration", 0.0)) for s in scenes_out)
        scene_index = max([int(s.get("index", 0)) for s in scenes_out], default=0) + 1

        rebuild_prompt_file_from_scenes(scenes_out)

        print("🔁 Auto-resume detected existing scenes.json")
        print(f"   Loaded scenes : {len(scenes_out)}")
        print(f"   Used time     : {used_time:.2f}s")
        print(f"   Next scene    : {scene_index}")
    else:
        reset_prompt_file()
        prompts_out = []
        scenes_out = []
        used_time = 0.0
        scene_index = 1
        print("🆕 No scenes.json found. Starting fresh.")

    recent_context = rebuild_recent_context_from_scenes(scenes_out)
    completed_by_audio = count_completed_by_audio(scenes_out)

    for ch in chunks:
        audio_file = ch["file"]
        wav_path = AUDIO_DIR / audio_file

        if not wav_path.exists():
            raise FileNotFoundError(f"Missing audio file: {wav_path}")

        if used_time >= MAX_IMAGE_VIDEO_SECONDS:
            break

        duration = get_wav_duration_seconds(wav_path)
        remaining_total = MAX_IMAGE_VIDEO_SECONDS - used_time
        duration_for_visuals = min(duration, remaining_total)

        chunk_text = extract_text_by_word_range(words, ch["start_word"], ch["end_word"])
        needed_scene_count = calculate_scene_count(duration_for_visuals)

        already_done_for_chunk = completed_by_audio.get(audio_file, 0)

        if already_done_for_chunk >= needed_scene_count:
            print(f"⏭ Skipping completed chunk {audio_file}: {already_done_for_chunk}/{needed_scene_count} scenes")
            continue

        print(
            f"\n🎞 Chunk {audio_file}: "
            f"{duration_for_visuals:.2f}s → {needed_scene_count} image prompts "
            f"(~{duration_for_visuals / max(1, needed_scene_count):.2f}s each)"
        )

        if already_done_for_chunk > 0:
            print(f"🔁 Resuming inside chunk {audio_file}: already completed {already_done_for_chunk}/{needed_scene_count}")

        per_scene_duration = duration_for_visuals / max(1, needed_scene_count)

        for local_scene_i in range(already_done_for_chunk, needed_scene_count):
            if used_time >= MAX_IMAGE_VIDEO_SECONDS:
                print("⏹ Reached image time limit. Stopping.")
                save_progress(scenes_out, cache)
                return

            preferred_scene_type = choose_scene_type(scene_index, recent_context)

            scene_card = get_single_scene_card(
                chunk_text=chunk_text,
                visual_bible=visual_bible,
                scene_index=local_scene_i,
                scene_count=needed_scene_count,
                global_scene_index=scene_index,
                preferred_scene_type=preferred_scene_type,
                recent_context=recent_context,
                cache=cache,
            )

            update_recent_context(recent_context, scene_card)

            remaining = MAX_IMAGE_VIDEO_SECONDS - used_time
            scene_duration = min(per_scene_duration, remaining)

            final_prompt = build_final_prompt(scene_card, visual_bible)

            prompts_out.append(final_prompt)

            scenes_out.append({
                "index": scene_index,
                "audio_file": audio_file,
                "duration": scene_duration,
                "scene_card": scene_card,
                "final_prompt": final_prompt,
            })

            completed_by_audio[audio_file] = completed_by_audio.get(audio_file, 0) + 1

            save_progress(scenes_out, cache)

            print(f"✅ Scene {scene_index}: {scene_duration:.2f}s | {scene_card.get('visible_subject', '')}")

            scene_index += 1
            used_time += scene_duration
            time.sleep(SLEEP_BETWEEN_CALLS)

    save_progress(scenes_out, cache)

    print(f"\n📄 Wrote prompts: {PROMPT_OUTPUT_FILE}")
    print(f"🧾 Wrote scenes : {SCENES_OUTPUT_FILE}")
    print(f"🃏 Wrote cards  : {SCENE_CARDS_FILE}")
    print(f"🖼 Total images: {len(prompts_out)}")
    print(f"⏱ Visual time : {used_time:.2f}s")

if __name__ == "__main__":
    main()
