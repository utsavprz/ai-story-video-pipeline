# sequential_script_builder_documentary.py
# Generates calm, documentary-style narration (story-only, no ambience/philosophy)
# Saves all outputs under out_sequential/<slug-of-title>/, including per-section files.

import os, json, re, sys, random
from pathlib import Path
from openai import OpenAI

# =========================
# FIXED RUN PARAMETERS
# =========================
TITLE = os.environ["VIDEO_TITLE"]
THEME = "sleep documentary"        # e.g., "sleep documentary", "history for sleep", "mythology"
TARGET_MINUTES = 150                # e.g., 30
WPM_OVERRIDE = 110                # set to an int (e.g., 120) to force WPM, or None to auto by theme

# =========================
# MODELS & BEHAVIOR
# =========================
MODEL_OUTLINE = "gpt-4o-mini"
MODEL_WRITE   = "gpt-4o"

HARD_TOL   = 5        # section word count tolerance
MAX_RETRIES = 3       # retries to hit word target
SAVE_SECTIONS_AS_FILES = False  # also save each subchapter to /sections

# Optional: reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# =========================
# OPENAI CLIENT
# =========================
client = OpenAI()  # Uses OPENAI_API_KEY from env

# =========================
# UTILITIES
# =========================
def slugify(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"[\s-]+", "-", s)
    return s[:120] or "untitled"

def count_words(txt: str) -> int:
    return len(re.findall(r"\b\w+\b", txt))

def get_text_from_responses(resp) -> str:
    """Resilient across SDK variants."""
    for path in (
        ("output", 0, "content", 0, "text"),
        ("output_text",),
        ("choices", 0, "message", "content"),
    ):
        try:
            v = resp
            for p in path:
                v = v[p] if isinstance(p, int) else getattr(v, p) if hasattr(v, p) else v[p]
            if isinstance(v, str):
                return v
        except Exception:
            pass
    return ""

def parse_json_loose(s: str) -> dict:
    s = s.strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
    if fence:
        return json.loads(fence.group(1))
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(s[start:end+1])
    raise ValueError("Could not parse JSON from model output")

# =========================
# STYLE: DOCUMENTARY, STORY-ONLY
# =========================
def narration_system() -> str:
    return (
        "You are a calm documentary narrator for a bedtime history video.\n"
        "Write like a person speaking on a history documentary: clear, direct, human.\n"
        "Every sentence must carry story, claims, or necessary explanation. No ambience.\n"
        "Prefer concrete nouns and active verbs. Keep adjectives rare and functional.\n"
        "Vary sentence length (short + medium). Use simple connectors (and, but, so, then).\n"
        "You may use an occasional rhetorical question to advance the point, but keep it brief.\n"
        "Do not use poetic rhythm, metaphors, or scene painting. No 'the room felt', 'soft light', 'as if'.\n"
        "Stay grounded: names, dates, places, mechanisms, who-did-what.\n"
        "Third person only. No audience address. No meta talk about sections.\n"
        "Tone: steady, confident, investigative, suitable for sleep (low drama, no fluff)."
    )

def random_style_hint():
    hints = [
        "Open with a clear claim, follow with names and dates.",
        "Move in short steps: claim → example → next claim.",
        "Use plain words; avoid scenery and mood lines.",
        "Prefer specifics over adjectives. If vague, replace with a fact.",
        "One brief rhetorical question per 150 words max."
    ]
    return random.choice(hints)

# =========================
# PROMPTS
# =========================
def prompt_outline(title: str, total_words: int, theme: str) -> str:
    return f"""
Create a full production outline for the YouTube narration titled "{title}".

Rules:
- Choose a suitable number of chapters for about {total_words} words (8–16 typical).
- Each chapter has 2–4 subchapters.
- Assign an integer word_target to each subchapter (300–900 words typical).
- The sum of all subchapter word_target values MUST equal {total_words}.
- Theme/style: {theme}; documentary tone, sleep-friendly, minimal transitions, no dialogue.
- Avoid philosophical framing, meta explanations, or ambience.

Return ONLY valid JSON (no commentary, no code fences) in this exact structure:
{{
  "project_title": "{title}",
  "total_words": {total_words},
  "chapters": [
    {{
      "chapter_number": 1,
      "chapter_title": "string",
      "sections": [
        {{"id":"1.1","title":"string","word_target":0}}
      ]
    }}
  ]
}}
""".strip()

def prompt_section(title: str, theme: str, sec_id: str, sec_title: str, target: int) -> str:
    hint = random_style_hint()
    return f"""
Write subchapter {sec_id}: "{sec_title}" for the project "{title}".
Theme: {theme}.

Write in clean documentary narration with THIS structure (follow it closely):
1) Hook (1–2 sentences): a direct claim or problem statement.
2) Context (2–4): names, dates, places; why this moment matters.
3) Claim–Evidence chain (6–10): each sentence adds a concrete fact, example, or mechanism.
4) Brief contrast or question (1–2): only if it drives the story forward.
5) Link forward (1 sentence): clean transition to the next idea, no poetry.

Rules:
- Story-only: every sentence must add plot or explanation. No ambience or scene-setting.
- No metaphors, no lyrical phrasing, no 'felt like', 'as if', 'soft light', or room descriptions.
- Use simple connectors (and, but, so, then). Vary sentence length naturally.
- Keep adjectives minimal; prefer specific nouns and actions.
- Occasional rhetorical question allowed, but keep it short and purposeful.
- Third person only. No dialogue. No audience address.
- Target: {target} words (±{HARD_TOL}).
- Style hint: {hint}

Return only the narration text.
""".strip()

def prompt_revision(prev_wc: int, target: int) -> str:
    return f"""
Revise to {target} ±{HARD_TOL} words. Keep only claim, context, and evidence. Do not add ambience.
Previous length: {prev_wc}. Return only the narration text.
""".strip()

def prompt_trim_to_story_only(prev_wc: int, target: int) -> str:
    return (
        "Edit the text to strict documentary narration:\n"
        "- Keep sentences that add claim, fact, cause→effect, or necessary timeline.\n"
        "- Remove ambience, scenery, metaphors, and mood lines.\n"
        "- Replace vague phrases with a concrete noun/date/name when possible.\n"
        "- Merge adjacent short sentences when they repeat the same idea.\n"
        f"- Aim for {target} ±{HARD_TOL} words.\n"
        "Return only the edited narration."
    )

# =========================
# OPTIONAL: Hard filter for common ambience/mood lines
# =========================
AMBIENCE_PATTERNS = [
    r"\b(dim|soft|faint|warm)\s+(light|glow)\b",
    r"\bquiet(ly)?\b", r"\bsilence\b", r"\bstill(ness)?\b",
    r"\broom\b", r"\blibrary\b", r"\bwindow\b", r"\bleaf\b", r"\bticking\b",
    r"\bas if\b", r"\bfelt like\b", r"\bwhisper(ed|s)\b", r"\bchill(ing)?\b",
    r"\bvoid\b", r"\bambience\b", r"\bglimmer(ing)?\b", r"\bshadows?\b",
]
def scrub_ambience_lines(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    keep = []
    for ln in lines:
        if any(re.search(pat, ln, flags=re.I) for pat in AMBIENCE_PATTERNS):
            continue
        keep.append(ln)
    return "\n".join(keep)

# =========================
# OUTLINE NORMALIZATION
# =========================
def normalize_outline_word_targets(data: dict, total_words: int) -> dict:
    sections = []
    for ch in data["chapters"]:
        for sec in ch["sections"]:
            sections.append(sec)

    current_total = sum(max(0, int(sec.get("word_target", 0))) for sec in sections)
    if current_total <= 0:
        raise ValueError("Outline has zero or negative total word_target.")

    scale = total_words / current_total
    scaled = [max(50, int(round((sec["word_target"] * scale) / 5.0) * 5)) for sec in sections]

    diff = total_words - sum(scaled)
    i = 0
    step = 1 if diff > 0 else -1
    while diff != 0 and sections:
        idx = i % len(scaled)
        new_val = scaled[idx] + step
        if new_val >= 50:
            scaled[idx] = new_val
            diff -= step
        i += 1

    k = 0
    for ch in data["chapters"]:
        for sec in ch["sections"]:
            sec["word_target"] = scaled[k]
            k += 1

    for ch in data["chapters"]:
        ch["chapter_word_target"] = sum(sec["word_target"] for sec in ch["sections"])

    final_total = sum(ch["chapter_word_target"] for ch in data["chapters"])
    if final_total != total_words:
        raise RuntimeError(f"Normalization failed: {final_total} != {total_words}")

    return data

# =========================
# CORE CALLS
# =========================
def get_outline(title: str, total_words: int, theme: str, base_dir: Path):
    sys_msg = narration_system()
    user_msg = prompt_outline(title, total_words, theme)

    resp = client.responses.create(
        model=MODEL_OUTLINE,
        input=[
            {"role":"system","content": sys_msg},
            {"role":"user","content": user_msg},
        ]
    )
    raw = get_text_from_responses(resp)
    if not raw.strip():
        raise RuntimeError("Model returned empty output for outline. Check API key or retry.")

    (base_dir / "outline_raw.txt").write_text(raw, encoding="utf-8")
    data = parse_json_loose(raw)

    total = 0
    for ch in data["chapters"]:
        total += sum(int(sec["word_target"]) for sec in ch["sections"])

    if total != total_words:
        data = normalize_outline_word_targets(data, total_words)
    else:
        for ch in data["chapters"]:
            ch["chapter_word_target"] = sum(int(sec["word_target"]) for sec in ch["sections"])

    (base_dir / "outline.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data

def write_one_section(title: str, theme: str, sec_id: str, sec_title: str, target: int):
    sys_msg = narration_system()
    user_msg = prompt_section(title, theme, sec_id, sec_title, target)

    best_text, best_wc = "", 0

    for attempt in range(MAX_RETRIES):
        # Draft (structure enforced)
        resp = client.responses.create(
            model=MODEL_WRITE,
            input=[
                {"role":"system","content": sys_msg},
                {"role":"user","content": user_msg},
            ],
        )
        draft = get_text_from_responses(resp).strip()

        # Optional pre-trim scrub for ambience/mood
        draft = scrub_ambience_lines(draft)

        # Trim to story-only (delete ambience, merge repeats)
        resp_trim = client.responses.create(
            model=MODEL_WRITE,
            input=[
                {"role":"system","content": sys_msg},
                {"role":"user","content": draft},
                {"role":"user","content": prompt_trim_to_story_only(count_words(draft), target)},
            ],
        )
        text = get_text_from_responses(resp_trim).strip()
        wc = count_words(text)

        if abs(wc - target) <= HARD_TOL:
            return text, wc

        # Tighten toward target without adding fluff
        resp_fix = client.responses.create(
            model=MODEL_WRITE,
            input=[
                {"role":"system","content": sys_msg},
                {"role":"user","content": text},
                {"role":"user","content": prompt_revision(wc, target)},
            ],
        )
        fixed = get_text_from_responses(resp_fix).strip()
        wc_fixed = count_words(fixed)

        candidate_text, candidate_wc = (fixed, wc_fixed) if abs(wc_fixed - target) <= abs(wc - target) else (text, wc)
        if abs(candidate_wc - target) <= HARD_TOL:
            return candidate_text, candidate_wc

        best_text, best_wc = candidate_text, candidate_wc

    return best_text, best_wc

# =========================
# MAIN
# =========================
def resolve_wpm(theme: str) -> int:
    if isinstance(WPM_OVERRIDE, int) and WPM_OVERRIDE > 0:
        return WPM_OVERRIDE
    theme_map = {
        "sleep":110, "sleep story":110, "boring history for sleep":110,
        "relax":115, "relaxation":115, "documentary":130, "sleep documentary":120, "history":125
    }
    tl = (theme or "").lower()
    for k, v in theme_map.items():
        if k in tl:
            return v
    return 120

def main():
    print("=== Sequential Script Builder (Documentary, Story-Only) — Non-Interactive ===")
    title = TITLE.strip()
    theme = THEME.strip() or "sleep documentary"
    minutes = int(TARGET_MINUTES)
    wpm = resolve_wpm(theme)
    total_words = minutes * wpm

    # Create a dedicated folder named after the title (slugified), under out_sequential
    root_out = Path("out_sequential")
    folder_name = slugify(title)
    base_dir = root_out / folder_name
    base_dir.mkdir(parents=True, exist_ok=True)

    # Optional subfolder for sections
    sections_dir = base_dir / "sections"
    if SAVE_SECTIONS_AS_FILES:
        sections_dir.mkdir(exist_ok=True)

    script_path  = base_dir / "script.txt"
    log_path     = base_dir / "run.log"

    with log_path.open("w", encoding="utf-8") as lg:
        lg.write(
            f"TITLE: {title}\nTHEME: {theme}\nWPM: {wpm}\n"
            f"DURATION_MIN: {minutes}\nTARGET_WORDS: {total_words}\nFOLDER: {base_dir}\n\n"
        )

    print("\nRequesting outline…")
    outline = get_outline(title, total_words, theme, base_dir)
    print(f"Saved outline → {base_dir / 'outline.json'}")

    # Write script header
    with script_path.open("w", encoding="utf-8") as f:
        f.write(f"{title}\n(theme: {theme} | duration: {minutes} min | target words: {total_words} | wpm: {wpm})\n")

    # Sequential generation
    for ch in outline["chapters"]:
        ch_num = ch["chapter_number"]
        ch_title = ch["chapter_title"]
        print(f"\n=== Chapter {ch_num}: {ch_title} ===")

        with script_path.open("a", encoding="utf-8") as f:
            f.write(f"\n\n# Chapter {ch_num}: {ch_title}\n")

        for sec in ch["sections"]:
            sec_id = sec["id"]
            sec_title = sec["title"]
            target = int(sec["word_target"])
            print(f"- Writing {sec_id} {sec_title} (target {target} words)…")

            text, wc = write_one_section(title, theme, sec_id, sec_title, target)

            # Log
            with log_path.open("a", encoding="utf-8") as lg:
                lg.write(f"{sec_id} | {sec_title} | target={target} | actual={wc}\n")

            # Append to master script
            with script_path.open("a", encoding="utf-8") as f:
                f.write(f"\n\n// {sec_id} {sec_title} (target {target}, actual {wc})\n")
                f.write(text)

            # Save each section separately too
            if SAVE_SECTIONS_AS_FILES:
                sec_filename = f"{sec_id.replace('.', '_')} - {sec_title}.txt"
                (sections_dir / sec_filename).write_text(text, encoding="utf-8")

            print(f"  Done: {wc} words")

    print("\nAll sections written.")
    print(f"Script saved → {script_path}")
    print(f"Outline → {base_dir / 'outline.json'}")
    print(f"Run log → {log_path}")
    if SAVE_SECTIONS_AS_FILES:
        print(f"Sections → {sections_dir}")

if __name__ == "__main__":
    main()
