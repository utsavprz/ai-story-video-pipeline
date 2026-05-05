import requests
import os
import re
import json
import time

from pathlib import Path
from slugify import slugify

import yt_dlp
from openai import OpenAI, RateLimitError
from supadata import Supadata





# =========================
# CONFIG
# =========================
SEED_MODE = os.environ.get("SEED_MODE", "youtube") 

VIDEO_LINK = os.environ.get("VIDEO_LINK", "")

CHANNEL = os.environ["CHANNEL"]
TARGET_MINUTES = 50
WPM = 123

MIN_SECTIONS = 12
MAX_SECTIONS = 15

TRANSCRIPT_CHUNK_WORDS = 1400
TRANSCRIPT_SAMPLE_TARGET = 16

COMPRESS_SLEEP = 0.25
WRITE_SLEEP = 0.08

MIN_SECTION_WORDS = 180
MIN_SCRIPT_BYTES = 800

BRIDGE_SENTENCES = 2

MODEL = "gpt-4.1"
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
supadata = "sd_87a03234759b362ae7176eccdb2b0c9f"

supadata_client = Supadata(api_key=supadata)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")

def ollama_generate(prompt: str, temperature: float = 0.2, timeout: int = 600, max_retries: int = 3) -> str:
    last_err = None
    for attempt in range(max_retries):
        try:
            r = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "temperature": temperature,
                    "stream": False,
                    "options": {
                        "num_predict": 2500,
                        "num_ctx": 8192
                    }
                },
                timeout=timeout,
            )
            r.raise_for_status()
            return r.json().get("response", "").strip()
        except requests.exceptions.ReadTimeout as e:
            last_err = e
            wait = 5 * (attempt + 1)
            print(f"⏳ Ollama timed out, retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Ollama failed after {max_retries} retries: {last_err}")

def extract_json_object(text: str) -> str:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("No JSON object found in Ollama output")
    return m.group(0)

# =========================
# DOCUMENTARY VOICE
# =========================
if CHANNEL == "TNTS":
    SYSTEM_VOICE = (
        "You are a conversational investigative YouTube host narrating a mystery.\n"
        "Sound like a real person talking, not academic.\n"
        "You MAY address the audience lightly: 'here’s the thing', 'watch this', 'hold that thought'.\n"
        "You MAY use rhetorical questions sparingly.\n"
        "Use short punchy lines mixed with longer explanations.\n"
        "Use frequent turn words: but, however, except, so, then.\n"
        "Always separate: documented facts vs interpretation vs speculation.\n"
        "Include skepticism beats and objections.\n"
        "Avoid poetic wording and filler.\n"
        "No calls to action (no subscribe/like).\n"
        "No sponsor reads.\n"
        "No headings inside narration.\n"
        "Keep paragraphs short (2–4 sentences).\n"
    )
elif CHANNEL == "TE":
    SYSTEM_VOICE = (
    "You are a calm documentary narrator describing events as they happen to the listener.\n"
    "Write in second-person perspective using 'you'.\n"
    "Narration should feel observational, not instructional.\n"
    "Story-only narration. Every sentence must describe an action, change, or observation.\n"
    "No ambience, no mood, no metaphors, no philosophy.\n"
    "No abstract reflections or emotional language.\n"
    "Avoid poetic phrasing and rhetorical questions.\n"
    "Avoid words like: linger, whisper, shadow, glow, dream, memory, fear, hope.\n"
    "Prefer concrete details, sequences, and cause-and-effect.\n"
    "Describe what you see, what changes over time, and what you do next.\n"
    "Sentence style: simple, spoken, varied length.\n"
    "Use connectors: and, but, so, then.\n"
    "Do not give instructions or commands.\n"
    "No audience address or meta commentary.\n"
    "Tone: calm, neutral, factual, sleep-friendly."
    )

RETENTION_STYLE = """
Write like a calm investigative YouTube narrator.

Rules:
- Every section must move the story forward.
- Do not restart the main argument in every section.
- Do not repeat the same evidence, objection, or question.
- Use skepticism only when it adds something new.
- Vary section endings: question, quiet reveal, transition, image, or reflection.
- Keep the script sleep-friendly but still curious.
- Avoid generic mystery filler.
- Avoid repeating sentence patterns.
""".strip()


# =========================
# SAFE OPENAI CALL
# =========================
def safe_chat(messages, temperature=0.4, max_retries=6, base_delay=0.8):
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=temperature,
            )
        except RateLimitError:
            wait = base_delay * (2 ** attempt)
            print(f"⏳ Rate limit — retrying in {wait:.1f}s")
            time.sleep(wait)
    raise RuntimeError("❌ OpenAI retry limit exceeded")

# =========================
# UTILS
# =========================


def file_has_content(path: Path, min_bytes: int = 200) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size >= min_bytes

def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()

def chunk_text(text, max_words):
    words = text.split()
    for i in range(0, len(words), max_words):
        yield " ".join(words[i:i + max_words])

def sample_chunks(chunks, target):
    if len(chunks) <= target:
        return chunks
    step = max(1, len(chunks) // target)
    return [chunks[i] for i in range(0, len(chunks), step)][:target]

def script_is_valid(path: Path) -> bool:
    return path.exists() and path.stat().st_size > MIN_SCRIPT_BYTES

def extract_last_sentences(text: str, n=2) -> str:
    if not text:
        return ""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return " ".join(sentences[-n:]) if len(sentences) >= n else text

def hard_cleanup(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def extract_json_array(text: str) -> str:
    m = re.search(r"\[.*\]", text, flags=re.S)
    if not m:
        raise ValueError("No JSON array found in model output")
    return m.group(0)

def clean_json_text(text: str) -> str:
    """
    Cleans common LLM JSON problems before json.loads().
    """
    text = text.strip()

    # Remove markdown fences if model adds them
    text = re.sub(r"^```json", "", text, flags=re.I).strip()
    text = re.sub(r"^```", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    # Extract only JSON array
    text = extract_json_array(text)

    # Remove invalid control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)

    # Remove trailing commas before ] or }
    text = re.sub(r",\s*([\]}])", r"\1", text)

    return text


def choose_section_count(cards, target_minutes):
    strong_cards = [c for c in cards if int(c.get("strength", 3)) >= 3]
    unique_groups = set(c.get("novelty_group", c["id"]) for c in strong_cards)

    if target_minutes <= 20:
        return min(max(len(unique_groups), 6), 10)
    elif target_minutes <= 40:
        return min(max(len(unique_groups), 9), 14)
    else:
        return min(max(len(unique_groups), MIN_SECTIONS), MAX_SECTIONS)


def merge_duplicate_cards(cards):
    merged = {}

    for card in cards:
        group = str(card.get("novelty_group", card["id"])).strip().lower()

        if group not in merged:
            merged[group] = card
        else:
            existing = merged[group]

            existing_strength = int(existing.get("strength", 3))
            card_strength = int(card.get("strength", 3))

            if card_strength > existing_strength:
                card["content"] = existing.get("content", "") + " " + card.get("content", "")
                card["keywords"] = list(set(existing.get("keywords", []) + card.get("keywords", [])))
                merged[group] = card
            else:
                existing["content"] = existing.get("content", "") + " " + card.get("content", "")
                existing["keywords"] = list(set(existing.get("keywords", []) + card.get("keywords", [])))

    return list(merged.values())


def normalize_for_similarity(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = text.split()

    stopwords = {
        "the", "and", "but", "that", "this", "with", "from", "they", "were",
        "was", "are", "for", "you", "not", "have", "has", "had", "into",
        "when", "where", "what", "why", "how", "then", "there", "their"
    }

    words = [w for w in words if w not in stopwords]
    return " ".join(words)


def section_similarity(a, b):
    from difflib import SequenceMatcher

    return SequenceMatcher(
        None,
        normalize_for_similarity(a),
        normalize_for_similarity(b)
    ).ratio()


def repetition_gate(new_text, previous_sections, threshold=0.22):
    if not previous_sections:
        return False, 0

    scores = []
    for old in previous_sections[-4:]:
        scores.append(section_similarity(new_text, old))

    max_score = max(scores) if scores else 0
    return max_score > threshold, max_score


def extract_key_phrases(text):
    phrases = []
    lower = text.lower()

    patterns = [
        "something does not sit right",
        "does not add up",
        "mainstream historians",
        "skeptics argue",
        "some historians argue",
        "no physical evidence",
        "no bones",
        "no artifacts",
        "translation error",
        "metaphor",
        "the silence",
        "what were they hiding",
        "why did they",
        "if this was just",
        "the records",
        "the paperwork",
        "official history",
        "accepted view",
        "mainstream view"
    ]

    for p in patterns:
        if p in lower:
            phrases.append(p)

    return phrases


def get_ending_rule(memory):
    recent_endings = memory.get("recent_endings", [])
    recent_question_count = sum(
        1 for e in recent_endings[-3:]
        if e.strip().endswith("?")
    )

    if recent_question_count >= 1:
        return "Do not end this section with a question. End with a quiet statement, reveal, or transition."
    
    return "You may end with a question only if it opens a genuinely new idea."


def update_memory(memory, section, text):
    memory["used_card_ids"].extend(section.get("card_ids", []))
    memory["used_novelty_groups"].extend(section.get("novelty_groups_used", []))

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    if paragraphs:
        memory["recent_openings"].append(paragraphs[0][:180])
        memory["recent_endings"].append(paragraphs[-1][:180])

    memory["recent_openings"] = memory["recent_openings"][-5:]
    memory["recent_endings"] = memory["recent_endings"][-5:]

    phrases = extract_key_phrases(text)
    memory["used_phrases"].extend(phrases)
    memory["used_phrases"] = list(dict.fromkeys(memory["used_phrases"]))[-60:]

    questions = re.findall(r"[^.?!]*\?", text)
    memory["used_questions"].extend([q.strip() for q in questions])
    memory["used_questions"] = memory["used_questions"][-20:]

    return memory


# =========================
# RESUME LOGIC (NEW)
# =========================


def fetch_transcript_supadata(video_url: str) -> str:
    try:
        transcript = supadata_client.transcript(
            url=video_url,
            lang="en",
            text=True,
            mode="auto"
        )

        # Immediate result
        if hasattr(transcript, "content"):
            return transcript.content.strip()

        # Async job (rare for YT, but safe)
        print(f"⏳ Transcript job started: {transcript.job_id}")
        return ""

    except Exception as e:
        print(f"❌ Supadata transcript error: {e}")
        return ""

# =========================
# STEP 1: VIDEO METADATA
# =========================
print("\n🔍 Fetching video metadata...")


VIDEO_SLUG = os.environ.get("VIDEO_SLUG")
BASE_DIR = Path("out_sequential") / VIDEO_SLUG
REF_DIR = BASE_DIR / "reference"
PLAN_DIR = BASE_DIR / "planning"

BASE_DIR.mkdir(parents=True, exist_ok=True)
REF_DIR.mkdir(exist_ok=True)
PLAN_DIR.mkdir(exist_ok=True)

info = None
video_id = None

if SEED_MODE == "youtube" and VIDEO_LINK:
    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
        info = ydl.extract_info(VIDEO_LINK, download=False)

    VIDEO_TITLE = info["title"]
    video_id = info["id"]

else:
    VIDEO_TITLE = os.environ["VIDEO_TITLE"]


VIDEO_SLUG = os.environ.get("VIDEO_SLUG")

print(f"🧪 SEED_MODE = {SEED_MODE}")
print(f"🧪 VIDEO_TITLE = {VIDEO_TITLE}")

print(f"🎥 Title: {VIDEO_TITLE}")

# =========================
# STEP 2: FOLDERS
# =========================

transcript_path = REF_DIR / "transcript_raw.txt"
notes_path = REF_DIR / "knowledge_notes.txt"

script_path = BASE_DIR / "script.txt"

log_path = BASE_DIR / "script.log"

def log(msg: str):
    timestamp = time.strftime("%H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(line + "\n")

# =========================
# STEP 3: TRANSCRIPT (OFFLINE ONLY)
# =========================


raw_text = ""

# ✅ If transcript already exists, reuse it
if file_has_content(transcript_path, min_bytes=500):
    print("⏭ Transcript already exists — skipping fetch")
    raw_text = read_text(transcript_path)

else:
    if SEED_MODE == "youtube" and video_id:
        clean_url = f"https://www.youtube.com/watch?v={video_id}"
        print("🧾 Fetching transcript via Supadata...")
        raw_text = fetch_transcript_supadata(clean_url)

    if not raw_text.strip():
        print("⚠️ No transcript found — using title-based seed")
        raw_text = VIDEO_TITLE

    print(f"🧾 Transcript word count: {len(raw_text.split())}")

    # 🔒 HARD STOP — prevent title-only generation
    if SEED_MODE == "youtube" and raw_text.strip() == VIDEO_TITLE.strip():
        raise RuntimeError("❌ Transcript unavailable — aborting run to prevent title-only generation")

    transcript_path.write_text(raw_text, encoding="utf-8")
    print("✅ Transcript saved")

    

    # =========================
# NEW: GENERATE INTRO BASED ON TITLE USING YOUR TEMPLATE
# =========================
if not script_path.exists() or script_path.stat().st_size < 200:
    print("📝 Creating intro using OpenAI...")

    intro_template = (
        "Hey everyone, welcome back to Try Not To Sleep — I’m your host, Ethan Brooks, "
        "and as always, we’re here with another calm, slightly boring story from history to help you unwind. "
        "Tonight, we will be talking about the story of TITLE_PLACEHOLDER. "
        "Alright, get comfortable… and let’s see how far you make it before you fall asleep."
    )

    intro_messages = [
        {"role": "system", "content": SYSTEM_VOICE},
        {"role": "user", "content": f"""
Merge this title into the template naturally and creatively.

Title:
{VIDEO_TITLE}

Template:
{intro_template}

Rules:
- Keep same meaning and flow
- Replace TITLE_PLACEHOLDER with a natural rephrase of the title
- No promotions, no subscribe or sponsorship lines
- No ambience, no poetic wording
- Be creative and curiosity-driven
- Return only one paragraph
"""}
    ]

    intro_resp = safe_chat(intro_messages, temperature=0.7)
    intro_text = intro_resp.choices[0].message.content.strip()

    script_path.write_text(intro_text + "\n\n", encoding="utf-8")
    print("✅ Intro saved to script.txt")
else:
    print("⏭ Intro already exists — skipping intro generation")

# =========================
# STEP 4: COMPRESS NOTES (RESUME-SAFE)
# =========================

if file_has_content(notes_path, min_bytes=300):
    print("⏭ Story cards already exist — skipping card generation")
    knowledge_notes = read_text(notes_path)

    try:
        story_cards = json.loads(knowledge_notes)
    except Exception:
        raise RuntimeError("Existing knowledge_notes.txt is not valid JSON story cards. Delete it and rerun.")

else:
    chunks = list(chunk_text(raw_text, TRANSCRIPT_CHUNK_WORDS))
    sampled = chunks  # you chose full, not sampled
    notes = []

    for i, chunk in enumerate(sampled, 1):
        print(f"🧠 Notes {i}/{len(sampled)}")

        prompt = f"""
You are preparing material for a long-form YouTube documentary script.

Extract ATOMIC STORY CARDS from the source text.

An atomic story card is ONE unique story element. It can be:
- a fact
- a document
- an event
- a contradiction
- a mainstream explanation
- a skeptical objection
- a visual scene
- a consequence
- a turning point
- a mystery question
- a character or institution
- a key quote or phrase
- a final implication

Return VALID JSON only.

Each card must have:
- id: short snake_case id
- card_type: one of ["fact", "context", "claim", "contradiction", "objection", "turning_point", "consequence", "visual", "question", "ending"]
- content: the specific idea in one or two sentences
- narrative_value: why this matters to the story
- keywords: 3-8 important keywords
- novelty_group: a short label for duplicate detection
- strength: 1-5, where 5 is strongest
- uncertainty: one of ["documented", "claimed", "interpreted", "speculative"]
- can_repeat: false unless it is core context
- best_position: one of ["opening", "early", "middle", "late", "ending"]

Rules:
- Do not create multiple cards for the same idea.
- If two ideas are similar, put them under the same novelty_group.
- Do not create generic filler.
- Do not create repeated questions.
- Keep every card concrete and useful for narration.
- Separate evidence from interpretation.
- Do not invent new information.
- Return JSON array only. No markdown.

SOURCE TEXT:
{chunk}
""".strip()


        out = ollama_generate(prompt, temperature=0.1)

        try:
            cards = json.loads(extract_json_array(out))
            notes.extend(cards)
        except Exception as e:
            print(f"⚠️ Card extraction failed on chunk {i}: {e}")

        
        time.sleep(COMPRESS_SLEEP)

    story_cards = merge_duplicate_cards(notes)
    knowledge_notes = json.dumps(story_cards, indent=2)
    notes_path.write_text(knowledge_notes, encoding="utf-8")
    print("✅ Knowledge notes saved")


# =========================
# =========================
# STEP 5: STORY SPINE
# =========================

story_spine_path = PLAN_DIR / "story_spine.json"


def safe_text(value, max_len=90):
    value = str(value or "").strip()
    value = re.sub(r"[\n\r\t|]+", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value[:max_len].strip()


def generate_story_spine(story_cards, section_count, max_retries=5):
    """
    Deterministic story spine builder.
    No Ollama. No JSON generation. No pipe parsing.
    Uses story card metadata to create a non-repeating section plan.
    """

    function_flow = [
        "cold_open",
        "setup",
        "context",
        "normal_explanation",
        "first_contradiction",
        "evidence_reveal",
        "pattern_expansion",
        "technical_breakdown",
        "skeptical_challenge",
        "turning_point",
        "consequence",
        "moral_reframe",
        "final_interpretation",
        "haunting_close"
    ]

    if section_count <= len(function_flow):
        selected_functions = function_flow[:section_count]
        selected_functions[-1] = "haunting_close"
    else:
        selected_functions = function_flow[:]
        while len(selected_functions) < section_count:
            selected_functions.insert(-3, "evidence_reveal")

    def card_score(card):
        strength = int(card.get("strength", 3) or 3)
        pos = str(card.get("best_position", "")).lower()

        pos_bonus = {
            "opening": 3,
            "early": 2,
            "middle": 1,
            "late": 2,
            "ending": 3
        }.get(pos, 0)

        return strength + pos_bonus

    cards = sorted(story_cards, key=card_score, reverse=True)

    def cards_for_position(position_name):
        position_name = position_name.lower()
        exact = [c for c in cards if str(c.get("best_position", "")).lower() == position_name]
        return exact if exact else cards

    used_ids = set()
    used_groups = set()
    sections = []

    for idx in range(section_count):
        section_number = idx + 1
        story_function = selected_functions[idx]

        if story_function in {"cold_open", "setup"}:
            pool = cards_for_position("opening") + cards_for_position("early")
        elif story_function in {"moral_reframe", "final_interpretation", "haunting_close"}:
            pool = cards_for_position("ending") + cards_for_position("late")
        elif story_function in {"turning_point", "consequence"}:
            pool = cards_for_position("late") + cards_for_position("middle")
        else:
            pool = cards_for_position("middle") + cards_for_position("early") + cards

        chosen = []

        for card in pool:
            cid = card.get("id", "")
            group = card.get("novelty_group", cid)

            if not cid:
                continue

            if cid in used_ids:
                continue

            if group in used_groups and len(chosen) == 0:
                continue

            chosen.append(card)

            if len(chosen) >= 2:
                break

        if not chosen:
            for card in cards:
                cid = card.get("id", "")
                if cid and cid not in used_ids:
                    chosen.append(card)
                    break

        if not chosen and cards:
            chosen.append(cards[idx % len(cards)])

        for card in chosen:
            used_ids.add(card.get("id", ""))
            used_groups.add(card.get("novelty_group", card.get("id", "")))

        card_ids = [safe_text(c.get("id", ""), 80) for c in chosen]
        novelty_groups = [safe_text(c.get("novelty_group", c.get("id", "")), 80) for c in chosen]

        main_content = safe_text(chosen[0].get("content", "new evidence") if chosen else "new evidence", 120)
        main_group = safe_text(novelty_groups[0] if novelty_groups else "new idea", 80)

        title_map = {
            "cold_open": "The First Strange Detail",
            "setup": "The Normal Explanation",
            "context": "The World Around the Claim",
            "normal_explanation": "The Explanation That Almost Works",
            "first_contradiction": "The Detail That Breaks the Pattern",
            "evidence_reveal": "The Next Piece of Evidence",
            "pattern_expansion": "The Pattern Gets Wider",
            "technical_breakdown": "The Numbers and the Logistics",
            "skeptical_challenge": "The Strongest Objection",
            "turning_point": "The Moment the Story Changes",
            "consequence": "What the Change Left Behind",
            "moral_reframe": "What Inhuman Really Means",
            "final_interpretation": "The Final Reading",
            "haunting_close": "The Door That Stays Closed"
        }

        title = title_map.get(story_function, "The Next Clue")

        section = {
            "section_number": section_number,
            "title": title,
            "story_function": story_function,
            "card_ids": card_ids,
            "novelty_groups_used": novelty_groups,
            "emotional_beat": {
                "cold_open": "curiosity",
                "setup": "orientation",
                "context": "grounding",
                "normal_explanation": "reasonable doubt",
                "first_contradiction": "unease",
                "evidence_reveal": "discovery",
                "pattern_expansion": "escalation",
                "technical_breakdown": "precision",
                "skeptical_challenge": "credibility",
                "turning_point": "shift",
                "consequence": "weight",
                "moral_reframe": "reflection",
                "final_interpretation": "quiet realization",
                "haunting_close": "unresolved silence"
            }.get(story_function, "curiosity"),
            "viewer_question_before": f"What does {main_group} change?",
            "viewer_question_after": f"Where does {main_group} lead next?",
            "forbidden_repeats": list(used_groups)[-6:],
            "required_new_information": main_content
        }

        sections.append(section)

    return sections





if story_spine_path.exists() and story_spine_path.stat().st_size > 100:
    try:
        story_spine = json.loads(story_spine_path.read_text(encoding="utf-8"))
        print("✅ Existing story spine loaded")
    except Exception as e:
        print(f"⚠️ Existing story spine is invalid: {e}")
        story_spine_path.unlink()
        story_spine = None
else:
    story_spine = None


if story_spine is None:
    SECTION_COUNT = choose_section_count(story_cards, TARGET_MINUTES)
    print(f"📌 Chosen section count: {SECTION_COUNT}")

    story_spine = generate_story_spine(story_cards, SECTION_COUNT)

    story_spine_path.write_text(
        json.dumps(story_spine, indent=2),
        encoding="utf-8"
    )

    print("✅ Story spine saved")
# =========================
# STEP 6: WORD BUDGET
# =========================
TOTAL_WORDS = TARGET_MINUTES * WPM
SECTION_COUNT = len(story_spine)

WORDS_PER_SECTION = TOTAL_WORDS // SECTION_COUNT
WORDS_PER_SECTION = max(320, min(WORDS_PER_SECTION, 520))

print(f"\n📊 Target words: {TOTAL_WORDS}")
print(f"📊 Sections: {SECTION_COUNT}")
print(f"📊 Words per section: ~{WORDS_PER_SECTION}")


WHYFILES_PRIMER = """
Cadence reference. Do not copy wording, only pacing and tension.

Start with a familiar idea.
Then introduce a detail that feels slightly off.
Let the explanation unfold naturally.
Acknowledge uncertainty when needed.
Do not resolve every mystery too quickly.
End sections with variety: sometimes a question, sometimes a quiet reveal, sometimes a transition.
""".strip()

messages = [
    {"role": "system", "content": SYSTEM_VOICE},
    {"role": "system", "content": RETENTION_STYLE},
    {"role": "system", "content": WHYFILES_PRIMER},
    {"role": "user", "content": "Story cards reference:\n" + json.dumps(story_cards, indent=2)},
]

def get_completed_sections(script_path: Path):
    """
    Finds completed sections in script.txt.

    Looks for:
    // SECTION 1: Title
    // SECTION 2: Title
    """
    if not script_path.exists():
        return set()

    text = script_path.read_text(encoding="utf-8", errors="ignore")
    completed = set()

    for line in text.splitlines():
        line = line.strip()

        if line.startswith("// SECTION "):
            try:
                section_num = int(
                    line.replace("// SECTION ", "").split(":")[0].strip()
                )
                completed.add(section_num)
            except Exception:
                continue

    return completed


def load_existing_sections(script_path: Path):
    """
    Loads already-written section bodies from script.txt.

    Returns:
    {
        1: "section text...",
        2: "section text..."
    }
    """
    if not script_path.exists():
        return {}

    text = script_path.read_text(encoding="utf-8", errors="ignore")

    pattern = r"// SECTION\s+(\d+):[^\n]*\n\n(.*?)(?=\n\n// SECTION\s+\d+:|\Z)"
    matches = re.findall(pattern, text, flags=re.S)

    sections = {}

    for num, body in matches:
        sections[int(num)] = body.strip()

    return sections
# =========================
# STEP 7: WRITE SCRIPT (RESUMABLE)
# =========================

completed_sections = get_completed_sections(script_path)
existing_sections = load_existing_sections(script_path)

log(f"RESUME → completed sections: {sorted(completed_sections)}")

used_memory = {
    "used_card_ids": [],
    "used_novelty_groups": [],
    "used_phrases": [],
    "used_objections": [],
    "used_questions": [],
    "recent_openings": [],
    "recent_endings": []
}

previous_sections = []

# Rebuild memory from already-written sections
for section in story_spine:
    section_number = int(section["section_number"])

    if section_number in existing_sections:
        old_text = existing_sections[section_number]
        previous_sections.append(old_text)
        used_memory = update_memory(used_memory, section, old_text)

# =========================
# STEP 7: WRITE SCRIPT WITH STORY MEMORY
# =========================


def get_cards_for_section(section, story_cards):
    ids = set(section.get("card_ids", []))
    return [c for c in story_cards if c.get("id") in ids]


def build_section_prompt(section, assigned_cards, used_memory, words_per_section, bridge, ending_rule):
    return f"""
Write the next section of a long-form investigative YouTube narration.

SECTION PLAN:
{json.dumps(section, indent=2)}

ASSIGNED STORY CARDS:
{json.dumps(assigned_cards, indent=2)}

PREVIOUS ENDING:
{bridge}

USED MEMORY:
{json.dumps(used_memory, indent=2)}

ENDING RULE:
{ending_rule}

HARD RULES:
- Write narration only.
- No headings.
- Do not restart the story.
- Assume the viewer remembers previous sections.
- Use only the assigned story cards.
- Mention old ideas only in one short sentence if needed for continuity.
- This section must add the required_new_information from the section plan.
- Do not repeat used phrases, used objections, or used question endings.
- Do not use the same opening style as the previous section.
- Do not end with a question if the ending rule forbids it.
- Do not force skepticism unless this section is a skeptical_challenge.
- Do not use generic mystery filler like:
  "something does not sit right",
  "the records do not add up",
  "what were they hiding",
  "the silence is louder than the evidence",
  unless those exact ideas are assigned to this section.
- Each paragraph must either reveal, clarify, complicate, transition, or reflect.
- If you are tempted to repeat an older point, move forward instead.
- Do not keep repeating the core premise after it has already been established.
- If the main mystery was already explained earlier, focus on the new implication of this section.
- Frame extraordinary or uncertain claims carefully using phrases like “according to the claim,” “the source suggests,” “if this interpretation is accurate,” “some researchers argue,” or “the story says.”
- Do not present speculative claims as confirmed fact unless the assigned story card marks them as documented.
- Each section must introduce a new angle, consequence, contradiction, source, character, or question.

STYLE:
- Calm investigative narrator.
- Simple spoken language.
- Sleep-friendly pacing.
- Mysterious but not overly dramatic.
- Not academic.
- Not repetitive.
- Short paragraphs.
- Avoid too many rhetorical questions.

TARGET:
- Around {words_per_section} words.

Return only narration.
""".strip()


def rewrite_repetitive_section(text, section, assigned_cards, used_memory, score):
    rewrite_prompt = f"""
Rewrite this section because it is too similar to earlier narration.

Similarity score: {score}

SECTION PLAN:
{json.dumps(section, indent=2)}

ASSIGNED STORY CARDS:
{json.dumps(assigned_cards, indent=2)}

CURRENT DRAFT:
{text}

USED MEMORY:
{json.dumps(used_memory, indent=2)}

Rewrite rules:
- Keep the same section purpose.
- Use assigned cards only.
- Add a new angle, scene, explanation, or transition.
- Remove repeated wording and repeated argument structure.
- Do not repeat the same objection.
- Do not end with a question if recent endings already used questions.
- Make the section feel like forward movement.
- Return only rewritten narration.
""".strip()

    resp = safe_chat(messages + [{"role": "user", "content": rewrite_prompt}], temperature=0.55)
    return hard_cleanup(resp.choices[0].message.content)



mode = "a" if script_path.exists() else "w"

with script_path.open(mode, encoding="utf-8") as f:
    if mode == "w":
        f.write(
            "Hey everyone, welcome back to Try Not To Sleep — I’m your host, Ethan Brooks, "
            "and as always, we’re here with another calm, slightly boring story from history "
            "to help you unwind.\n\n"
            f"Tonight, we will be talking about the story of {VIDEO_TITLE}.\n\n"
            "Alright, get comfortable… and let’s see how far you make it before you fall asleep.\n\n"
        )

    for section in story_spine:
        section_number = int(section["section_number"])

        if section_number in completed_sections:
            log(f"SKIP → Section {section_number} already completed")
            continue

        assigned_cards = get_cards_for_section(section, story_cards)

        if not assigned_cards:
            log(f"WARNING → No assigned cards for section {section_number}")

        bridge = extract_last_sentences(previous_sections[-1], 2) if previous_sections else ""
        ending_rule = get_ending_rule(used_memory)

        prompt = build_section_prompt(
            section=section,
            assigned_cards=assigned_cards,
            used_memory=used_memory,
            words_per_section=WORDS_PER_SECTION,
            bridge=bridge,
            ending_rule=ending_rule
        )

        log(f"GENERATING → Section {section_number}: {section['title']}")

        try:
            resp = safe_chat(messages + [{"role": "user", "content": prompt}], temperature=0.45)
            text = hard_cleanup(resp.choices[0].message.content)

            word_count = len(text.split())
            log(f"DONE → Section {section_number} | words={word_count}")

            if word_count < MIN_SECTION_WORDS:
                raise RuntimeError(f"Section too short: {section_number}")

            is_repetitive, score = repetition_gate(text, previous_sections)

            if is_repetitive:
                log(f"REWRITE → Section {section_number} repetition score={score:.2f}")
                text = rewrite_repetitive_section(
                    text=text,
                    section=section,
                    assigned_cards=assigned_cards,
                    used_memory=used_memory,
                    score=score
                )

        except Exception as e:
            log(f"CRASH → Section {section_number} | ERROR: {str(e)}")
            raise

        f.write(f"// SECTION {section_number}: {section['title']}\n\n{text}\n\n")
        f.flush()

        previous_sections.append(text)
        used_memory = update_memory(used_memory, section, text)

        size = script_path.stat().st_size
        log(f"FILE SIZE → {size} bytes")

        time.sleep(WRITE_SLEEP)

print("\n🎉 DONE")
log("SCRIPT COMPLETE")
print(f"📄 Script written → {script_path}")