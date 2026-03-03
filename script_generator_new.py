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
TARGET_MINUTES = 70
WPM = 123

CHAPTER_COUNT = 12
MIN_SUBS_PER_CHAPTER = 3
MAX_SUBS_PER_CHAPTER = 4

TRANSCRIPT_CHUNK_WORDS = 1400
TRANSCRIPT_SAMPLE_TARGET = 16

COMPRESS_SLEEP = 0.25
WRITE_SLEEP = 0.08

MIN_SECTION_WORDS = 120
MIN_SCRIPT_BYTES = 800

BRIDGE_SENTENCES = 2

MODEL = "gpt-4.1"
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
supadata = "sd_87a03234759b362ae7176eccdb2b0c9f"

supadata_client = Supadata(api_key=supadata)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")


def ollama_generate(prompt: str, temperature: float = 0.2, timeout: int = 180) -> str:
    r = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "temperature": temperature,
            "stream": False,
        },
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json().get("response", "").strip()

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
    You are writing in a Why-Files-like storytelling style: fast clarity, constant curiosity, and skeptical balance.

    CORE RHYTHM:
    - Explain the mainstream idea briefly.
    - Hit a contradiction/anomaly.
    - Offer an alternative explanation.
    - Give a credibility anchor.
    - Then end with a new question that pulls forward.

    CADENCE (MANDATORY):
    - Write in short paragraphs (2–4 sentences).
    - Include 3–6 standalone punch lines (one-sentence paragraphs) per section.
    - Use turn-words constantly: but, except, however, so, then, now.

    HOST SIGNPOSTING (ALLOWED):
    - Allowed: “Here’s the thing.” “Hold that thought.” “Now watch what happens next.”
    - Forbidden: “In this video…” “Today we’re going to…” “Smash like…”

    SKEPTICISM (MANDATORY):
    - Include one “reality check” paragraph per section:
    - State the strongest mainstream objection in one sentence.
    - Address it in 1–2 sentences.
    - Clearly label uncertainty:
    - “documented” vs “claimed” vs “interpreted”.

    CREDIBILITY:
    - For any specific claim, include at least one anchor:
    - year, place, institution, named expert + role, mission/study, excavation.

    NO-GOS:
    - No long academic sentences.
    - No big blocks of text.
    - No repetition.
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

# =========================
# RESUME LOGIC (NEW)
# =========================
def get_resume_position(script_path: Path, outline: dict):
    if not script_path.exists():
        return 0, 0

    text = script_path.read_text(encoding="utf-8")
    if not text.strip():
        return 0, 0

    completed = []
    for line in text.splitlines():
        if line.startswith("// "):
            completed.append(line.replace("// ", "").strip())

    if not completed:
        return 0, 0

    flat = []
    for ch_title, subs in outline.items():
        for sub in subs:
            flat.append((ch_title, sub))

    last_done = completed[-1]

    for i, (_, sub) in enumerate(flat):
        if sub == last_done:
            next_i = i + 1
            count = 0
            for ch_idx, (_, subs) in enumerate(outline.items()):
                for sub_idx, _ in enumerate(subs):
                    if count == next_i:
                        return ch_idx, sub_idx
                    count += 1

    return 0, 0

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
outline_path = PLAN_DIR / "outline.json"
script_path = BASE_DIR / "script.txt"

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
    print("⏭ Knowledge notes already exist — skipping notes generation")
    knowledge_notes = read_text(notes_path)

else:
    chunks = list(chunk_text(raw_text, TRANSCRIPT_CHUNK_WORDS))
    sampled = chunks  # you chose full, not sampled
    notes = []

    for i, chunk in enumerate(sampled, 1):
        print(f"🧠 Notes {i}/{len(sampled)}")

        prompt = f"""
You are extracting research notes for an investigative YouTube script.

Extract FOUR TYPES of notes from the text below.

FORMAT:
- Prefix each bullet with one of these labels:
  FACT:
  MAINSTREAM:
  ANOMALY:
  OBJECTION:
  QUESTION:

DEFINITIONS:
FACT: Verifiable data (names, dates, places, excavations, texts)
MAINSTREAM: Accepted academic explanation
ANOMALY: Something that contradicts or strains the mainstream view
OBJECTION: Skeptical counter-argument or limitation
QUESTION: What remains unexplained or unresolved

RULES:
- Bullet points only
- Each bullet max 14 words
- Do NOT invent information
- Keep original wording when possible
- It is OK if some sections have no OBJECTION or QUESTION

TEXT:
{chunk}
""".strip()


        out = ollama_generate(prompt, temperature=0.1)
        notes.append(out)
        time.sleep(COMPRESS_SLEEP)

    knowledge_notes = "\n".join(notes).strip()
    notes_path.write_text(knowledge_notes, encoding="utf-8")
    print("✅ Knowledge notes saved")


# =========================
# NEW: GENERATE INTRO BASED ON NOTES USING TEMPLATE (APPEND ONLY)
# =========================
def create_intro(title: str, notes: str) -> str:
    intro_template = (
        "Hey everyone, welcome back to Try Not To Sleep — I’m your host, Ethan Brooks, "
        "and as always, we’re here with another calm, slightly boring story from history to help you unwind. "
        "Tonight, we will be talking about the story of TITLE_PLACEHOLDER. "
        "Alright, get comfortable… and let’s see how far you make it before you fall asleep."
    )

    messages = [
        {"role": "system", "content": SYSTEM_VOICE},
        {"role": "user", "content": f"""
Rewrite this into a natural YouTube intro using the template provided.

Template:
{intro_template}

Video title:
{title}

Factual notes:
{notes}

Rules:
- Keep same meaning and flow
- Replace TITLE_PLACEHOLDER with a natural rephrase of the title
- No promotions, no CTAs, no channel ads
- No ambience, no commands
- Be creative
- Return one paragraph only
"""}
    ]

    resp = safe_chat(messages, temperature=0.6)
    intro = resp.choices[0].message.content.strip()
    return intro


# =========================
# STEP 5: OUTLINE
# =========================
if outline_path.exists():
    outline = json.loads(outline_path.read_text(encoding="utf-8"))
    # 🔧 FIX OUTLINE SHAPE (flatten nested lists)
    fixed_outline = {}

    for chapter, subs in outline.items():
        flat_subs = []
        for s in subs:
            if isinstance(s, list):
                flat_subs.extend(s)
            else:
                flat_subs.append(s)
        fixed_outline[chapter] = flat_subs

    outline = fixed_outline
else:
    prompt = f"""
    Create a scene outline for a Why-Files-like YouTube episode.

    Notes:
    {knowledge_notes}

    Rules:
    - {CHAPTER_COUNT} chapters
    - Each chapter has {MIN_SUBS_PER_CHAPTER}–{MAX_SUBS_PER_CHAPTER} subchapters
    - Scene-based titles, not academic headings
    - Each title should sound like a mystery beat (curiosity driven, not clickbait)
    - Output must be valid JSON only:
    {{ "Chapter Title": ["Sub 1", "Sub 2", "Sub 3"] }}
    """.strip()




    raw = ollama_generate(prompt, temperature=0.2)
    outline = json.loads(extract_json_object(raw))
    # 🔧 FIX OUTLINE SHAPE (flatten nested lists)
    fixed_outline = {}

    for chapter, subs in outline.items():
        flat_subs = []
        for s in subs:
            if isinstance(s, list):
                flat_subs.extend(s)
            else:
                flat_subs.append(s)
        fixed_outline[chapter] = flat_subs

    outline = fixed_outline

    outline_path.write_text(json.dumps(outline, indent=2), encoding="utf-8")

# =========================
# STEP 6: WORD BUDGET
# =========================
TOTAL_WORDS = TARGET_MINUTES * WPM
SUBCOUNT = sum(len(v) for v in outline.values())
WORDS_PER_SUB = TOTAL_WORDS // SUBCOUNT
# Allow long-form narration
WORDS_PER_SUB = TOTAL_WORDS // SUBCOUNT
WORDS_PER_SUB = max(450, min(WORDS_PER_SUB, 900))

print(f"\n📊 Target words: {TOTAL_WORDS}")
print(f"📊 Subchapters: {SUBCOUNT}")
print(f"📊 Words per subchapter: ~{WORDS_PER_SUB}")

# =========================
# STEP 7: WRITE SCRIPT (RESUMABLE)
# =========================
resume_ch, resume_sub = get_resume_position(script_path, outline)
print(f"🔁 Resuming from chapter {resume_ch + 1}, subchapter {resume_sub + 1}")


WHYFILES_PRIMER = """
Cadence example (do NOT copy words, copy rhythm):

Most people think X is simple.
But it isn’t.

Here’s the thing.
The numbers don’t match.

Mainstream explanation: X happened because Y.
Except Y fails when you look at Z.

So what’s going on?
One possibility is A.

Reality check: Critics say A is impossible because B.
That’s fair—but B doesn’t explain C.

And that leaves one question…
""".strip()

messages = [
    {"role": "system", "content": SYSTEM_VOICE},
    {"role": "system", "content": RETENTION_STYLE},
    {"role": "system", "content": WHYFILES_PRIMER},
    {"role": "user", "content": "Background notes (reference only):\n" + knowledge_notes},
]


last_section_text = ""

mode = "a" if script_path.exists() else "w"
with script_path.open(mode, encoding="utf-8") as f:
    if mode == "w":
        f.write(
            "Hey everyone, welcome back to Try Not To Sleep — I’m your host, Ethan Brooks,\n"
            "and as always, we’re here with another calm, slightly boring story from history\n"
            "to help you unwind.\n\n"
            f"Tonight, we will be talking about the story of {VIDEO_TITLE}.\n\n"
            "Alright, get comfortable… and let’s see how far you make it before you fall asleep.\n\n"
        )

    for ch_idx, (chapter, subs) in enumerate(outline.items()):
        if ch_idx < resume_ch:
            continue

        f.write(f"# {chapter}\n\n")
        print(f"\n📖 {chapter}")

        for sub_idx, sub in enumerate(subs):
            if ch_idx == resume_ch and sub_idx < resume_sub:
                continue

            bridge = extract_last_sentences(last_section_text, BRIDGE_SENTENCES)

            is_first_section = (ch_idx == 0 and sub_idx == 0)

            prompt = f"""
            Continue smoothly from the previous ending:
            "{bridge}"

            Write the next section titled "{sub}".

            GLOBAL RULES:
            - Return narration only (no headings).
            - Short paragraphs (2–4 sentences).
            - Add 3–6 one-sentence punch lines separated as their own paragraphs.
            - Use turn-words frequently: but, except, however, so, then, now.
            - No “In this video” / no CTAs / no sponsor talk.

            OPENING:
            - If this is the first section: start with a cold open in the first 2–4 lines.
            - Otherwise: start with a mini-hook (1–2 lines) that creates curiosity.

            STORY LOOP (must include at least once):
            (mainstream idea) → (anomaly) → (alternative) → (credibility anchor) → (new question)

            SKEPTICISM (required):
            - Add a “reality check” paragraph near the end:
            - Strongest objection (1 sentence)
            - Your response (1–2 sentences)

            ENDING:
            - End with 1–2 lines that tease the next section with an unresolved question.

            TARGET:
            - ~{WORDS_PER_SUB} words.

            Return only narration text.
            """.strip()

            print(f"✍️ {sub}")
            resp = safe_chat(messages + [{"role": "user", "content": prompt}], temperature=0.45)
            text = hard_cleanup(resp.choices[0].message.content)

            if len(text.split()) < MIN_SECTION_WORDS:
                raise RuntimeError(f"Section too short: {sub}")

            f.write(f"// {sub}\n\n{text}\n\n")
            f.flush()
            messages.append({"role": "assistant", "content": text})
            last_section_text = text
            time.sleep(WRITE_SLEEP)

print("\n🎉 DONE")
print(f"📄 Script written → {script_path}")
