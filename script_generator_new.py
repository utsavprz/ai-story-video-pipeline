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

CHAPTER_COUNT = 10
MIN_SUBS_PER_CHAPTER = 3
MAX_SUBS_PER_CHAPTER = 3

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

def normalize_outline(outline: dict) -> dict:
    fixed_outline = {}

    for chapter, subs in outline.items():
        flat_subs = []
        for s in subs:
            if isinstance(s, list):
                flat_subs.extend(s)
            else:
                flat_subs.append(s)

        chapter = str(chapter).strip()
        flat_subs = [str(x).strip() for x in flat_subs if str(x).strip()]
        fixed_outline[chapter] = flat_subs

    return fixed_outline


def validate_outline(outline: dict):
    if not isinstance(outline, dict):
        raise RuntimeError("Outline must be a JSON object")

    if len(outline) != CHAPTER_COUNT:
        raise RuntimeError(
            f"Invalid outline: expected {CHAPTER_COUNT} chapters, got {len(outline)}"
        )

    seen_chapters = set()

    for chapter, subs in outline.items():
        if not chapter or chapter.lower() in {"chapter title", "untitled", "chapter"}:
            raise RuntimeError(f"Invalid outline: bad chapter title '{chapter}'")

        if chapter in seen_chapters:
            raise RuntimeError(f"Invalid outline: duplicate chapter title '{chapter}'")
        seen_chapters.add(chapter)

        if not isinstance(subs, list):
            raise RuntimeError(f"Invalid outline: '{chapter}' does not contain a list")

        if not (MIN_SUBS_PER_CHAPTER <= len(subs) <= MAX_SUBS_PER_CHAPTER):
            raise RuntimeError(
                f"Invalid outline: '{chapter}' has {len(subs)} subchapters"
            )

        seen_subs = set()
        for sub in subs:
            if not sub or sub.lower() in {"sub 1", "sub 2", "sub 3", "title"}:
                raise RuntimeError(
                    f"Invalid outline: '{chapter}' contains bad subchapter '{sub}'"
                )
            if sub in seen_subs:
                raise RuntimeError(
                    f"Invalid outline: '{chapter}' has duplicate subchapter '{sub}'"
                )
            seen_subs.add(sub)


def generate_valid_outline(knowledge_notes: str, max_retries: int = 6) -> dict:
    last_error = None

    for attempt in range(1, max_retries + 1):
        prompt = f"""
Create a scene outline for a Why-Files-like YouTube episode.

Notes:
{knowledge_notes}

HARD REQUIREMENTS:
- Return VALID JSON only
- Exactly {CHAPTER_COUNT} chapters
- Each chapter must have exactly {MIN_SUBS_PER_CHAPTER} subchapters
- Every chapter title must be unique
- Every subchapter title must be unique within its chapter
- Do NOT use placeholder names like "Chapter Title", "Chapter 1", "Sub 1"
- Scene-based titles only
- Curiosity-driven, not clickbait

REQUIRED JSON SHAPE:
{{
  "Chapter title 1": ["Sub title 1", "Sub title 2", "Sub title 3"],
  "Chapter title 2": ["Sub title 1", "Sub title 2", "Sub title 3"]
}}

Return JSON only. No explanation. No markdown.
""".strip()

        try:
            raw = ollama_generate(prompt, temperature=0.2)
            outline = json.loads(extract_json_object(raw))
            outline = normalize_outline(outline)
            validate_outline(outline)
            return outline
        except Exception as e:
            last_error = e
            print(f"⚠️ Outline attempt {attempt}/{max_retries} failed: {e}")
            time.sleep(1.5 * attempt)

    raise RuntimeError(
        f"Failed to generate valid outline after {max_retries} attempts: {last_error}"
    )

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

Extract detailed research notes for a long-form investigative YouTube documentary.
These notes will be used to generate a 50-minute script, so they must be rich and expanded.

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
- Each note must be 2–4 sentences.
- Do NOT write short bullets.
- Expand the meaning and narrative importance of each point.
- Keep facts separate from interpretation.
- Do NOT invent information.
- Preserve names, dates, places, numbers, and unusual wording.
- If evidence is weak or unclear, say that clearly.
- Include enough detail for a long-form documentary script.
- Avoid generic filler.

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
    outline = normalize_outline(outline)

    try:
        validate_outline(outline)
        print("✅ Existing outline is valid")
    except Exception as e:
        print(f"⚠️ Existing outline invalid: {e}")
        print("♻️ Regenerating outline...")
        outline = generate_valid_outline(knowledge_notes)
        outline_path.write_text(json.dumps(outline, indent=2), encoding="utf-8")
        print("✅ New valid outline saved")
else:
    outline = generate_valid_outline(knowledge_notes)
    outline_path.write_text(json.dumps(outline, indent=2), encoding="utf-8")
    print("✅ Valid outline saved")

# =========================
# STEP 6: WORD BUDGET
# =========================
TOTAL_WORDS = TARGET_MINUTES * WPM
SUBCOUNT = sum(len(v) for v in outline.values())

expected_subcount = CHAPTER_COUNT * MIN_SUBS_PER_CHAPTER
if SUBCOUNT != expected_subcount:
    raise RuntimeError(
        f"Outline mismatch: expected {expected_subcount} total subchapters, got {SUBCOUNT}"
    )

WORDS_PER_SUB = TOTAL_WORDS // SUBCOUNT

# Allow long-form narration
WORDS_PER_SUB = TOTAL_WORDS // SUBCOUNT
WORDS_PER_SUB = max(220, min(WORDS_PER_SUB, 320))

print(f"\n📊 Target words: {TOTAL_WORDS}")
print(f"📊 Subchapters: {SUBCOUNT}")
print(f"📊 Words per subchapter: ~{WORDS_PER_SUB}")

# =========================
# STEP 7: WRITE SCRIPT (RESUMABLE)
# =========================
resume_ch, resume_sub = get_resume_position(script_path, outline)
log(f"RESUME → Chapter {resume_ch + 1}, Subchapter {resume_sub + 1}")


WHYFILES_PRIMER = """
Cadence reference (do NOT copy wording, only pacing and tension):

Start with a familiar idea, something people already believe.

Then introduce a small detail that feels off.
Not dramatic—just enough to create doubt.

Let the explanation unfold naturally, as if you're discovering it in real time.

Shift perspective. Suggest there might be another way to interpret what’s happening.

Acknowledge that not everyone agrees, and briefly show why.

But don’t resolve everything.
Leave a gap, something that still feels unanswered.

End by pointing toward a question that hasn’t been fully explained.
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
        log(f"START CHAPTER → {chapter}")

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
            - Do not say structural labels out loud. 
            - Never write phrases like: "the anomaly", "reality check", "mainstream explanation", "credibility anchor", "new question". 
            - Apply the structure silently and naturally. 
            - The narration should sound like a real documentary script, not a framework explanation.
            - Avoid repeating the same sentence openings across sections.
            - Do not reuse phrases like "here’s the thing", "that raises a question", or similar patterns repeatedly.
            - Vary phrasing and transitions naturally.

            OPENING:
            - If this is the first section: start with a cold open in the first 2–4 lines.
            - Otherwise: start with a mini-hook (1–2 lines) that creates curiosity.

            STORY FLOW (must happen naturally at least once):
            - Briefly present the accepted explanation
            - Introduce a contradiction or strange detail
            - Offer an alternative interpretation
            - Ground it with a specific fact, date, place, or expert
            - End on an unresolved thought that leads forward
            - Do not announce these steps explicitly

            SKEPTICISM (required):
            - Near the end, naturally introduce the strongest objection or skeptical counterpoint.
            - Respond to it in 1–2 sentences.
            - Do not label it or announce it.

            ENDING:
            - End with 1–2 lines that tease the next section with an unresolved question.

            TARGET:
            - ~{WORDS_PER_SUB} words.

            Return only narration text.
            """.strip()

            log(f"GENERATING → {chapter} | {sub}")
            try:
                resp = safe_chat(messages + [{"role": "user", "content": prompt}], temperature=0.45)
                text = hard_cleanup(resp.choices[0].message.content)

                word_count = len(text.split())
                log(f"DONE → {sub} | words={word_count}")

                if word_count < MIN_SECTION_WORDS:
                    log(f"ERROR → Section too short: {sub} ({word_count} words)")
                    raise RuntimeError(f"Section too short: {sub}")

            except Exception as e:
                log(f"CRASH → {chapter} | {sub} | ERROR: {str(e)}")
                raise

            f.write(f"// {sub}\n\n{text}\n\n")
            f.flush()
            size = script_path.stat().st_size
            log(f"FILE SIZE → {size} bytes")
            messages.append({"role": "assistant", "content": text})
            last_section_text = text
            time.sleep(WRITE_SLEEP)

print("\n🎉 DONE")
log("SCRIPT COMPLETE")
print(f"📄 Script written → {script_path}")
