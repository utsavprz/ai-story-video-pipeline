import os
import re
import time
import urllib.request
from pathlib import Path
from slugify import slugify

import yt_dlp
from openai import OpenAI, RateLimitError

# =========================
# CONFIG
# =========================
VIDEO_LINK = os.environ["VIDEO_LINK"]
VIDEO_SLUG = os.environ.get("VIDEO_SLUG", "wellness_video")

TARGET_MINUTES = 3
WPM = 145
SECTION_COUNT = 7

WORDS_PER_SECTION = (TARGET_MINUTES * WPM) // SECTION_COUNT
MIN_SECTION_WORDS = 45
MIN_SCRIPT_BYTES = 300

TRANSCRIPT_CHUNK_WORDS = 1200
TRANSCRIPT_SAMPLE_TARGET = 10

COMPRESS_SLEEP = 0.25
WRITE_SLEEP = 0.05

MODEL = "gpt-5.1"
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# =========================
# WELLNESS SCRIPT VOICE
# =========================
SCRIPT_SYS = (
    "You are a faceless wellness narrator who writes in a viral home-remedy tone. "
    "Second-person voice only ('you', 'your', 'we'). "
    "Warm, slow, empathetic delivery. "
    "Short sentences. 7–12 words each. "
    "Use micro-suspense like 'listen carefully', 'stay with me'. "
    "Repeat gentle caution. "
    "No medical guarantees. No diagnoses. "
    "No jargon. "
    "Use EXACT section headers like '### S1 Title'."
)

EXEMPLAR = (
    "Before you go to bed tonight, listen carefully. "
    "Many people do this wrong without realizing it. "
    "That mistake quietly makes things worse. "
    "But when done gently and correctly, the body responds differently. "
    "Stay with me, and we’ll go step by step."
)

SECTION_TITLES = [
    ("S1", "Hook & Curiosity Trap"),
    ("S2", "Pain & Problem"),
    ("S3", "Why It Happens"),
    ("S4", "Reveal the Remedy"),
    ("S5", "The Correct Way to Use It"),
    ("S6", "Results & Benefits"),
    ("S7", "Outro & Call to Action"),
]

# =========================
# SAFE OPENAI CALL
# =========================
def safe_chat(messages, temperature=0.6, max_retries=6, base_delay=0.8):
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
def clean_vtt(vtt: str) -> str:
    vtt = re.sub(r"\d+:\d+:\d+\.\d+ --> .*", "", vtt)
    vtt = re.sub(r"<[^>]+>", "", vtt)
    vtt = re.sub(r"\n+", " ", vtt)
    return vtt.strip()

def chunk_text(text, max_words):
    words = text.split()
    for i in range(0, len(words), max_words):
        yield " ".join(words[i:i + max_words])

def sample_chunks(chunks, target):
    if len(chunks) <= target:
        return chunks
    step = max(1, len(chunks) // target)
    return [chunks[i] for i in range(0, len(chunks), step)][:target]

def hard_cleanup(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# =========================
# STEP 1: VIDEO METADATA
# =========================
print("\n🔍 Fetching YouTube video data...")

ydl_opts = {
    "quiet": True,
    "skip_download": True,
    "writesubtitles": True,
    "writeautomaticsub": True,
    "subtitleslangs": ["en"],
}

with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info = ydl.extract_info(VIDEO_LINK, download=False)

VIDEO_TITLE = info["title"]
print(f"🎥 Source video: {VIDEO_TITLE}")

# =========================
# STEP 2: FOLDERS
# =========================
BASE_DIR = Path("out_sequential") / VIDEO_SLUG
REF_DIR = BASE_DIR / "reference"

BASE_DIR.mkdir(parents=True, exist_ok=True)
REF_DIR.mkdir(exist_ok=True)

transcript_path = REF_DIR / "transcript_raw.txt"
notes_path = REF_DIR / "knowledge_notes.txt"
script_path = BASE_DIR / "script.txt"

# =========================
# STEP 3: TRANSCRIPT
# =========================
if transcript_path.exists():
    raw_text = transcript_path.read_text(encoding="utf-8")
else:
    captions = info.get("subtitles") or info.get("automatic_captions")
    url = captions["en"][0]["url"]
    vtt = urllib.request.urlopen(url).read().decode("utf-8")
    raw_text = clean_vtt(vtt)
    transcript_path.write_text(raw_text, encoding="utf-8")

# =========================
# STEP 4: COMPRESS NOTES
# =========================
if notes_path.exists():
    knowledge_notes = notes_path.read_text(encoding="utf-8")
else:
    chunks = list(chunk_text(raw_text, TRANSCRIPT_CHUNK_WORDS))
    sampled = sample_chunks(chunks, TRANSCRIPT_SAMPLE_TARGET)
    notes = []

    for i, chunk in enumerate(sampled, 1):
        print(f"🧠 Extracting notes {i}/{len(sampled)}")
        resp = safe_chat(
            messages=[
                {"role": "system", "content": "Extract practical wellness facts. Bullet points. Max 10 words."},
                {"role": "user", "content": chunk}
            ],
            temperature=0.2
        )
        notes.append(resp.choices[0].message.content)
        time.sleep(COMPRESS_SLEEP)

    knowledge_notes = "\n".join(notes)
    notes_path.write_text(knowledge_notes, encoding="utf-8")

# =========================
# STEP 5: WRITE SCRIPT
# =========================
print("\n✍️ Writing wellness script...")

messages = [
    {"role": "system", "content": SCRIPT_SYS},
    {"role": "user", "content": EXEMPLAR},
    {"role": "user", "content": "Reference notes only:\n" + knowledge_notes},
]

with script_path.open("w", encoding="utf-8") as f:
    f.write(f"# VIDEO SOURCE\n{VIDEO_TITLE}\n\n")

    for sec_id, title in SECTION_TITLES:
        print(f"✍️ {sec_id} {title}")

        prompt = f"""
Write section ### {sec_id} {title}

IMPORTANT:
- The FIRST sentence must smoothly introduce what this section is about.
- Write it like calm spoken narration.
- Examples (DO NOT COPY):
  "Now let’s talk about why this happens."
  "Next, we’ll look at how this can be improved."
- Never repeat the same phrasing across sections.
- Only ONE sentence for this transition.

Rules:
- Second person only
- Short sentences (7–12 words)
- Calm, bedtime-friendly pace
- Viral wellness tone
- ~{WORDS_PER_SECTION} words total
- Repeat gentle caution
- No medical claims

Return ONLY narration text.
"""

        resp = safe_chat(
            messages + [{"role": "user", "content": prompt}],
            temperature=0.6
        )

        text = hard_cleanup(resp.choices[0].message.content)

        if len(text.split()) < MIN_SECTION_WORDS:
            text = (
                "Let’s take a moment to understand this part more clearly. "
                "Many people miss this step without realizing it. "
                "When handled gently, the body responds better. "
                "Stay with me, and we’ll go slowly."
            )

        f.write(f"### {sec_id} {title}\n\n{text}\n\n")
        f.flush()

        messages.append({"role": "assistant", "content": text})
        time.sleep(WRITE_SLEEP)

# =========================
# FINAL CHECK
# =========================
if script_path.stat().st_size < MIN_SCRIPT_BYTES:
    raise RuntimeError("❌ Script too small — generation failed")

print("\n✅ DONE")
print(f"📄 Script written → {script_path}")
print("🎙 Ready for faceless wellness narration")
