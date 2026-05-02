#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BATCH VIDEO PIPELINE EXECUTOR

- Provide a YouTube link ONLY
- Automatically fetches the video title
- Cleans + slugifies the title
- Uses out_sequential/<slug>/ as working directory
- Script + Prompt generation (sequential)
- Starts ComfyUI automatically
- Image + TTS generation (parallel)
"""

import subprocess
import sys
import os
import time
import requests
import re
from pathlib import Path
from slugify import slugify
import json
# ============================
# CONFIG — CHANGE ONLY THIS
# ============================
ENV = os.environ.copy()

# ============================
# MODE TOGGLE
# ============================

SEED_MODE = "youtube"   # options: "youtube", "idea"
CHANNEL = "TNTS"

ENV["CHANNEL"] = CHANNEL

# ============================
# INPUTS
# ============================

YOUTUBE_LINK = "https://www.youtube.com/watch?v=aVMVnrCuvHk"

#https://www.youtube.com/watch?v=x6jJnNXe8uI&pp=0gcJCd8KAYcqIYzv



IDEA_TITLE = "You Maintain a Lighthouse No One Visits"

COMFYUI_BAT = r"D:\ComfyUI_windows_portable\run_nvidia_gpu_headless.bat"

COMFYUI_URL = "http://127.0.0.1:8188"
COMFYUI_TIMEOUT = 180  # seconds

# ============================
# HELPERS — YOUTUBE TITLE
# ============================

def get_youtube_title(url: str) -> str:
    """Fetch official YouTube title via oEmbed (no API key required)."""
    oembed_url = "https://www.youtube.com/oembed"
    params = {"url": url, "format": "json"}
    r = requests.get(oembed_url, params=params, timeout=10)
    r.raise_for_status()
    return r.json()["title"]

def clean_title(title: str) -> str:
    """Clean YouTube-style noise from titles."""
    title = re.sub(r"\|.*$", "", title)        # remove pipes
    title = re.sub(r"\(.*?\)", "", title)      # remove parentheses
    title = re.sub(r"\[.*?\]", "", title)      # remove brackets
    title = re.sub(r"[!🔥🚨]+", "", title)     # remove emoji / hype
    title = re.sub(r"\s+", " ", title)
    return title.strip()

# ============================
# DERIVED VALUES
# ============================

print("🔍 Resolving video seed...")

if SEED_MODE == "youtube":
    VIDEO_LINK = YOUTUBE_LINK
    try:
        VIDEO_TITLE = clean_title(get_youtube_title(VIDEO_LINK))
    except Exception as e:
        print(f"❌ Failed to fetch YouTube title: {e}")
        sys.exit(1)

elif SEED_MODE == "idea":
    VIDEO_LINK = ""  # important: explicitly empty
    VIDEO_TITLE = clean_title(IDEA_TITLE)

else:
    print("❌ Invalid SEED_MODE. Use 'youtube' or 'idea'.")
    sys.exit(1)

print(f"🎥 Seed mode : {SEED_MODE}")
print(f"📝 Title     : {VIDEO_TITLE}")

print(f"🎥 Reference Video Title: {VIDEO_TITLE}")

PYTHON = sys.executable
PROJECT_ROOT = Path(__file__).resolve().parent

OUT_ROOT = PROJECT_ROOT / "out_sequential"
OUT_ROOT.mkdir(exist_ok=True)

VIDEO_SLUG = slugify(VIDEO_TITLE, max_length=120)
VIDEO_DIR = OUT_ROOT / VIDEO_SLUG

ENV["SEED_MODE"] = SEED_MODE    
ENV["VIDEO_TITLE"] = VIDEO_TITLE
ENV["VIDEO_LINK"] = VIDEO_LINK
ENV["VIDEO_SLUG"] = VIDEO_SLUG
ENV["VIDEO_DIR"] = str(VIDEO_DIR)
ENV["YOUTUBE_URL"] = VIDEO_LINK

# ============================
# PIPELINE HELPERS
# ============================

def run_step(name: str, script: str):
    print(f"\n🚀 {name}")
    result = subprocess.run(
        [PYTHON, script],
        cwd=PROJECT_ROOT,
        env=ENV
    )
    if result.returncode != 0:
        print(f"\n❌ FAILED: {name}")
        sys.exit(1)
    print(f"✅ Completed: {name}")

def run_parallel(steps):
    processes = []
    for name, script in steps:
        print(f"\n🚀 Starting (parallel): {name}")
        p = subprocess.Popen(
            [PYTHON, script],
            cwd=PROJECT_ROOT,
            env=ENV
        )
        processes.append((name, p))

    for name, p in processes:
        p.wait()
        if p.returncode != 0:
            print(f"\n❌ FAILED (parallel): {name}")
            sys.exit(1)
        print(f"✅ Finished (parallel): {name}")

def start_comfyui():
    print("\n🧠 Starting ComfyUI server...")

    # If already running, skip launch
    try:
        r = requests.get(COMFYUI_URL, timeout=2)
        if r.status_code in (200, 404):
            print("✅ ComfyUI already running")
            return
    except:
        pass

    print("🚀 Launching ComfyUI BAT file...")

    subprocess.Popen(
    ["cmd", "/c", COMFYUI_BAT],
    cwd=r"D:\ComfyUI_windows_portable",
    creationflags=subprocess.CREATE_NEW_CONSOLE
)


    print("⏳ Waiting for ComfyUI to become ready...")
    start_time = time.time()

    while time.time() - start_time < COMFYUI_TIMEOUT:
        try:
            r = requests.get(COMFYUI_URL, timeout=2)
            if r.status_code in (200, 404):
                print("✅ ComfyUI is ONLINE")
                return
        except:
            pass
        time.sleep(5)

    print("\n❌ ComfyUI did not respond in time.")
    print("➡️ ComfyUI may still be loading models.")
    print("➡️ Check the ComfyUI console window.")
    sys.exit(1)


def flatten_outline(outline: dict) -> dict:
    fixed = {}
    for chapter, subs in outline.items():
        flat = []
        for s in subs:
            if isinstance(s, list):
                flat.extend(s)
            else:
                flat.append(s)
        # force everything to be a string
        fixed[str(chapter)] = [str(x) for x in flat]
    return fixed


def clean_script_for_tts(script_path: Path, title: str, outline: dict):
    """
    Removes title, metadata, chapter headers, section markers,
    and duplicate plain-text headings.
    """
    lines = script_path.read_text(encoding="utf-8").splitlines()
    cleaned = []

    # Build a set of all headings to remove
    headings = set()

    for chapter, subs in outline.items():
        headings.add(chapter.strip().lower())
        for sub in subs:
            headings.add(sub.strip().lower())

    for line in lines:
        l = line.strip()
        l_lower = l.lower()

        # Skip title
        if l == title.strip():
            continue

        # Skip metadata
        if l.startswith("(") and "theme:" in l:
            continue

        # Skip markdown chapter headers
        if l.startswith("#"):
            continue

        # Skip section markers
        if l.startswith("//"):
            continue

        # 🔥 Skip duplicate plain-text headings
        if l_lower in headings:
            continue

        # Skip empty lines
        if not l:
            continue

        cleaned.append(l)

    script_path.write_text("\n\n".join(cleaned), encoding="utf-8")

def shutdown_computer(delay_seconds=60):
    """
    Shutdown the computer after a delay (Windows).
    Default delay: 60 seconds.
    """
    print(f"\n🛑 Shutting down computer in {delay_seconds} seconds...")
    subprocess.run(
        ["shutdown", "/s", "/t", str(delay_seconds)],
        shell=True
    )


# ============================
# MAIN
# ============================

def main():
    print("======================================")
    print("🎬 DAILY AI VIDEO PIPELINE")
    print("======================================")
    print(f"Title : {VIDEO_TITLE}")
    print(f"Slug  : {VIDEO_SLUG}")
    print(f"Dir   : {VIDEO_DIR}")
    print("======================================")

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    
    run_step("Script Generator", "script_generator_new.py")
    
    print("🧹 Cleaning script for narration...")

    outline_path = VIDEO_DIR / "planning" / "outline.json"

    if not outline_path.exists():
         print("❌ Outline file missing — cannot clean script")
         sys.exit(1)

    outline = json.loads(outline_path.read_text(encoding="utf-8"))
    outline = flatten_outline(outline)

     # optional but recommended: overwrite file so future steps are clean
    outline_path.write_text(json.dumps(outline, indent=2), encoding="utf-8")



    clean_script_for_tts(
         script_path=VIDEO_DIR / "script.txt",
         title=VIDEO_TITLE,
         outline=outline
    )
    print("✅ Script cleaned (narration-only)")

    run_step("Voice Generator (XTTS)", "tts.py")

    run_step("Prompt Generator", "prompt_generator_qwen.py")

    start_comfyui()
    run_step("Image Generator", "image_gen_qwen.py")
    run_step("Render Video", "render_video.py")

    print("\n🎉 PIPELINE COMPLETE")
    print(f"📁 Output in: {VIDEO_DIR}")

    #Auto shutdown
    shutdown_computer(delay_seconds=60)



if __name__ == "__main__":
    main()
