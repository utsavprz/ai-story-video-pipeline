#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import subprocess
from pathlib import Path
from typing import List, Dict, Any

# ===============================
# CONFIG
# ===============================

VIDEO_DIR = Path(os.environ["VIDEO_DIR"])
IMAGES_DIR = VIDEO_DIR / "images"
SCENES_JSON = VIDEO_DIR / "scenes.json"

TEMP_VIDEO = VIDEO_DIR / "_temp_video.mp4"

FPS = 24

# ===============================
# HELPERS
# ===============================

def run(cmd: List[str]):
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)

def load_scenes() -> List[Dict[str, Any]]:
    if not SCENES_JSON.exists():
        raise FileNotFoundError(f"Missing {SCENES_JSON}")
    return json.loads(SCENES_JSON.read_text(encoding="utf-8"))

# ===============================
# RENDER ONE IMAGE → CLIP
# ===============================
def render_image_clip(image_path: Path, duration: float, out_path: Path):
    """
    Static image clip.
    No zoom. No pan. No animation.
    Exact duration.
    """
    cmd = [
        "ffmpeg", "-y",
        "-loop", "1",
        "-i", str(image_path),
        "-t", f"{duration:.3f}",
        "-r", str(FPS),
        "-vf", "scale=iw:ih",
        "-c:v", "libx264",
        "-preset", "veryslow",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        str(out_path)
    ]

    run(cmd)



# ===============================
# RENDER ALL IMAGE CLIPS
# ===============================

def render_all_image_clips(scenes: List[Dict[str, Any]]) -> List[Path]:
    clips_dir = VIDEO_DIR / "_clips"
    clips_dir.mkdir(exist_ok=True)

    clip_paths = []

    for scene in scenes:
        idx = scene["index"]
        duration = float(scene["duration"])

        image_path = IMAGES_DIR / f"image_{idx}.png"
        if not image_path.exists():
            raise FileNotFoundError(f"Missing image: {image_path}")

        clip_path = clips_dir / f"clip_{idx:04d}.mp4"

        print(f"🎞 Rendering clip {idx} ({duration:.2f}s)")
        render_image_clip(image_path, duration, clip_path)

        clip_paths.append(clip_path)

    return clip_paths

# ===============================
# CONCAT CLIPS (NO RE-ENCODE)
# ===============================

def concat_clips(clips: List[Path], out_video: Path):
    concat_file = VIDEO_DIR / "_clips_concat.txt"
    concat_file.write_text(
        "\n".join(f"file '{clip.as_posix()}'" for clip in clips) + "\n",
        encoding="utf-8"
    )

    run([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_file),
        "-c", "copy",
        str(out_video)
    ])

# ===============================
# MAIN
# ===============================

def main():
    scenes = load_scenes()

    print("🎬 Rendering animated image clips...")
    clips = render_all_image_clips(scenes)

    print("🎞 Concatenating clips...")
    concat_clips(clips, TEMP_VIDEO)

    print("\n🎉 DONE!")
    print(f"📽 Output video: {TEMP_VIDEO}")

if __name__ == "__main__":
    main()
