import json
import requests
import time
import os
import re
from copy import deepcopy
from pathlib import Path

# ===============================
# ⚙️ CONFIG
# ===============================

NEGATIVE_PROMPT = (
    "cartoon, anime, illustration, painterly, fantasy art, concept art, video game art, "
    "plastic skin, overly smooth face, unrealistic costume, fantasy armor, golden armor, "
    "dragon, demon, monster, random creature, shadow beast, magical glow, glowing portal, "
    "purple fantasy sky, ritual circle, superhero pose, sci fi armor, readable text, "
    "letters, words, captions, subtitles, signage, labels, watermark, logo, bad hands, "
    "extra fingers, deformed face"
)

VIDEO_TITLE = os.environ["VIDEO_TITLE"]
VIDEO_SLUG  = os.environ["VIDEO_SLUG"]
VIDEO_DIR   = Path(os.environ["VIDEO_DIR"])

IMAGES_DIR = VIDEO_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)

COMFY_API = "http://127.0.0.1:8188"

WORKFLOW_FILE = "nunchaku-qwen-image.json"
PROMPT_FILE = VIDEO_DIR / "image_prompts.txt"
OUTPUT_DIR = VIDEO_DIR / "images"

POSITIVE_NODE_ID = "9"   # CLIPTextEncode (Positive Prompt)
NEGATIVE_NODE_ID = "5"   # CLIPTextEncode (Negative Prompt)

BATCH_SIZE = 1
WAIT_BETWEEN_BATCHES = 3

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===============================
# 📖 LOAD IMAGE PROMPTS
# ===============================

def load_image_prompts(filepath):
    prompts = []
    collecting = False
    buffer = []

    def flush_buffer():
        nonlocal buffer
        if buffer:
            # Join multi-line prompt into one clean line
            prompt_text = " ".join([x.strip() for x in buffer if x.strip()]).strip()
            if prompt_text:
                prompts.append(prompt_text)
        buffer = []

    with open(filepath, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")
            stripped = line.strip()

            # Start of a new prompt block
            if stripped.startswith("Image Prompt:"):
                # save previous prompt if we were collecting
                if collecting:
                    flush_buffer()

                collecting = True

                # Capture anything on the same line after the colon
                after = stripped[len("Image Prompt:"):].strip()
                if after:
                    buffer.append(after)

                continue

            # If we're inside a prompt, keep collecting lines until next "Image Prompt:"
            if collecting:
                # Optional: stop if we hit another labeled section (if your file has these)
                if stripped.startswith(("Negative Prompt:", "Chapter:", "Section:", "Thumbnail Prompt:")):
                    flush_buffer()
                    collecting = False
                    continue

                # Otherwise keep adding lines (even if prompt is on next line)
                if stripped:  # ignore empty lines
                    buffer.append(stripped)

    # flush last prompt
    if collecting:
        flush_buffer()

    # 🔒 Enforce 1-based indexing
    prompts.insert(0, None)
    return prompts


# ===============================
# 🧠 LOAD WORKFLOW
# ===============================

def load_workflow():
    with open(WORKFLOW_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

# ===============================
# ✏️ INJECT PROMPT
# ===============================

def inject_prompt(workflow, positive_text, negative_text=""):
    wf = deepcopy(workflow)

    wf[POSITIVE_NODE_ID]["inputs"]["text"] = positive_text

    if negative_text:
        wf[NEGATIVE_NODE_ID]["inputs"]["text"] = negative_text

    return wf

# ===============================
# 🚀 QUEUE WORKFLOW
# ===============================
def queue_workflow(workflow):
    payload = {"prompt": workflow}
    r = requests.post(f"{COMFY_API}/prompt", json=payload, timeout=30)
    r.raise_for_status()
    return r.json()["prompt_id"]

# ===============================
# ⏳ WAIT FOR COMPLETION
# ===============================

def wait_for_result(prompt_id, max_wait=1800):
    start = time.time()

    while True:
        if time.time() - start > max_wait:
            raise TimeoutError(f"Prompt {prompt_id} did not finish in time")

        try:
            r = requests.get(f"{COMFY_API}/history/{prompt_id}", timeout=10)
            r.raise_for_status()

            history = r.json()

            if prompt_id in history:
                return history[prompt_id]

        except requests.exceptions.ConnectionError:
            print("⚠️ ComfyUI connection reset. Waiting and retrying...")
            time.sleep(5)

        except requests.exceptions.ReadTimeout:
            print("⚠️ ComfyUI is busy. Retrying...")
            time.sleep(5)

        time.sleep(1)
# ===============================
# 💾 SAVE OUTPUT IMAGES
# ===============================

def save_images(result, image_index_start):
    saved = 0

    for node in result["outputs"].values():
        if "images" not in node:
            continue

        for img in node["images"]:
            filename = img["filename"]
            subfolder = img.get("subfolder", "")

            img_url = (
                f"{COMFY_API}/view?"
                f"filename={filename}&subfolder={subfolder}"
            )

            img_data = requests.get(img_url, timeout=60).content

            out_name = f"image_{image_index_start + saved}.png"
            out_path = os.path.join(OUTPUT_DIR, out_name)

            with open(out_path, "wb") as f:
                f.write(img_data)

            saved += 1

    return saved

# ===============================
# 🔍 RESUME SUPPORT
# ===============================

def get_last_generated_image_index(output_dir):
    pattern = re.compile(r"image_(\d+)\.png")
    max_index = 0

    for file in os.listdir(output_dir):
        match = pattern.match(file)
        if match:
            max_index = max(max_index, int(match.group(1)))

    return max_index

# ===============================
# ▶️ MAIN
# ===============================

def main():
    prompts = load_image_prompts(PROMPT_FILE)
    base_workflow = load_workflow()

    total_prompts = len(prompts) - 1  # ignore index 0
    print(f"📄 Loaded {total_prompts} image prompts")

    last_image_index = get_last_generated_image_index(OUTPUT_DIR)
    resume_prompt_index = last_image_index + 1  # 🔥 1-based mapping

    if last_image_index > 0:
        print(f"🔄 Resuming from prompt #{resume_prompt_index}")
    else:
        print("🆕 No previous images found — starting from prompt 1")

    image_counter = last_image_index + 1

    for i in range(resume_prompt_index, total_prompts + 1, BATCH_SIZE):
        batch = prompts[i:i + BATCH_SIZE]
        prompt_ids = []

        for prompt_text in batch:
            wf = inject_prompt(base_workflow, prompt_text, NEGATIVE_PROMPT)
            pid = queue_workflow(wf)
            prompt_ids.append(pid)

        for pid in prompt_ids:
            result = wait_for_result(pid)
            count = save_images(result, image_counter)
            image_counter += count

        print(f"✅ Saved up to image_{image_counter - 1}")
        time.sleep(WAIT_BETWEEN_BATCHES)

    
        # ===============================
    # NEW: Generate 5 thumbnails using prompts from thumbnail.txt (NO TEXT IN IMAGE)
    # ===============================
    thumb_file = VIDEO_DIR / "thumbnail.txt"
    if thumb_file.exists():
        print("\n🖼 Generating thumbnails from thumbnail.txt prompts...")
        lines = thumb_file.read_text(encoding="utf-8").splitlines()
        image_counter = 1
        for prompt in lines:
            prompt = prompt.strip()
            if not prompt or "DONE" in prompt:
                continue
            print(f"🚀 Generating thumbnail {image_counter}/5")
            wf = load_workflow()
            injected = inject_prompt(wf, prompt, NEGATIVE_PROMPT)
            pid = queue_workflow(injected)
            result = wait_for_result(pid)
            count = save_images(result, image_counter)
            print(f"✅ Thumbnail saved as thumb_{image_counter}.png")
            image_counter += 1
            if image_counter > 5:
                break
        # Mark prompts as DONE
        marked = [p + " DONE" if p.strip() and "DONE" not in p else p for p in lines]
        thumb_file.write_text("\n".join(marked), encoding="utf-8")
        print("✔ All thumbnails generated.")
    else:
        print("⚠ No thumbnail.txt found, skipping thumbnail generation.")


    print("🎉 All images generated successfully.")

if __name__ == "__main__":
    main()
