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

VIDEO_TITLE = os.environ["VIDEO_TITLE"]
VIDEO_SLUG  = os.environ["VIDEO_SLUG"]
VIDEO_DIR   = Path(os.environ["VIDEO_DIR"])

IMAGES_DIR = VIDEO_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)

COMFY_API = "http://127.0.0.1:8188"

WORKFLOW_FILE = "nunchaku-flux.1-dev.json"
PROMPT_FILE = VIDEO_DIR / "image_prompts.txt"
OUTPUT_DIR = VIDEO_DIR / "images"

POSITIVE_NODE_ID = "9"   # CLIPTextEncode (Positive Prompt)
NEGATIVE_NODE_ID = "5"   # CLIPTextEncode (Negative Prompt)

BATCH_SIZE = 1
WAIT_BETWEEN_BATCHES = 0.3

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===============================
# 📖 LOAD IMAGE PROMPTS
# ===============================

def load_image_prompts(filepath):
    prompts = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip().startswith("Image Prompt:"):
                prompts.append(
                    line.replace("Image Prompt:", "").strip()
                )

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
    r = requests.post(f"{COMFY_API}/prompt", json=payload)
    r.raise_for_status()
    return r.json()["prompt_id"]

# ===============================
# ⏳ WAIT FOR COMPLETION
# ===============================

def wait_for_result(prompt_id):
    while True:
        r = requests.get(f"{COMFY_API}/history/{prompt_id}")
        r.raise_for_status()
        history = r.json()
        if prompt_id in history:
            return history[prompt_id]
        time.sleep(0.2)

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

            img_data = requests.get(img_url).content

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
            wf = inject_prompt(base_workflow, prompt_text)
            pid = queue_workflow(wf)
            prompt_ids.append(pid)

        for pid in prompt_ids:
            result = wait_for_result(pid)
            count = save_images(result, image_counter)
            image_counter += count

        print(f"✅ Saved up to image_{image_counter - 1}")
        time.sleep(WAIT_BETWEEN_BATCHES)

    print("🎉 All images generated successfully.")

if __name__ == "__main__":
    main()
