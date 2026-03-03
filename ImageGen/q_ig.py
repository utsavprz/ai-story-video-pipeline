#MODEL: Google ImageGen 4.0 Fast

import os
import time
import base64
import requests
from datetime import datetime

# --- UNDETECTED CHROME IMPORT ---
import undetected_chromedriver as uc

# --- SELENIUM IMPORTS ---
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver import ActionChains
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    TimeoutException, WebDriverException, StaleElementReferenceException,
    ElementClickInterceptedException, JavascriptException
)

# =========================
# Logging
# =========================
def log(msg: str):
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}")

# =========================
# Resume support
# =========================
def find_last_completed_prompt(output_dir, total_prompts):
    log("Checking for previously generated images to resume...")
    last_completed = 0
    for i in range(1, total_prompts + 1):
        p1 = os.path.join(output_dir, f"{i}-1.png")
        p2 = os.path.join(output_dir, f"{i}-2.png")
        if os.path.exists(p1) and os.path.exists(p2):
            last_completed = i
        else:
            break
    return last_completed

# =========================
# Parse prompts file
# =========================
def parse_prompts_from_file(filepath="generated_image_prompts.txt"):
    prompts = []
    log(f"1. Reading prompts from '{filepath}'...")
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("Image Prompt:"):
                    text = line.split("Image Prompt:", 1)[1].strip()
                    if text:
                        prompts.append(text)
        if prompts:
            log(f"   ✅ Found {len(prompts)} prompts to generate.")
        else:
            log("   ⚠️  Warning: No 'Image Prompt:' lines found.")
        return prompts
    except FileNotFoundError:
        log(f"   ❌ ERROR: File not found: {filepath}")
        return None
    except Exception as e:
        log(f"   ❌ ERROR reading file: {e}")
        return None

# =========================
# Page readiness / overlays
# =========================
def wait_for_page_readiness_paranoid(driver, timeout=45):
    log("   Waiting for page to be fully interactive (paranoid mode)...")
    try:
        WebDriverWait(driver, timeout).until(
            lambda d: d.execute_script("return document.readyState") == "complete"
        )
        wait = WebDriverWait(driver, timeout, ignored_exceptions=[StaleElementReferenceException])
        wait.until(EC.presence_of_element_located((By.ID, "user_input")))
        wait.until(EC.presence_of_element_located(
            (By.XPATH, "//input[@name='aspect_ratio']/preceding-sibling::div[@role='button']")))
        log("   ✅ Page is ready.")
        return True
    except TimeoutException:
        log("   ❌ Timed out waiting for key elements.")
        return False

def dismiss_overlays(driver):
    try:
        driver.switch_to.active_element.send_keys(Keys.ESCAPE)
        time.sleep(0.15)
    except Exception:
        pass
    for xp in [
        "//button[contains(.,'Accept')]",
        "//button[contains(.,'I agree')]",
        "//button[contains(.,'Got it')]",
        "//button[contains(.,'Allow all')]",
        "//button[contains(.,'Accept all')]",
        "//div[@role='dialog']//button[contains(.,'Close')]"
    ]:
        try:
            for b in driver.find_elements(By.XPATH, xp):
                if b.is_displayed() and b.is_enabled():
                    driver.execute_script("arguments[0].click();", b)
                    time.sleep(0.15)
        except Exception:
            pass

# =========================
# Tabs: open/close
# =========================
def open_prompt_tab(driver, url):
    driver.switch_to.new_window('tab')
    driver.get(url)
    return driver.current_window_handle

def close_prompt_tab(driver, prompt_handle, base_handle):
    """Close the prompt tab safely and switch to base; ignore failures."""
    try:
        driver.switch_to.window(prompt_handle)
        driver.close()
    except Exception:
        pass
    try:
        driver.switch_to.window(base_handle)
    except Exception:
        pass

# =========================
# Aspect ratio (16:9) — robust, pre-gen only
# =========================
AR_TRIGGER_XPATH = "//input[@name='aspect_ratio']/preceding-sibling::div[@role='button']"
AR_OPTION_CSS = 'li[data-value="16:9"]'

def _visible_and_clickable(el):
    try:
        return el.is_displayed() and el.is_enabled()
    except Exception:
        return False

def _get_ar_trigger_candidates(driver):
    cands = driver.find_elements(By.XPATH, AR_TRIGGER_XPATH)
    visibles = [el for el in cands if _visible_and_clickable(el)]
    return visibles or cands

def _ratio_trigger_text(driver):
    try:
        for btn in _get_ar_trigger_candidates(driver):
            txt = (btn.text or btn.get_attribute("aria-label") or "").strip()
            if txt:
                return txt
        return ""
    except Exception:
        return ""

def _open_ar_dropdown_legacy(driver):
    """Open dropdown using your legacy trigger, with multiple click strategies."""
    candidates = _get_ar_trigger_candidates(driver)
    if not candidates:
        raise TimeoutException("No AR trigger candidates found.")
    last_err = None
    for btn in candidates[:3]:
        try:
            driver.execute_script("arguments[0].scrollIntoView({block:'center'});", btn)
            time.sleep(0.05)
            driver.execute_script("arguments[0].click();", btn)
            try:
                WebDriverWait(driver, 3).until(
                    EC.visibility_of_element_located((By.CSS_SELECTOR, 'ul[role="listbox"]'))
                )
                return True
            except TimeoutException:
                pass
            try:
                btn.click()
                WebDriverWait(driver, 2).until(
                    EC.visibility_of_element_located((By.CSS_SELECTOR, 'ul[role="listbox"]'))
                )
                return True
            except Exception:
                pass
            try:
                ActionChains(driver).move_to_element(btn).click().perform()
                WebDriverWait(driver, 2).until(
                    EC.visibility_of_element_located((By.CSS_SELECTOR, 'ul[role="listbox"]'))
                )
                return True
            except Exception as e:
                last_err = e
        except Exception as e:
            last_err = e
    if last_err:
        raise last_err
    return False

def _select_16_9_legacy(driver):
    option_elt = WebDriverWait(driver, 12).until(
        EC.element_to_be_clickable((By.CSS_SELECTOR, AR_OPTION_CSS))
    )
    try:
        driver.execute_script("arguments[0].scrollIntoView({block:'center'});", option_elt)
        driver.execute_script("arguments[0].click();", option_elt)
    except Exception:
        ActionChains(driver).move_to_element(option_elt).click().perform()
    return True

def _open_dropdown_by_keyboard(driver):
    cands = _get_ar_trigger_candidates(driver)
    if not cands:
        return False
    btn = cands[0]
    try:
        btn.click()
    except Exception:
        pass
    try:
        btn.send_keys(Keys.SPACE)
        WebDriverWait(driver, 2).until(
            EC.visibility_of_element_located((By.CSS_SELECTOR, 'ul[role="listbox"]'))
        )
        return True
    except Exception:
        try:
            btn.send_keys(Keys.ALT, Keys.ARROW_DOWN)
            WebDriverWait(driver, 2).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, 'ul[role="listbox"]'))
            )
            return True
        except Exception:
            return False

def ensure_ratio_16_9_before_generate(driver, max_tries=2):
    """
    Confirm the UI shows 16:9 *before* generating (no post-gen checks):
      - If trigger already shows 16:9 → done.
      - Else: legacy open → legacy select → verify trigger text.
      - Else: keyboard-open → legacy select → verify trigger text.
      - Else: portal-aware fallback → verify trigger text.
    """
    desired = "16:9"
    txt = _ratio_trigger_text(driver)
    if desired in txt:
        log("   ▷ Aspect ratio already 16:9 (trigger text).")
        return True

    for attempt in range(1, max_tries + 1):
        try:
            dismiss_overlays(driver)
            log(f"   Setting Aspect Ratio to {desired} (legacy open, try {attempt}/{max_tries})...")
            _open_ar_dropdown_legacy(driver)
            _select_16_9_legacy(driver)
            try:
                WebDriverWait(driver, 5).until_not(
                    EC.visibility_of_any_elements_located((By.CSS_SELECTOR, 'ul[role="listbox"]'))
                )
            except Exception:
                pass
            WebDriverWait(driver, 8).until(lambda d: desired in _ratio_trigger_text(d))
            log("   ✅ Aspect Ratio set to 16:9 (verified by trigger text).")
            return True
        except Exception as e1:
            log(f"   ⚠️ Legacy path failed: {type(e1).__name__}")
            dismiss_overlays(driver)
            try:
                log("   Trying keyboard-open path...")
                if _open_dropdown_by_keyboard(driver):
                    _select_16_9_legacy(driver)
                    try:
                        WebDriverWait(driver, 5).until_not(
                            EC.visibility_of_any_elements_located((By.CSS_SELECTOR, 'ul[role="listbox"]'))
                        )
                    except Exception:
                        pass
                    WebDriverWait(driver, 8).until(lambda d: desired in _ratio_trigger_text(d))
                    log("   ✅ Aspect Ratio set to 16:9 (keyboard verified).")
                    return True
            except Exception as e2:
                log(f"   ⚠️ Keyboard-open also failed: {type(e2).__name__}")
        time.sleep(0.4)

    # Final fallback: portal-aware selection
    log("   Falling back to portal-aware AR selection...")
    try:
        dismiss_overlays(driver)
        try:
            _open_ar_dropdown_legacy(driver)
        except Exception:
            if not _open_dropdown_by_keyboard(driver):
                raise TimeoutException("Could not open AR listbox by any method.")

        WebDriverWait(driver, 10).until(
            EC.visibility_of_element_located((By.CSS_SELECTOR, 'ul[role=\"listbox\"]'))
        )
        options = driver.find_elements(By.CSS_SELECTOR, 'ul[role="listbox"] li[role="option"]')
        target = None
        for opt in options:
            try:
                if not opt.is_displayed():
                    continue
                val = (opt.get_attribute("data-value") or "").strip()
                txt2 = (opt.text or "").strip()
                if val == desired or desired in txt2:
                    target = opt
                    break
            except Exception:
                continue
        if target is None:
            target = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, f'li[data-value="{desired}"]'))
            )
        try:
            driver.execute_script("arguments[0].scrollIntoView({block:'center'});", target)
            driver.execute_script("arguments[0].click();", target)
        except Exception:
            ActionChains(driver).move_to_element(target).click().perform()

        try:
            WebDriverWait(driver, 5).until_not(
                EC.visibility_of_any_elements_located((By.CSS_SELECTOR, 'ul[role="listbox"]'))
            )
        except Exception:
            pass
        WebDriverWait(driver, 8).until(lambda d: desired in _ratio_trigger_text(d))
        log("   ✅ Aspect Ratio set via portal-aware fallback (verified).")
        return True
    except Exception as e3:
        log(f"   ❌ Fallback AR selection failed: {type(e3).__name__}")
        return False

# =========================
# Image helpers
# =========================
def get_current_image_srcs(driver):
    s1 = s2 = None
    try:
        e1 = driver.find_elements(By.CSS_SELECTOR, 'img[alt="Generated image 1"]')
        e2 = driver.find_elements(By.CSS_SELECTOR, 'img[alt="Generated image 2"]')
        if e1: s1 = e1[0].get_attribute("src")
        if e2: s2 = e2[0].get_attribute("src")
    except Exception:
        pass
    return s1, s2

def wait_for_new_images(driver, prev1, prev2, timeout=170):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            e1 = WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, 'img[alt="Generated image 1"]'))
            )
            e2 = WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, 'img[alt="Generated image 2"]'))
            )
            s1 = e1.get_attribute("src")
            s2 = e2.get_attribute("src")
            if s1 and s2 and (s1 != prev1 or s2 != prev2):
                return s1, s2
        except TimeoutException:
            pass
        time.sleep(1.0)
    raise TimeoutException("Timed out waiting for NEW images (srcs did not change).")

def save_image_from_src(driver, src_url, save_path, timeout=40):
    try:
        if src_url.startswith("data:image/"):
            header, b64 = src_url.split(",", 1)
            data = base64.b64decode(b64)
            with open(save_path, "wb") as f:
                f.write(data)
            return True

        if src_url.startswith("http://") or src_url.startswith("https://"):
            resp = requests.get(src_url, timeout=timeout)
            resp.raise_for_status()
            with open(save_path, "wb") as f:
                f.write(resp.content)
            return True

        if src_url.startswith("blob:"):
            script = """
                const url = arguments[0];
                const done = arguments[arguments.length - 1];
                (async () => {
                    try {
                        const resp = await fetch(url);
                        const buf = await resp.arrayBuffer();
                        let binary = '';
                        const bytes = new Uint8Array(buf);
                        const chunkSize = 0x8000;
                        for (let i = 0; i < bytes.length; i += chunkSize) {
                            const sub = bytes.subarray(i, i + chunkSize);
                            binary += String.fromCharCode.apply(null, sub);
                        }
                        const b64 = btoa(binary);
                        done({ok:true, b64});
                    } catch (e) {
                        done({ok:false, error:String(e)});
                    }
                })();
            """
            result = driver.execute_async_script(script, src_url)
            if result and result.get("ok"):
                data = base64.b64decode(result["b64"])
                with open(save_path, "wb") as f:
                    f.write(data)
                return True
            else:
                raise RuntimeError(f"Blob fetch failed: {result}")

        raise ValueError(f"Unsupported src scheme: {src_url[:32]}...")
    except Exception as e:
        log(f"      ❌ Save failed for '{save_path}': {e}")
        return False

# =========================
# Single prompt: one tab; on ANY failure: close+reopen first, then retry
# =========================
def run_single_prompt_cycle(driver, prompt_number, total_prompts, full_prompt_text, output_path, quillbot_image_url, base_handle):
    max_tries = 3
    prompt_tab = open_prompt_tab(driver, quillbot_image_url)

    for attempt in range(1, max_tries + 1):
        log(f"\n--- Processing Prompt {prompt_number}/{total_prompts} (Attempt {attempt}/{max_tries}) ---")
        log(f"   [PROMPT]: {full_prompt_text}")

        try:
            # Always load the tool URL in the prompt tab
            driver.switch_to.window(prompt_tab)
            driver.get(quillbot_image_url)

            if not wait_for_page_readiness_paranoid(driver):
                raise TimeoutException("Page failed to become interactive.")

            # PRE-GEN: AR must be 16:9 or we don't generate
            log("   Ensuring Aspect Ratio = 16:9 ...")
            if not ensure_ratio_16_9_before_generate(driver):
                raise TimeoutException("Could not confirm 16:9 before generation.")

            prev1, prev2 = get_current_image_srcs(driver)

            # Prompt
            input_elt = WebDriverWait(driver, 20).until(
                EC.element_to_be_clickable((By.ID, "user_input"))
            )
            input_elt.click()
            input_elt.send_keys(Keys.CONTROL, 'a')
            input_elt.send_keys(Keys.DELETE)
            time.sleep(0.1)
            input_elt.send_keys(full_prompt_text)

            # Generate
            gen_btn = WebDriverWait(driver, 20).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[type="submit"].MuiButton-root'))
            )
            driver.execute_script("arguments[0].click();", gen_btn)
            log("   ▶️  Sent prompt and clicked 'Generate an image'.")

            # Wait
            new1, new2 = wait_for_new_images(driver, prev1, prev2, timeout=170)
            log("   ✅ New images detected.")

            # Save
            e1 = driver.find_element(By.CSS_SELECTOR, 'img[alt="Generated image 1"]')
            e2 = driver.find_element(By.CSS_SELECTOR, 'img[alt="Generated image 2"]')
            s1 = e1.get_attribute("src") or new1
            s2 = e2.get_attribute("src") or new2

            p1 = os.path.join(output_path, f"{prompt_number}-1.png")
            p2 = os.path.join(output_path, f"{prompt_number}-2.png")

            log("   ⬇️  Downloading Image 1...")
            ok1 = save_image_from_src(driver, s1, p1)
            if ok1: log(f"      ✅ Saved '{p1}'")
            log("   ⬇️  Downloading Image 2...")
            ok2 = save_image_from_src(driver, s2, p2)
            if ok2: log(f"      ✅ Saved '{p2}'")
            if not (ok1 and ok2):
                raise RuntimeError("One or both images failed to save.")

            # Done: close prompt tab and return to base
            close_prompt_tab(driver, prompt_tab, base_handle)
            log(f"   ✅ Successfully completed prompt {prompt_number}.")
            return True

        except (ElementClickInterceptedException, StaleElementReferenceException, TimeoutException, JavascriptException, WebDriverException) as e:
            log(f"   ❌ Attempt {attempt}/{max_tries} failed: {e.__class__.__name__}")
            # FIRST STEP ON FAILURE: close this tab and reopen a fresh one
            close_prompt_tab(driver, prompt_tab, base_handle)
            prompt_tab = open_prompt_tab(driver, quillbot_image_url)
            if attempt < max_tries:
                log("      Reopened a fresh tab. Retrying...")
                time.sleep(2)
        except Exception as e:
            log(f"   ❌ Attempt {attempt}/{max_tries} failed: {e}")
            close_prompt_tab(driver, prompt_tab, base_handle)
            prompt_tab = open_prompt_tab(driver, quillbot_image_url)
            if attempt < max_tries:
                log("      Reopened a fresh tab. Retrying...")
                time.sleep(2)

    # After all attempts fail: close tab and return False
    close_prompt_tab(driver, prompt_tab, base_handle)
    log("   ❌ All attempts failed for this prompt.")
    return False

# =========================
# Main automation
# =========================
def automate_quillbot_image_generation(prompts_to_process, output_directory, profile_directory, start_prompt_num, total_count):
    log("2. Starting Quillbot Web Automation with UNDETECTED ChromeDriver...")

    output_path = os.path.abspath(output_directory)
    profile_path = os.path.abspath(profile_directory)
    os.makedirs(output_path, exist_ok=True)

    log(f"   Using Chrome profile from: {profile_path}")
    log(f"   Images will be saved to: {output_path}")

    options = uc.ChromeOptions()
    options.add_argument(f'--user-data-dir={profile_path}')
    options.add_argument("--window-size=1920,1080")

    try:
        driver = uc.Chrome(options=options, use_subprocess=True)
        log("   ✅ Undetected ChromeDriver initialized successfully.")
    except WebDriverException as e:
        log(f"   ❌ Chrome init failed: {e}")
        return

    quillbot_url = "https://quillbot.com/image-tools/ai-image-generator"
    failed_log = os.path.join(output_path, "failed_prompts.txt")

    # Base tab stays open to keep session alive
    driver.get("about:blank")
    base_handle = driver.current_window_handle

    for idx, text in enumerate(prompts_to_process):
        prompt_no = start_prompt_num + idx
        ok = run_single_prompt_cycle(
            driver, prompt_no, total_count, text, output_path, quillbot_url, base_handle
        )
        if not ok:
            try:
                with open(failed_log, "a", encoding="utf-8") as fh:
                    fh.write(f"{prompt_no}\t{text}\n")
            except Exception as e:
                log(f"   ⚠️  Failed to write failed_prompts.txt: {e}")

    try:
        driver.quit()
    except Exception:
        pass

    log("\n--- Quillbot Automation Finished ---")
    log(f"All images should be in '{output_directory}'.")
    log("If any prompts failed, see 'failed_prompts.txt' in that folder.")

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    prompt_file = "generated_image_prompts.txt"
    output_folder = "quillbot_generated_images"
    chrome_profile_folder = "my-chrome-session"  # your saved QuillBot session

    os.makedirs(output_folder, exist_ok=True)
    all_prompts = parse_prompts_from_file(prompt_file)

    if all_prompts:
        last_done = find_last_completed_prompt(output_folder, len(all_prompts))
        if last_done > 0:
            log(f"   ✅ Progress detected. Images found up to prompt {last_done}.")
            log(f"   Resuming from prompt {last_done + 1}.")
        else:
            log("   No previous progress found. Starting from the beginning.")

        to_process = all_prompts[last_done:]
        start_number = last_done + 1

        log("\nThis script will use 'undetected-chromedriver' with your saved session.")
        log(f"Ensure you are logged into QuillBot in profile: '{chrome_profile_folder}'.")
        input("Press Enter to begin...")

        automate_quillbot_image_generation(
            to_process, output_folder, chrome_profile_folder, start_number, len(all_prompts)
        )
    else:
        log("\nProgram exiting because no prompts were found or the file could not be read.")

    log("\n--- Program Finished ---")
