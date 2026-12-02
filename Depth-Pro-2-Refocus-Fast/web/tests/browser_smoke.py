"""Run the actual web UI in installed Chrome with Chromium sandboxing enabled.

Serve web/ at http://127.0.0.1:8766, then run this file with the project's Python
environment. It writes screenshots, downloaded PNGs, and a JSON report outside
published assets. A fresh browser context is used; no personal profile is read.
"""

import argparse
import base64
import json
from pathlib import Path
import time

import cv2 as cv
import numpy as np
from playwright.sync_api import sync_playwright

PROJECT = Path(__file__).resolve().parents[2]


def wait_render(page, previous=-1, scene=None):
    page.wait_for_function("""({previous,scene}) => {
      const s=window.refocusDemo;
      return s?.ready && s.renderCount>previous && (!scene || s.scene===scene)
        && document.querySelector('#stage').getAttribute('aria-busy')==='false';
    }""", arg=dict(previous=previous, scene=scene), timeout=120000)
    return page.evaluate("({...window.refocusDemo})")


def source_pixels(page):
    encoded = page.evaluate("""async () => {
      const image=await createImageBitmap(await(await fetch(document.querySelector('#source').src)).blob());
      const c=document.createElement('canvas'); c.width=image.width;c.height=image.height;
      const ctx=c.getContext('2d',{willReadFrequently:true});ctx.drawImage(image,0,0);image.close();
      const a=ctx.getImageData(0,0,c.width,c.height).data;let s='';
      for(let i=0;i<a.length;i+=32768)s+=String.fromCharCode(...a.subarray(i,i+32768));
      return {width:c.width,height:c.height,rgba:btoa(s)};
    }""")
    return np.frombuffer(base64.b64decode(encoded["rgba"]), np.uint8).reshape(encoded["height"], encoded["width"], 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766/")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/qa/web-browser")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((PROJECT / "web/assets/scenes.json").read_text())
    summary = dict(url=args.url, scenes=[], checks=[])
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", chromium_sandbox=True, headless=True)
        summary["chrome"] = browser.version
        print("Installed Chrome:", browser.version, flush=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1050}, device_scale_factor=1,
                                      accept_downloads=True)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        started = time.perf_counter()
        page.goto(args.url, wait_until="networkidle")
        wait_render(page, scene=manifest[0]["id"])
        summary["initial_load_seconds"] = time.perf_counter() - started
        for scene in manifest:
            before = page.evaluate("window.refocusDemo.renderCount")
            page.locator(f'[data-scene="{scene["id"]}"]').click()
            state = wait_render(page, before, scene["id"])
            if state["strength"] != 7 or abs(state["focusWidth"] - 0.015) > 1e-7:
                raise AssertionError("Scene defaults must be blur 7 and focus half-width 0.015")
            if (state["width"], state["height"]) != (scene["width"], scene["height"]):
                raise AssertionError("Published image dimensions changed")
            records = []
            for point in scene["focusPoints"]:
                before = state["renderCount"]
                page.locator("#focus-points").get_by_role("button", name=point["label"], exact=True).click()
                state = wait_render(page, before, scene["id"])
                if abs(state["point"]["x"] - point["x"]) > 1e-7 or abs(state["point"]["y"] - point["y"]) > 1e-7:
                    raise AssertionError("Preset focus coordinate changed")
                records.append(dict(label=point["label"], focus=state["focus"], elapsed_ms=state["elapsedMs"]))
            if max(item["focus"] for item in records) - min(item["focus"] for item in records) < .1:
                raise AssertionError("Preset subjects did not select distinct depths")
            summary["scenes"].append(dict(id=scene["id"], presets=records))
        preset_count = sum(len(scene["focusPoints"]) for scene in manifest)
        summary["checks"].append(f"all {preset_count} preset focus buttons select distinct depths")
        # Real canvas pointer coordinates must map back to the normalized photo.
        before = state["renderCount"]
        page.locator("#stage").scroll_into_view_if_needed()
        box = page.locator("#stage").bounding_box()
        page.mouse.click(box["x"] + box["width"] * .37, box["y"] + box["height"] * .43)
        state = wait_render(page, before)
        if abs(state["point"]["x"] - .37) > .005 or abs(state["point"]["y"] - .43) > .005:
            raise AssertionError("Canvas coordinate mapping is incorrect")
        for view, selector in (("original", "#source"), ("depth", "#depth-view"), ("refocused", "#result")):
            page.locator(f'[data-view="{view}"]').click()
            if not page.locator(selector).is_visible():
                raise AssertionError(f"View did not become visible: {view}")
        summary["checks"].append("canvas coordinates and original/depth/refocused views")
        # Save a zero-blur framebuffer and compare to Chrome's own JPEG decoder.
        original = source_pixels(page)
        before = page.evaluate("window.refocusDemo.renderCount")
        page.locator("#strength").press("Home")
        state = wait_render(page, before)
        with page.expect_download() as download_event:
            page.locator("#download").click()
        saved = output / "zero-blur.png"
        download_event.value.save_as(saved)
        image = cv.imread(str(saved), cv.IMREAD_UNCHANGED)
        if image is None or image.shape[:2] != original.shape[:2]:
            raise AssertionError("Saved PNG dimensions are incorrect")
        if not np.array_equal(image[..., :3], original[..., :3][..., ::-1]):
            raise AssertionError("Zero blur did not preserve Chrome-decoded source pixels")
        summary["checks"].append("zero blur exactly preserves source; saved PNG dimensions")
        # Desktop and narrow layouts retain the same underlying image resolution.
        before = state["renderCount"]
        page.locator("#strength").evaluate("el=>{el.value='28';el.dispatchEvent(new Event('input',{bubbles:true}));}")
        wait_render(page, before)
        before = page.evaluate("window.refocusDemo.renderCount")
        page.locator('[data-scene="football"]').click()
        state = wait_render(page, before, "football")
        before = state["renderCount"]
        page.locator("#focus-points").get_by_role("button", name="Near player", exact=True).click()
        wait_render(page, before, "football")
        page.screenshot(path=str(output / "demo-desktop.png"), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(100)
        overflow = page.evaluate("document.documentElement.scrollWidth > innerWidth + 1")
        if overflow:
            raise AssertionError("390px layout overflows horizontally")
        page.screenshot(path=str(output / "demo-mobile.png"), full_page=True)
        summary["checks"].append("390px layout has no horizontal overflow")
        # An ordinary grayscale map is accepted; a colorful heatmap is rejected.
        upload_photo = cv.resize(cv.imread(str(PROJECT / "web/assets/football.jpg")), (240, 160))
        grayscale = np.tile(np.linspace(0, 255, 240, dtype=np.uint8), (160, 1))
        cv.imwrite(str(output / "upload-photo.png"), upload_photo)
        cv.imwrite(str(output / "upload-depth.png"), grayscale)
        cv.imwrite(str(output / "upload-heatmap.png"), cv.applyColorMap(grayscale, cv.COLORMAP_TURBO))
        page.locator("details summary").click()
        page.locator("#photo-file").set_input_files(output / "upload-photo.png")
        page.locator("#depth-file").set_input_files(output / "upload-depth.png")
        page.locator('#upload-form button[type="submit"]').click()
        state = wait_render(page, scene="my-photo")
        if (state["width"], state["height"]) != (240, 160):
            raise AssertionError("Uploaded pair dimensions changed")
        page.locator("#depth-file").set_input_files(output / "upload-heatmap.png")
        page.locator('#upload-form button[type="submit"]').click()
        page.wait_for_function("document.querySelector('#status').classList.contains('error')")
        if "grayscale" not in page.locator("#status").inner_text().lower():
            raise AssertionError("Color heatmap was not rejected clearly")
        if not page.evaluate("window.refocusDemo.ready && window.refocusDemo.scene==='my-photo'"):
            raise AssertionError("Rejected map discarded the previous uploaded photograph")
        if page.locator("#download").is_disabled():
            raise AssertionError("Rejected map disabled saving the previous photograph")
        before = page.evaluate("window.refocusDemo.renderCount")
        page.locator("#stage").scroll_into_view_if_needed()
        box = page.locator("#stage").bounding_box()
        page.mouse.click(box["x"] + box["width"] * .75, box["y"] + box["height"] * .4)
        state = wait_render(page, before, "my-photo")
        if page.locator("#status").evaluate("el=>el.classList.contains('error')"):
            raise AssertionError("A new focus click did not clear the recovered upload error")
        summary["checks"].append("grayscale pair accepted; heatmap rejected without losing prior photo, focus or Save")
        if errors:
            raise AssertionError(f"Uncaught browser exceptions: {errors}")
        context.close()
        browser.close()
    summary["passed"] = True
    (output / "ui-smoke.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("VALIDATION PASSED: full browser UI smoke")


if __name__ == "__main__":
    main()
