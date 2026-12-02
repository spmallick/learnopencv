"""Compare WebGL filtering/compositing with Python using identical geometry.

Run export_assets.py first. This isolates the GPU renderer from the worker's
nearest-seed implementation; it does not demand identical geometry preparation.
Serve web/ locally and pass --url if its port differs from8766.
"""

import argparse
import base64
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from playwright.sync_api import sync_playwright

PROJECT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766/")
    parser.add_argument("--reference-dir", type=Path, default=PROJECT / "outputs/qa/web-reference")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/qa/web-renderer")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    references = json.loads((args.reference_dir / "report.json").read_text())
    report = dict(scenes=[])
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", chromium_sandbox=True, headless=True)
        report["chrome"] = browser.version
        print("Installed Chrome:", browser.version, flush=True)
        page = browser.new_page()
        page.goto(args.url.rstrip("/") + "/refocus.js")
        page.evaluate("""async()=>{
          const m=await import('./refocus.js');const c=document.createElement('canvas');
          window.qaRenderer=new m.RefocusRenderer(c);
          window.qaBytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
          window.qaBase64=a=>{let s='';for(let i=0;i<a.length;i+=32768)s+=String.fromCharCode(...a.subarray(i,i+32768));return btoa(s);};
          const gl=c.getContext('webgl2'),debug=gl.getExtension('WEBGL_debug_renderer_info');
          window.qaGpu=debug?gl.getParameter(debug.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER);
        }""")
        report["gpu"] = page.evaluate("window.qaGpu")
        for scene in references["scenes"]:
            identifier = scene["id"]
            fixture = np.load(args.reference_dir / f"{identifier}-reference.npz")
            width, height = scene["dimensions"]
            payload = {key: base64.b64encode(np.ascontiguousarray(fixture[key]).tobytes()).decode()
                       for key in ("rgba", "depth", "geometry", "background", "backgroundDepth")}
            payload.update(width=width, height=height)
            page.evaluate("""p=>{
              const decoded={width:p.width,height:p.height,rgba:qaBytes(p.rgba)};
              for(const k of ['depth','geometry','background','backgroundDepth'])decoded[k]=new Float32Array(qaBytes(p[k]).buffer);
              qaRenderer.setPhoto(decoded);
            }""", payload)
            metrics = []
            for point in scene["focuses"]:
                result = page.evaluate("""({point,strength,focusWidth})=>{
                  const focus=qaRenderer.sampleFocus(...point),start=performance.now();
                  qaRenderer.render({focus,strength,focusWidth});const elapsed=performance.now()-start;
                  return {focus,elapsedMs:elapsed,rgba:qaBase64(qaRenderer.readPixels().data)};
                }""", dict(point=point["point"], strength=scene["strength"], focusWidth=scene["focus_width"]))
                image = np.frombuffer(base64.b64decode(result.pop("rgba")), np.uint8).reshape(height, width, 4)
                reference = cv.imread(str(args.reference_dir / point["output"]))
                bgr = np.ascontiguousarray(image[..., :3][..., ::-1])
                cv.imwrite(str(args.output_dir / point["output"]), bgr)
                error = np.abs(bgr.astype(np.int16) - reference.astype(np.int16))
                result.update(label=point["label"], mean_absolute_error=float(error.mean()),
                              p99_absolute_error=float(np.percentile(error, 99)), maximum_absolute_error=int(error.max()))
                if abs(result["focus"] - point["focus"]) > 1e-6:
                    raise AssertionError(f"Focus sampling differs: {identifier}/{point['label']}")
                if result["mean_absolute_error"] > .25 or result["p99_absolute_error"] > 2:
                    raise AssertionError(f"GPU renderer diverged with identical geometry: {result}")
                metrics.append(result)
            report["scenes"].append(dict(id=identifier, geometry="identical " + scene.get("geometry", "reference") + " geometry", focuses=metrics))
        page.evaluate("qaRenderer.dispose()")
        browser.close()
    report["passed"] = True
    (args.output_dir / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("VALIDATION PASSED: WebGL/Python numerical renderer agreement")


if __name__ == "__main__":
    main()
