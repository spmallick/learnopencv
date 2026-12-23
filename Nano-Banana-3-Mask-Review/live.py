"""Optional image-by-category jobs. Preparing or inspecting a plan costs nothing."""
import json
from pathlib import Path
import re
from PIL import Image
from masks import digest
from generate import MODEL, REVISION, generate


def plan_folder(folder, names, credit):
    """For small collections of upright, true-color PNG and JPEG images."""
    folder = Path(folder)
    paths = sorted(f for f in folder.iterdir() if f.is_file() and
                   f.suffix.lower() in (".png", ".jpg", ".jpeg"))
    names = [name.strip() for name in names]
    if not paths or not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("Supply at least one image and unique, nonempty categories.")
    categories = [dict(id=i, name=n) for i, n in enumerate(names, 1)]
    frames, jobs = [], []
    for i, path in enumerate(paths, 1):
        with Image.open(path) as image:
            if image.mode != "RGB" or image.getexif().get(274, 1) != 1:
                raise ValueError(f"Normalize orientation and convert {path.name} to RGB first.")
        frames.append(dict(id=i, file=str(path.resolve()), credit=credit.copy()))
        for c in categories:
            name = c["name"]
            task = f"image_{i:03d}_class_{c['id']:03d}"
            prompt = (f"Segment every visible instance of the category '{name}'. "
                      "Give each object a different bright flat color. Keep one color for "
                      "all visible pieces of the same object. Label visible pixels only. "
                      "Everything else must be black. Return a solid black image if absent. "
                      "Preserve the input framing. No text, outlines or shading.")
            jobs.append(dict(image_id=i, category_id=c["id"], task=task,
                             response=task+".png", spec=dict(image=path.name,
                             mode="instances", classes=[name], prompt=prompt)))
    return dict(categories=categories, images=frames, jobs=jobs)


def fetch(plan, cache, *, send=False, limit=0):
    """Reuse matching results. A limit is a request count, never a spending cap."""
    cache = Path(cache)
    frames = {f["id"]: Path(f["file"]) for f in plan["images"]}
    pending, report = [], []
    for job in plan["jobs"]:
        task, spec = job["task"], job["spec"]
        if not re.fullmatch(r"image_[0-9]+_class_[0-9]+", task) or job["response"] != task + ".png":
            raise ValueError("Use a plan created with plan_folder.")
        source = frames[job["image_id"]]
        dest = cache / job["response"]
        meta = dest.with_suffix(".json")
        if dest.exists() or meta.exists():
            if not (dest.is_file() and meta.is_file()):
                raise ValueError(f"Incomplete saved response for {task}. Select a fresh cache.")
            record = json.loads(meta.read_text())
            expected = dict(model=MODEL, revision=REVISION, task=task, spec=spec,
                            input_sha256=digest(source), png_sha256=digest(dest))
            if any(record.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Stale response for {task}. Select a fresh cache.")
            status = "cached"
        else:
            pending.append((task, spec, source))
            status = "would send"
        report.append((source.name, spec["classes"][0], status))
    if send is not True:
        return report
    if type(limit) is not int or limit < len(pending):
        raise ValueError(f"{len(pending)} new requests exceed the limit. Nothing sent.")
    for task, spec, source in pending:
        generate(task, spec, source, cache)
    return fetch(plan, cache)
