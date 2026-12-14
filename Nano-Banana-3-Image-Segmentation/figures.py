"""Draw the article's evidence panels from the same files readers decode."""

from pathlib import Path
import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from annotate import bundled_raw
from masks import ROOT, decode, external_fill, read_image, TASKS

INK = "#101E30"
WHITE = "#FFFFFF"
YELLOW = "#FFDA44"
MINT = "#4BEACA"
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def font(size, bold=True):
    return ImageFont.truetype(
        str(FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size
    )


def rgb(arr):
    if arr.ndim == 2:
        return Image.fromarray(arr.astype(np.uint8) * 255).convert("RGB")
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def color(ids, palette):
    return Image.fromarray(np.array([[0, 0, 0], *palette], np.uint8)[ids])


def tint(src, mask, hue=(15, 238, 198), weight=0.63):
    arr = np.array(src).copy()
    arr[mask] = arr[mask] * (1 - weight) + np.array(hue) * weight
    return Image.fromarray(arr)


def sheet(out, filename, rows, across=2, width=680, gap=12):
    """No crops except for explicitly selected regions. Give each row its native aspect."""
    assert len(rows) % across == 0
    padding, header = 18, 66
    ph = round(width * rows[0][1].height / rows[0][1].width)
    count = len(rows) // across
    canvas = Image.new(
        "RGB",
        (
            across * (width + gap) - gap + 2 * padding,
            count * (ph + header + gap) - gap + 2 * padding,
        ),
        INK,
    )
    d = ImageDraw.Draw(canvas)
    for i, (title, frame) in enumerate(rows):
        x = padding + i % across * (width + gap)
        y = padding + i // across * (ph + header + gap)
        d.rectangle((x, y + 14, x + 5, y + 44), fill=MINT)
        size = 28
        while d.textlength(title, font=font(size)) > width - 27:
            size -= 1
        d.text((x + 20, y + 29), title, font=font(size), fill=WHITE, anchor="lm")
        scaled = frame.resize((width, ph), Image.Resampling.LANCZOS)
        canvas.paste(scaled, (x, y + header))
    canvas.save(out / filename, quality=94, subsampling=0)


def render(ids, reports, metrics, pan, destination):
    """Rebuild all figures, including the feature image. Colors on overlays are display aids."""
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    src = rgb(read_image(ROOT / "inputs/jaipur.jpg"))
    bike = rgb(read_image(ROOT / "inputs/bicycle.png"))
    palette = lambda k: reports[k]["palette_rgb"]
    painted = lambda k: color(ids[k], palette(k))
    sheet(
        out,
        "01-street.jpg",
        [
            ("Jaipur, India", src),
            ("Binary   /   person or background", painted("binary")),
            ("Semantic   /   four classes", painted("semantic")),
            ("Instance   /   one color per target", painted("instances")),
        ],
    )
    # The small frame marks a manually checked patch. The bag outline is a prediction.
    roi = (300, 332, 600, 562)
    ref = ids["referring"] == 1
    contours, _ = cv2.findContours(ref.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    trials = []
    for method in ("binary", "semantic"):
        for trial, suffix in enumerate(["", "2", "3"], 1):
            name = method + suffix
            percent = metrics["bag"]["overlaps"][name]["percent"]
            img = np.array(tint(src, ids[name] == 1, (30, 235, 217), 0.65))
            cv2.drawContours(img, contours, -1, (255, 224, 39), 2)
            cv2.rectangle(img, (439, 442), (458, 461), (255, 255, 255), 2)
            trials.append(
                (f"{method.title()} {trial}    {percent:.1f}%", Image.fromarray(img).crop(roi))
            )
    sheet(out, "02-bag.jpg", trials, 3, 490)
    # Prompt coordinates in [y,x] units, annotated on a copy for readers.
    guide = src.copy()
    draw = ImageDraw.Draw(guide)
    x, y = round(0.286 * src.width), round(0.489 * src.height)
    draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill="#00FFFF", outline=INK, width=3)
    draw.rectangle((394, 392, 524, 522), width=5, outline="#FF2037")
    by_coord = tint(tint(src, ids["guided"] == 1, (0, 255, 255)), ids["guided"] == 2, (255, 0, 0))
    sheet(
        out,
        "03-targets.jpg",
        [
            ("Point and box supplied as numbers", guide),
            ("Two targets from one request", by_coord),
            ("Description   /   the passenger’s bag", tint(src, ref)),
            ("Question   /   who steers the rickshaw?", tint(src, ids["reasoning"] == 1)),
        ],
    )
    sheet(
        out,
        "04-parts.jpg",
        [("Original photograph", bike), ("Tires, saddle and handlebars", painted("parts"))],
    )
    sheet(
        out,
        "05-occlusion.jpg",
        [
            ("Input   /   occluded ring", rgb(read_image(ROOT / "inputs/ring.png"))),
            ("Visible regions", painted("visible")),
            ("Amodal reconstruction", painted("amodal")),
        ],
        3,
        510,
    )
    # Display the IDs at the centers without changing either stored label map.
    counters = rgb(read_image(ROOT / "inputs/counters.png"))
    raw = rgb(read_image(bundled_raw("dense")))
    zoom = raw.crop(
        (
            int(320 * raw.width / 960),
            int(471 * raw.height / 960),
            int(640 * raw.width / 960),
            int(791 * raw.height / 960),
        )
    )
    d = ImageDraw.Draw(zoom)
    for num, threshold in enumerate(("48", "16")):
        line = metrics["dense"][threshold]["probes"][20:22]
        y = 340 + num * 120
        d.rectangle((0, y, zoom.width, y + 108), fill=INK)
        d.text((24, y + 54), f"Gap {threshold}", font=font(38), fill=WHITE, anchor="lm")
        d.text(
            (236, y + 54),
            f"ID {line[0]}       ID {line[1]}",
            font=font(43),
            fill=YELLOW,
            anchor="lm",
        )
    sheet(
        out,
        "06-disks.jpg",
        [
            ("36 synthetic disks", counters),
            ("Nano Banana 3 output", raw),
            ("Two adjacent disks, row 4", zoom),
        ],
        3,
        500,
    )
    alpha = read_image(bundled_raw("bicycle"))
    native = decode(alpha, TASKS["bicycle"])[0]
    filled = external_fill(native)
    change = np.zeros((*native.shape, 3), np.uint8)
    change[filled > 0] = (255, 90, 60)
    change[native > 0] = (238, 245, 253)
    # Crop only the display, after measurements on the complete returned grid.
    crop = (85, 147, 1090, 817)
    cut = Image.fromarray(cv2.cvtColor(alpha, cv2.COLOR_BGRA2RGBA))
    bg = Image.new("RGB", cut.size, "#E2E7EC")
    bg.paste(cut, mask=cut.getchannel("A"))
    sheet(
        out,
        "07-bicycle.jpg",
        [
            ("Returned cutout on gray", bg.crop(crop)),
            ("Alpha ≥ 128", rgb(native).crop(crop)),
            ("Filled external contour", rgb(filled).crop(crop)),
            ("Orange   /   pixels added by filling", Image.fromarray(change).crop(crop)),
        ],
    )
    sheet(
        out,
        "08-panoptic.jpg",
        [
            (
                "People and road   /   partial panoptic map",
                color(pan, [[53, 78, 122], *palette("instances")]),
            ),
            ("Black   /   areas left for review", tint(src, pan == 0, (0, 0, 0), 1)),
        ],
    )
    portrait_panel(out)
    instance_panels(out, metrics)
    # A two-color rendering of the actual thresholded mask, used as editorial artwork.
    hero = Image.new("RGB", (1200, 630), INK)
    draw = ImageDraw.Draw(hero)
    draw.rectangle((64, 95, 154, 103), fill=YELLOW)
    for word, y, size, fill in [
        ("Nano", 140, 91, WHITE),
        ("Banana 3", 233, 91, YELLOW),
        ("Image Segmentation", 391, 39, WHITE),
    ]:
        draw.text((58, y), word, font=font(size), fill=fill, anchor="lt")
    m = (
        Image.fromarray(native * 255)
        .crop((139, 211, 1074, 791))
        .resize((611, 379), Image.Resampling.LANCZOS)
    )
    hero.paste(Image.new("RGB", m.size, MINT), (554, 122), m)
    hero.save(out / "featured.jpg", quality=95, subsampling=0)


def instance_panels(out, metrics):
    """Show each unmarked API response beside the corresponding input and test marks."""
    from pairs import PROBES

    for scene, filename, title in [
        ("logs", "09-logs.jpg", "Spruce logs"),
        ("forest", "10-forest.jpg", "Conifers"),
    ]:
        probes = PROBES[scene]
        split = scene + "_split"
        src = rgb(read_image(ROOT / "inputs" / (scene + ".png")))
        blocked = rgb(read_image(ROOT / "inputs" / (split + ".png")))
        # Draw points after generation. The model only received the unmarked photos.
        d = ImageDraw.Draw(src)
        for x, y in [a for a, b in probes["pairs"]] + probes["others"]:
            d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=YELLOW, outline=INK, width=3)
        d = ImageDraw.Draw(blocked)
        for i, ((x, y), (u, v)) in enumerate(probes["pairs"], 1):
            for q, r in ((x, y), (u, v)):
                d.ellipse((q - 6, r - 6, q + 6, r + 6), fill=MINT, outline=INK, width=3)
            top, end = next((t, b) for t, b in probes["bands"] if y < t < b <= v)
            d.text(((x + u) // 2, (top + end) // 2 - 1), str(i),
                   font=font(22 if scene == "logs" else 27), fill=WHITE, anchor="mm")
        base = metrics["wood"][scene]
        masked = metrics["wood"][split]
        sheet(out, filename, [
            (f"{title}   /   {len(base['primary'])} test points", src),
            (f"Original scene   /   {base['distinct']} IDs at the points", rgb(read_image(bundled_raw(scene)))),
            ("Blocked scene   /   10 pairs of points", blocked),
            (f"Same ID on both sides   /   {masked['same']} of 10", rgb(read_image(bundled_raw(split)))),
        ], width=840)
    # Two enlarged examples. Use nearest-neighbor resampling on the response only.
    rows = []
    for scene, label, box in (
        ("logs", "Log 2", (123, 8, 403, 288)),
        ("forest", "Tree 2", (132, 215, 412, 495)),
    ):
        key = scene + "_split"
        clear = rgb(read_image(ROOT / "inputs" / (scene + ".png")))
        blocked = rgb(read_image(ROOT / "inputs" / (key + ".png")))
        native = rgb(read_image(bundled_raw(key)))
        response = native.resize(clear.size, Image.Resampling.NEAREST)
        pair = metrics["wood"][key]["pairs"][1]
        a, b = pair["ids"]
        rows += [
            (f"{label}   /   original", clear.crop(box)),
            ("Input with the strip", blocked.crop(box)),
            (f"Above   ID {a}     Below   ID {b}", response.crop(box)),
        ]
    sheet(out, "11-pairs.jpg", rows, across=3, width=438)


def portrait_panel(out):
    """Show the portrait, its native matte, and the effect of binarizing that matte."""
    from matting import HAIR_BOX, composite

    original = rgb(read_image(ROOT / "inputs/hair.png"))
    portrait = read_image(bundled_raw("hair"))
    matte = Image.fromarray(portrait[:, :, 3]).convert("RGB")
    soft = rgb(composite(portrait))
    hard = rgb(composite(portrait, threshold=128))
    marked = soft.copy()
    x0, y0, x1, y1 = HAIR_BOX
    ImageDraw.Draw(marked).rectangle((x0, y0, x1 - 1, y1 - 1), outline=YELLOW, width=6)

    width, gap, pad, head = 500, 12, 18, 66
    full_h = round(width * soft.height / soft.width)
    crop_h = round(width * (y1 - y0) / (x1 - x0))
    canvas = Image.new("RGB", (2*pad + 3*width + 2*gap, 2*pad + full_h + crop_h + 2*head + gap), INK)
    draw = ImageDraw.Draw(canvas)
    views = [
        ("Original portrait", original),
        ("Nano Banana 3 alpha", matte),
        ("New background", marked),
        ("Detail   /   alpha", matte.crop(HAIR_BOX)),
        ("Binary mask   /   ≥ 128", hard.crop(HAIR_BOX)),
        ("Full alpha   /   0–255", soft.crop(HAIR_BOX)),
    ]
    for i, (title, frame) in enumerate(views):
        x = pad + (i % 3) * (width + gap)
        y = pad + (i // 3) * (head + full_h + gap)
        draw.rectangle((x, y + 14, x + 5, y + 44), fill=MINT)
        draw.text((x + 20, y + 29), title, font=font(28), fill=WHITE, anchor="lm")
        size = (width, full_h if i < 3 else crop_h)
        canvas.paste(frame.resize(size, Image.Resampling.LANCZOS), (x, y + head))
    canvas.save(out / "07-hair.jpg", quality=96, subsampling=0)
