"""AI-WELGRADE analysis engine (v2.3: adds the defect-type finder, detect_defect_types).

- Original model: MobileNetV2, 3 classes (good / moderate / bad), trained on PBS specimens.
- Defect checker: MobileNetV2, good vs bad, trained on ~2,000 public weld photos
  ("Welding Defect - Object Detection", sukmaadhiwijaya, CC0).
- Both models look at 6 views of the photo (full frame, 90% and 80% centre crops, each mirrored).
- Their evidence is fused into one defect score; suspect areas are located with Grad-CAM on the
  defect checker and drawn on the photo. Suspect areas show where the AI found defect-like
  features; they are not confirmed defect locations.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMG_SIZE = (224, 224)

# Fused defect score = 0.5 x defect checker P(bad) + 0.5 x original model (P(bad) + 0.5 x P(moderate)).
# Below GOOD_MAX -> Good, from BAD_MIN -> Bad, in between -> Moderate.
GOOD_MAX = 0.50
BAD_MIN = 0.75


def analysis_views(image):
    image = image.convert("RGB")
    w, h = image.size
    views = []
    for scale in (1.0, 0.9, 0.8):
        cw, ch = int(w * scale), int(h * scale)
        left, top = (w - cw) // 2, (h - ch) // 2
        crop = image.crop((left, top, left + cw, top + ch)).resize(IMG_SIZE)
        views.append(np.array(crop))
        views.append(np.array(crop.transpose(Image.FLIP_LEFT_RIGHT)))
    return np.stack(views)


def fused_class(score):
    if score < GOOD_MAX:
        return "good_weld"
    if score >= BAD_MIN:
        return "bad_weld"
    return "moderate_weld"


def fused_confidence(cls, score):
    """How clearly the fused score sits inside its class band, as a percentage."""
    if cls == "good_weld":
        return 100 * (1 - score)
    if cls == "bad_weld":
        return 100 * score
    mid = (GOOD_MAX + BAD_MIN) / 2
    return 100 * (1 - abs(score - mid) * 2)


def analyse(model, class_names, guard, image):
    """Returns the evidence of both models and the fused result (classes as keys like 'good_weld')."""
    views = analysis_views(image)
    preds = model.predict(views, verbose=0)
    avg = preds.mean(axis=0)
    probs = {c: float(p) for c, p in zip(class_names, avg)}
    votes = [class_names[int(i)] for i in preds.argmax(axis=1)]
    raw_class = class_names[int(np.argmax(avg))]
    out = {
        "probabilities": {c: v * 100 for c, v in probs.items()},
        "raw_class": raw_class,
        "agreement": votes.count(raw_class),
        "n_views": len(votes),
        "votes": votes,
    }
    if guard is None:
        return out
    g = guard.predict(views, verbose=0).ravel()
    g_bad = float(g.mean())
    orig_def = probs.get("bad_weld", 0) + 0.5 * probs.get("moderate_weld", 0)
    score = 0.5 * g_bad + 0.5 * orig_def
    cls = fused_class(score)
    out.update({
        "guard_p_bad": g_bad * 100,
        "fused_score": score * 100,
        "fused_class": cls,
        "fused_confidence": fused_confidence(cls, score),
    })
    return out


def suspect_areas(guard, image, max_boxes=4):
    """Grad-CAM on the defect checker: boxes (in original image pixels) around defect-like regions,
    each with a strength 0-1, plus the heat map (7 x 7, 0-1)."""
    import tensorflow as tf

    base = next(l for l in guard.layers if l.name.startswith("mobilenetv2"))
    rescale = next(l for l in guard.layers if isinstance(l, tf.keras.layers.Rescaling))
    gap = next(l for l in guard.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
    dense = guard.layers[-1]

    img = image.convert("RGB")
    W, H = img.size
    x = tf.convert_to_tensor(np.array(img.resize(IMG_SIZE))[None].astype("float32"))
    with tf.GradientTape() as tape:
        fmap = base(rescale(x), training=False)
        tape.watch(fmap)
        p = dense(gap(fmap))
    grads = tape.gradient(p, fmap)[0].numpy()
    fm = fmap[0].numpy()
    weights = grads.mean(axis=(0, 1))
    cam = np.maximum((fm * weights).sum(axis=-1), 0)
    if cam.max() <= 0:
        return [], cam
    cam = cam / cam.max()

    gh, gw = cam.shape
    mask = cam >= 0.55
    seen = np.zeros_like(mask)
    boxes = []
    for i in range(gh):
        for j in range(gw):
            if mask[i, j] and not seen[i, j]:
                stack, cells = [(i, j)], []
                seen[i, j] = True
                while stack:
                    a, b = stack.pop()
                    cells.append((a, b))
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        na, nb = a + da, b + db
                        if 0 <= na < gh and 0 <= nb < gw and mask[na, nb] and not seen[na, nb]:
                            seen[na, nb] = True
                            stack.append((na, nb))
                rows = [c[0] for c in cells]
                cols = [c[1] for c in cells]
                strength = float(max(cam[c] for c in cells))
                boxes.append(((min(cols) / gw * W, min(rows) / gh * H,
                               (max(cols) + 1) / gw * W, (max(rows) + 1) / gh * H), strength))
    boxes.sort(key=lambda b: -b[1])
    return boxes[:max_boxes], cam


TYPE_LABELS = {
    "porosity": "Porosity", "spatter": "Spatter", "undercut": "Undercut", "burn_through": "Burn-through",
    "crack": "Crack", "lack_of_fusion": "Lack of fusion / cold lap",
}
TYPE_MIN_PROB = 0.60
# Types the finder is less precise on (test precision: crack 0.25, porosity 0.54, burn-through 0.79)
# must be much more certain before they are marked.
TYPE_MIN_BY_TYPE = {"crack": 0.97, "porosity": 0.90, "burn_through": 0.90}


def _nms(dets, iou_max=0.3):
    def iou(a, b):
        x0, y0 = max(a[0], b[0]), max(a[1], b[1])
        x1, y1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x1 - x0) * max(0, y1 - y0)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / ua if ua else 0
    keep = []
    for d in sorted(dets, key=lambda d: -d[2]):
        if all(iou(d[0], k[0]) <= iou_max for k in keep):
            keep.append(d)
    return keep


GUARD_MIN = 0.60  # the defect checker must also call the window defective


def detect_defect_types(types_model, types, image, max_marks=5, min_prob=TYPE_MIN_PROB, guard=None,
                        guard_min=GUARD_MIN):
    """Scan the photo with overlapping windows (two sizes) and classify each window into a defect type.
    A window is kept only when the type finder is sure it shows a defect and, if a defect checker is
    given, the checker also rates that window as defective (two independent models must agree).
    Returns [(box, type_key, probability)], strongest first."""
    img = image.convert("RGB")
    W, H = img.size
    windows, crops = [], []
    for frac in (0.22, 0.38):
        side = max(48, int(min(W, H) * frac))
        step = max(16, side // 2)
        for y in range(0, max(1, H - side) + 1, step):
            for x in range(0, max(1, W - side) + 1, step):
                box = (x, y, min(W, x + side), min(H, y + side))
                windows.append(box)
                crops.append(np.asarray(img.crop(box).resize(IMG_SIZE)))
    if not crops:
        return []
    batch = np.stack(crops)
    probs = types_model.predict(batch, verbose=0, batch_size=32)
    g = guard.predict(batch, verbose=0, batch_size=32).ravel() if guard is not None else np.ones(len(crops))
    no_def = types.index("no_defect") if "no_defect" in types else None
    dets = []
    for box, p, gb in zip(windows, probs, g):
        if gb < guard_min:
            continue
        p = p.copy()
        if no_def is not None:
            p_nd = p[no_def]
            p[no_def] = 0
        else:
            p_nd = 0
        k = int(np.argmax(p))
        if p[k] >= max(min_prob, TYPE_MIN_BY_TYPE.get(types[k], 0)) and p_nd < 0.3:
            dets.append((box, types[k], float(p[k])))
    out, per_type = [], {}
    for d in _nms(dets):
        if per_type.get(d[1], 0) < 3:
            per_type[d[1]] = per_type.get(d[1], 0) + 1
            out.append(d)
    return out[:max_marks]


def draw_defect_types(image, dets, colour=(248, 113, 113)):
    """Copy of the photo with numbered, named boxes around detected defect types."""
    img = image.convert("RGB").copy()
    W, H = img.size
    d = ImageDraw.Draw(img, "RGBA")
    lw = max(3, int(min(W, H) / 150))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(14, int(min(W, H) / 30)))
    except Exception:
        font = ImageFont.load_default()
    for n, ((x0, y0, x1, y1), t, p) in enumerate(dets, start=1):
        d.rectangle([x0, y0, x1, y1], outline=colour + (255,), width=lw, fill=colour + (30,))
        tag = f" {n} {TYPE_LABELS.get(t, t)} {p * 100:.0f}% "
        tb = d.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = min(x0, W - tw - 2 * lw)
        ty = y0 - th - 2 * lw if y0 - th - 2 * lw > 0 else y0 + lw
        d.rectangle([tx, ty, tx + tw + 2 * lw, ty + th + 2 * lw], fill=colour + (235,))
        d.text((tx + lw, ty + lw - tb[1]), tag, fill=(255, 255, 255), font=font)
    return img


def draw_suspect_areas(image, boxes, colour=(248, 113, 113)):
    """Copy of the photo with numbered boxes around the suspect areas."""
    img = image.convert("RGB").copy()
    W, H = img.size
    d = ImageDraw.Draw(img, "RGBA")
    lw = max(3, int(min(W, H) / 150))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(16, int(min(W, H) / 22)))
    except Exception:
        font = ImageFont.load_default()
    for n, ((x0, y0, x1, y1), strength) in enumerate(boxes, start=1):
        d.rectangle([x0, y0, x1, y1], outline=colour + (255,), width=lw, fill=colour + (40,))
        tag = f" {n} "
        tb = d.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = y0 - th - 2 * lw if y0 - th - 2 * lw > 0 else y0 + lw
        d.rectangle([x0, ty, x0 + tw + 2 * lw, ty + th + 2 * lw], fill=colour + (255,))
        d.text((x0 + lw, ty + lw - tb[1]), tag, fill=(255, 255, 255), font=font)
    return img
