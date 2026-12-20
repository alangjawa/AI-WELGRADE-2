"""AI-WELGRADE analysis engine (v3.0: finds the weld bead and scans only the bead for defect types;
v2.3 added the defect-type finder, detect_defect_types).

- Original model: MobileNetV2, 3 classes (good / moderate / bad), trained on PBS specimens.
- Defect checker: MobileNetV2, good vs bad, trained on ~2,000 public weld photos
  ("Welding Defect - Object Detection", sukmaadhiwijaya, CC0).
- Both models look at 6 views of the photo (full frame, 90% and 80% centre crops, each mirrored).
- Their evidence is fused into one defect score; suspect areas are located with Grad-CAM on the
  defect checker and drawn on the photo. Suspect areas show where the AI found defect-like
  features; they are not confirmed defect locations.
"""
import os
import threading

import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMG_SIZE = (224, 224)


class OnnxModel:
    """One of the app's networks (same weights as the .keras file) run with ONNX Runtime instead of TensorFlow,
    which needs far less memory. Photos go through in small batches, one batch at a time for all users, so the
    peak memory stays the same when several students press Run together."""
    _turn = threading.Lock()

    def __init__(self, path, batch=8):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.enable_cpu_mem_arena = False  # give working memory back after each run
        o.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.session = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        self.outputs = [x.name for x in self.session.get_outputs()]
        self.batch = batch
        self.top = None  # (W, b) of the last layer; only the defect checker needs it (suspect_areas)

    def run(self, x, *names):
        """The named outputs ("prob", "gap" or "fmap") for a stack of 224 x 224 RGB images (0-255)."""
        parts = []
        for i in range(0, len(x), self.batch):
            with OnnxModel._turn:
                parts.append(self.session.run(list(names), {"image": np.asarray(x[i:i + self.batch], dtype="float32")}))
        return [np.concatenate(p) for p in zip(*parts)]

    def predict(self, x):
        return self.run(x, "prob")[0]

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
    preds = model.predict(views)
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
    g = guard.predict(views).ravel()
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
    img = image.convert("RGB")
    W, H = img.size
    fm = guard.run(np.array(img.resize(IMG_SIZE))[None], "fmap")[0][0]
    # gradient of P(bad) = sigmoid(mean(fmap) . W + b) with respect to the feature map, averaged over its cells
    W_top, b_top = guard.top
    p = 1 / (1 + np.exp(-(fm.mean(axis=(0, 1)) @ W_top[:, 0] + b_top[0])))
    weights = W_top[:, 0] * p * (1 - p) / (fm.shape[0] * fm.shape[1])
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
    bead = find_bead(img)
    if bead is not None:
        # keep only suspect areas that touch the weld bead or its toes
        axis, lo, hi, start, end = bead
        m = 0.75 * (hi - lo)
        k = 0 if axis == "x" else 1
        boxes = [b for b in boxes if b[0][k] < hi + m and b[0][k + 2] > lo - m]
    return boxes[:max_boxes], cam


TYPE_LABELS = {
    "porosity": "Porosity", "spatter": "Spatter", "undercut": "Undercut", "burn_through": "Burn-through",
    "crack": "Crack", "lack_of_fusion": "Overlap / cold lap", "uneven_bead": "Uneven bead / humping",
}
TYPE_MIN_PROB = 0.60
# Types the finder is less precise on (test precision: crack 0.25, porosity 0.54, burn-through 0.79)
# must be much more certain before they are marked.
TYPE_MIN_BY_TYPE = {"crack": 0.99, "porosity": 0.90, "burn_through": 0.90}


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


def _smooth(p, frac=0.04):
    k = max(3, int(len(p) * frac)) | 1
    return np.convolve(p, np.ones(k) / k, mode="same")


def _find_bead_bright(a, sc, mh, mw):
    """Fallback bead finder: a raised bead shows a strong bright ridge and/or shadow band across the plate.
    a = small grey photo. Same return format as find_bead (original pixels), or None."""
    h, w = a.shape
    core = a[mh:h - mh, mw:w - mw]
    best = None
    for axis, prof, off in (("x", core.mean(0), mw), ("y", core.mean(1), mh)):
        p = _smooth(prof)
        n = len(p)
        e = max(2, int(n * 0.03))  # ignore the very ends (photo edge fall-off)
        base = float(np.median(p))
        dev = np.abs(p - base)
        dev[:e] = 0
        dev[n - e:] = 0
        i = int(np.argmax(dev))
        contrast = dev[i] / (base + 1e-6)
        near = np.arange(max(0, i - int(0.25 * n)), min(n, i + int(0.25 * n) + 1))
        on = near[dev[near] >= 0.3 * dev[i]]
        lo, hi = int(on.min()), int(on.max()) + 1
        if best is None or contrast > best[0]:
            best = (contrast, axis, lo + off, hi + off, (hi - lo) / n)
    contrast, axis, lo, hi, width = best
    if contrast < 0.35 or width > 0.4 or width < 0.04:
        return None
    length = h if axis == "x" else w
    return axis, lo / sc, hi / sc, 0.0, length / sc


def find_bead(image, size=320):
    """Locate a straight weld bead (running vertically or horizontally) from its ripple texture.
    Returns (axis, lo, hi, start, end) in original pixels: axis "x" = the bead runs top to bottom and
    spans columns lo..hi, from row start to row end (axis "y" = the same, turned 90 degrees).
    Returns None when no clear bead is found (then the whole photo is scanned)."""
    from PIL import ImageFilter
    gray = image.convert("L")
    W, H = gray.size
    sc = size / max(W, H)
    small = gray.resize((max(8, int(W * sc)), max(8, int(H * sc))))
    a = np.asarray(small, dtype="float32")
    tex = np.abs(a - np.asarray(small.filter(ImageFilter.GaussianBlur(3)), dtype="float32"))
    h, w = tex.shape
    mh, mw = int(h * 0.08), int(w * 0.08)  # ignore the photo border (hands, bench edges)
    core = tex[mh:h - mh, mw:w - mw]
    best = None
    for axis, prof, off in (("x", core.mean(0), mw), ("y", core.mean(1), mh)):
        p = _smooth(prof)
        base = float(np.median(p))
        i = int(np.argmax(p))
        contrast = (p[i] - base) / (base + 1e-6)
        half = base + 0.5 * (p[i] - base)
        lo = hi = i
        while lo > 0 and p[lo - 1] >= half:
            lo -= 1
        while hi < len(p) - 1 and p[hi + 1] >= half:
            hi += 1
        if best is None or contrast > best[0]:
            best = (contrast, axis, lo + off, hi + 1 + off, (hi - lo + 1) / len(p))
    contrast, axis, lo, hi, width = best
    if contrast < 0.6 or width > 0.45:
        # rough plate texture can hide the bead's ripples: try its light/shadow profile instead
        return _find_bead_bright(np.asarray(small, dtype="float32"), sc, mh, mw)
    # along the bead: keep the stretch where the band is clearly textured (stops at the plate ends)
    band = tex[:, lo:hi] if axis == "x" else tex[lo:hi, :].T
    along = _smooth(band.mean(1), 0.03)
    on = np.where(along >= 0.45 * np.percentile(along, 90))[0]
    start, end = (int(on.min()), int(on.max()) + 1) if len(on) else (0, len(along))
    return axis, lo / sc, hi / sc, start / sc, end / sc


def _scan_windows(W, H, bead):
    """Square windows: along the bead when one is found, otherwise over the whole photo."""
    boxes = []
    if bead is None:
        for frac in (0.22, 0.38):
            side = max(48, int(min(W, H) * frac))
            step = max(16, side // 2)
            for y in range(0, max(1, H - side) + 1, step):
                for x in range(0, max(1, W - side) + 1, step):
                    boxes.append((x, y, min(W, x + side), min(H, y + side)))
        return boxes
    axis, lo, hi, start, end = bead
    across = W if axis == "x" else H
    length = H if axis == "x" else W
    bw = hi - lo
    centre = (lo + hi) / 2
    short = min(W, H)
    base_side = int(np.clip(2.2 * bw, 0.12 * short, 0.40 * short))
    for side in (base_side, int(min(short, base_side * 1.6))):
        side = max(48, side)
        step = max(16, side // 2)
        a0 = int(np.clip(centre - side / 2, 0, max(0, across - side)))
        first = int(np.clip(start - side / 4, 0, max(0, length - side)))
        last = int(np.clip(end - side * 3 / 4, first, max(0, length - side)))
        for t in range(first, last + 1, step):
            boxes.append((a0, t, a0 + side, t + side) if axis == "x" else (t, a0, t + side, a0 + side))
        # make sure the far end of the bead is covered
        boxes.append((a0, last, a0 + side, last + side) if axis == "x" else (last, a0, last + side, a0 + side))
    return [(max(0, x0), max(0, y0), min(W, x1), min(H, y1)) for x0, y0, x1, y1 in dict.fromkeys(boxes)]


# Spatter is checked only in the heat-affected zone (HAZ): about 20 mm either side of the weld.
# A photo has no ruler, so the bead is the scale: a typical SMAW cap is about 10 mm wide,
# so 20 mm is about 2 bead widths from each bead edge. Spatter further out is ignored.
HAZ_MM = 20
BEAD_MM = 10
SPATTER_MIN = 0.80
MAX_SPATTER_AREAS = 3


def haz_zone(image, bead=None):
    """(axis, lo, hi, start, end) of the HAZ band in pixels (bead edges +- 20 mm), or None."""
    bead = bead if bead is not None else find_bead(image)
    if bead is None:
        return None
    axis, lo, hi, start, end = bead
    W, H = image.size
    bw = max(hi - lo, 0.03 * min(W, H))
    haz = bw * HAZ_MM / BEAD_MM
    across = W if axis == "x" else H
    return axis, max(0.0, lo - haz), min(float(across), hi + haz), start, end


def _haz_windows(W, H, bead, zone):
    """Small windows covering the HAZ band (for spatter)."""
    axis, lo, hi, start, end = bead
    _, z0, z1, _, _ = zone
    short = min(W, H)
    side = int(np.clip(1.5 * (hi - lo), 0.08 * short, 0.16 * short))
    side = max(40, side)
    step = max(12, side // 2)
    boxes = []
    for a in range(int(z0), max(int(z0), int(z1) - side) + 1, step):
        for t in range(int(start), max(int(start), int(end) - side) + 1, step):
            boxes.append((a, t, a + side, t + side) if axis == "x" else (t, a, t + side, a + side))
    return [(max(0, x0), max(0, y0), min(W, x1), min(H, y1)) for x0, y0, x1, y1 in boxes]


def _classify(types_model, guard, img, windows):
    batch = np.stack([np.asarray(img.crop(box).resize(IMG_SIZE)) for box in windows])
    probs = types_model.predict(batch)
    g = guard.predict(batch).ravel() if guard is not None else np.ones(len(windows))
    return probs, g


def detect_defect_types(types_model, types, image, max_marks=6, min_prob=TYPE_MIN_PROB, guard=None,
                        guard_min=GUARD_MIN):
    """Find the weld bead and scan it with overlapping windows (two sizes); classify each window into a
    defect type. Spatter is looked for separately in the HAZ (bead edges +- 20 mm) with smaller windows;
    the strongest non-overlapping spatter spots are marked. A window counts only when the type finder is sure it shows a defect and,
    if a defect checker is given, the checker also rates that window as defective (two models must agree).
    Returns [(box, type_key, probability)], strongest first."""
    img = image.convert("RGB")
    W, H = img.size
    bead = find_bead(img)
    windows = _scan_windows(W, H, bead)
    if not windows:
        return []
    no_def = types.index("no_defect") if "no_defect" in types else None
    sp = types.index("spatter") if "spatter" in types else None
    probs, g = _classify(types_model, guard, img, windows)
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
        if bead is not None and k == sp:
            continue  # spatter comes from the HAZ scan below
        if p[k] >= max(min_prob, TYPE_MIN_BY_TYPE.get(types[k], 0)) and p_nd < 0.3:
            dets.append((box, types[k], float(p[k])))
    out, per_type = [], {}
    for d in _nms(dets):
        if per_type.get(d[1], 0) < 3:
            per_type[d[1]] = per_type.get(d[1], 0) + 1
            out.append(d)
    out = out[:max_marks - (MAX_SPATTER_AREAS if bead is not None and sp is not None else 0)]

    if bead is not None and sp is not None:
        zone = haz_zone(img, bead)
        hw = _haz_windows(W, H, bead, zone)
        if hw:
            hp, hg = _classify(types_model, guard, img, hw)
            hits = []
            for box, p, gb in zip(hw, hp, hg):
                p_nd = p[no_def] if no_def is not None else 0
                if gb >= guard_min and p[sp] >= max(SPATTER_MIN, min_prob) and p_nd < 0.3:
                    hits.append((box, float(p[sp])))
            # small separate boxes on the strongest spatter spots (no box may overlap another)
            kept = []
            for box, prob in sorted(hits, key=lambda h: -h[1]):
                if all(box[2] <= k[0] or k[2] <= box[0] or box[3] <= k[1] or k[3] <= box[1] for k, _ in kept):
                    kept.append((box, prob))
                if len(kept) == MAX_SPATTER_AREAS:
                    break
            out += [(box, "spatter", prob) for box, prob in kept]
    return sorted(out, key=lambda d: -d[2])[:max_marks]


# v3.1 defect marker: a small layer on top of the type finder, retrained on the lecturers' own red-box marks on
# PBS coupons (spatter, incomplete weld = lack of fusion, uneven bead, undercut) + augmented copies.
# Fair test (one coupon left out at a time, 20 PBS photos, 62 lecturer boxes): finds 30/62 boxes (old 10/62),
# 46/52 marks on a lecturer box (old 17/21), 0 false marks on 8 good welds (old 10).


def overlaps(a, b, frac=0.3):
    """True when boxes a and b share more than frac of the smaller box."""
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return small > 0 and inter > frac * small


def detect_defect_marks(types_model, head, cfg, image):
    """Scan the bead + HAZ windows and mark the defects the lecturer-trained layer is sure about.
    head = dict(mu, sd, W, b) from weld_defect_marks_head.npz, cfg = weld_defect_marks_head.json.
    Returns [(box, type_key, probability)], strongest first."""
    img = image.convert("RGB")
    W, H = img.size
    bead = find_bead(img)
    windows = _scan_windows(W, H, bead)
    if bead is not None:
        windows += _haz_windows(W, H, bead, haz_zone(img, bead))
    if not windows:
        return []
    batch = np.stack([np.asarray(img.crop(box).resize(IMG_SIZE), dtype="float32") for box in windows])
    E = types_model.run(batch, "gap")[0]
    z = ((E - head["mu"]) / head["sd"]) @ head["W"] + head["b"]
    z -= z.max(1, keepdims=True)
    P = np.exp(z)
    P /= P.sum(1, keepdims=True)
    classes = cfg["classes"]
    thr = float(cfg.get("threshold", 0.95))
    dets = []
    for box, p in zip(windows, P):
        k = int(np.argmax(p[1:])) + 1
        if p[k] >= thr:
            dets.append((box, classes[k], float(p[k])))
    return _nms(dets)[:int(cfg.get("max_marks", 6))]


# v3.2 spatter-spot finder: spatter balls / pits are small round spots on the plate beside the bead. They are found
# by shape (multi-scale Laplacian-of-Gaussian blobs that are round, not edges or lines), scored against the plate's
# own grain level, only on the steel plate (colour like the plate beside the bead, edges removed), inside the HAZ.
def spatter_spots(image, bead=None, k=6.0, sig_fr=(0.035, 0.05, 0.07), round_min=0.5):
    """[(cx, cy, r, score)] strongest first, in pixels."""
    import cv2
    img = image.convert("RGB")
    a = np.asarray(img.convert("L"), dtype="float32")
    H, Wd = a.shape
    bead = bead if bead is not None else find_bead(img)
    if bead is None:
        return []
    axis, lo, hi, start, end = bead
    bw = max(hi - lo, 0.03 * min(Wd, H))
    _, z0, z1, _, _ = haz_zone(img, bead)
    yy, xx = np.mgrid[0:H, 0:Wd]
    across = xx if axis == "x" else yy
    along = yy if axis == "x" else xx
    plate = ((across < lo - 0.12 * bw) | (across > hi + 0.12 * bw)) & (across >= z0) & (across <= z1) & \
            (along >= start) & (along <= end)
    labb = cv2.GaussianBlur(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2LAB).astype("float32"), (0, 0), max(3.0, 0.5 * bw))
    alen = end - start
    mid = (along >= start + 0.15 * alen) & (along <= end - 0.15 * alen)
    side = (((across > lo - 1.2 * bw) & (across < lo - 0.3 * bw)) | ((across > hi + 0.3 * bw) & (across < hi + 1.2 * bw))) & mid
    if side.sum() < 50:
        return []
    dist = np.sqrt(((labb - np.median(labb[side], 0)) ** 2).sum(-1))
    thr = max(14.0, float(np.percentile(dist[side], 90)) * 1.6)
    pm = ((dist < thr) | ((np.abs(across - (lo + hi) / 2) < 0.8 * bw) & mid)).astype("uint8")
    _, cc = cv2.connectedComponents(pm, connectivity=4)
    ids = np.unique(cc[side & (pm > 0)])
    pm = np.isin(cc, ids[ids > 0]).astype("uint8")
    er = int(max(3, 0.35 * bw)) | 1
    plate &= cv2.erode(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er, er))) > 0
    e = int(0.02 * min(Wd, H)) + 2
    plate[:e] = plate[-e:] = False
    plate[:, :e] = plate[:, -e:] = False
    if plate.sum() < 100:
        return []
    best = np.zeros_like(a)
    rad = np.zeros_like(a)
    for f in sig_fr:
        s = max(1.2, f * bw)
        g = cv2.GaussianBlur(a, (0, 0), s)
        dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
        dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
        dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
        tr = dxx + dyy
        root = np.sqrt(((dxx - dyy) / 2) ** 2 + dxy ** 2)
        l1, l2 = tr / 2 + root, tr / 2 - root
        lmax, lmin = np.maximum(np.abs(l1), np.abs(l2)), np.minimum(np.abs(l1), np.abs(l2))
        roundish = (l1 * l2 > 0) & (lmin > round_min * lmax)  # a spot, not an edge or a line
        L = s * s * tr
        v = L[plate]
        mad = float(np.median(np.abs(v - np.median(v)))) * 1.4826 + 1e-3
        r = np.abs(L) / mad * roundish
        upd = r > best
        best[upd] = r[upd]
        rad[upd] = s * 1.414
    best[~plate] = 0
    win = int(max(5, 0.12 * bw)) | 1
    peak = (best == cv2.dilate(best, np.ones((win, win), "uint8"))) & (best > k)
    ys, xs = np.nonzero(peak)
    return sorted([(float(x), float(y), float(rad[y, x]), float(best[y, x])) for y, x in zip(ys, xs)], key=lambda t: -t[3])


def detect_spatter_spots(image, min_score=12.0, max_boxes=4):
    """Boxes around groups of clear spatter spots: [(box, "spatter", probability-like score)]."""
    img = image.convert("RGB")
    bead = find_bead(img)
    if bead is None:
        return []
    spots = [t for t in spatter_spots(img, bead) if t[3] >= min_score]
    if not spots:
        return []
    W, H = img.size
    bw = bead[2] - bead[1]
    groups = []
    for s in spots:
        for g in groups:
            if any((s[0] - t[0]) ** 2 + (s[1] - t[1]) ** 2 < (0.9 * bw) ** 2 for t in g):
                g.append(s)
                break
        else:
            groups.append([s])
    out, pad = [], 0.25 * bw
    for g in groups:
        box = (int(max(0, min(t[0] - t[2] for t in g) - pad)), int(max(0, min(t[1] - t[2] for t in g) - pad)),
               int(min(W, max(t[0] + t[2] for t in g) + pad)), int(min(H, max(t[1] + t[2] for t in g) + pad)))
        top = max(t[3] for t in g)
        out.append((box, "spatter", float(min(0.99, 0.7 + top / 100)), sum(t[3] for t in g)))
    out.sort(key=lambda d: -d[3])
    return [d[:3] for d in out[:max_boxes]]


# v3.3 retrained 'bad' detector (from the laptop auto-retrain, PBS coupons): a small layer on the GAP features of
# the PBS specimen model + the defect checker, averaged over 32 random crops. When it gives P(bad) >= 0.70 the weld
# is reported Bad. Fair test (one coupon left out at a time, 55 PBS photos): 43/55 vs 40/55 without it.
def confirm_spots(types_model, head, image, spots, min_prob=0.5):
    """v4.0.4: keep a spatter spot only when the lecturer-trained layer also sees spatter there.
    The spot finder goes by shape alone, so chalk writing and heat marks looked like spatter to it."""
    if not spots or min_prob <= 0:
        return spots
    img = image.convert("RGB")
    W, H = img.size
    crops = []
    for (x0, y0, x1, y1), _, _ in spots:
        sd = min(max(x1 - x0, y1 - y0) * 1.15, W, H)
        x, y = min(max(0, (x0 + x1) / 2 - sd / 2), W - sd), min(max(0, (y0 + y1) / 2 - sd / 2), H - sd)
        crops.append(np.asarray(img.crop((int(x), int(y), int(x + sd), int(y + sd))).resize(IMG_SIZE), dtype="float32"))
    z = ((types_model.run(np.stack(crops), "gap")[0] - head["mu"]) / head["sd"]) @ head["W"] + head["b"]
    z -= z.max(1, keepdims=True)
    P = np.exp(z)
    P /= P.sum(1, keepdims=True)
    return [s for s, p in zip(spots, P) if p[1] >= min_prob]


def _random_views(img, n, rng):
    W, H = img.size
    out = []
    for _ in range(n):
        s = rng.uniform(0.6, 1.0)
        cw, ch = int(W * s), int(H * s)
        x, y = rng.integers(0, W - cw + 1), rng.integers(0, H - ch + 1)
        c = img.crop((x, y, x + cw, y + ch))
        if rng.random() < 0.5:
            c = c.transpose(Image.FLIP_LEFT_RIGHT)
        if rng.random() < 0.5:
            c = c.transpose(Image.ROTATE_180)
        out.append(np.asarray(c.resize((224, 224)), dtype="float32"))
    return np.stack(out)


def bad_head_probs(model, guard, head, image, n=32):
    """[P(good), P(moderate), P(bad)] from the retrained grading layer (same crops for the same photo)."""
    import hashlib
    img = image.convert("RGB")
    key = hashlib.md5(img.tobytes()).hexdigest()
    a = _random_views(img, n, np.random.default_rng(int(key[:8], 16)))
    E = np.concatenate([model.run(a, "gap")[0], guard.run(a, "gap")[0]], 1)
    z = ((E - head["mu"]) / head["sd"]) @ head["W"] + head["b"]
    z -= z.max(1, keepdims=True)
    P = np.exp(z)
    return (P / P.sum(1, keepdims=True)).mean(0)


def _dashed(d, p0, p1, colour, width, dash=18):
    (x0, y0), (x1, y1) = p0, p1
    n = max(1, int(max(abs(x1 - x0), abs(y1 - y0)) / dash))
    for i in range(0, n, 2):
        a, b = i / n, min(1, (i + 1) / n)
        d.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)],
               fill=colour, width=width)


def draw_defect_types(image, dets, colour=(248, 113, 113), show_haz=True):
    """Copy of the photo with numbered, named boxes around detected defect types,
    and dashed lines at the HAZ limits (bead edges +- 20 mm) where spatter is checked."""
    img = image.convert("RGB").copy()
    W, H = img.size
    d = ImageDraw.Draw(img, "RGBA")
    lw = max(3, int(min(W, H) / 150))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(14, int(min(W, H) / 30)))
    except Exception:
        font = ImageFont.load_default()
    zone = haz_zone(img) if show_haz else None
    if zone is not None:
        axis, z0, z1, start, end = zone
        hc = (250, 204, 21, 220)
        for z in (z0, z1):
            if axis == "x":
                _dashed(d, (z, start), (z, end), hc, max(2, lw // 2))
            else:
                _dashed(d, (start, z), (end, z), hc, max(2, lw // 2))
        try:
            sfont = ImageFont.truetype("DejaVuSans.ttf", max(12, int(min(W, H) / 40)))
        except Exception:
            sfont = font
        tag = f" HAZ ±{HAZ_MM} mm "
        tx, ty = (z1 + lw, start + lw) if axis == "x" else (start + lw, z1 + lw)
        tb = d.textbbox((0, 0), tag, font=sfont)
        tx, ty = min(tx, W - (tb[2] - tb[0]) - lw), min(ty, H - (tb[3] - tb[1]) - lw)
        d.rectangle([tx, ty, tx + tb[2] - tb[0], ty + tb[3] - tb[1] + lw], fill=(0, 0, 0, 150))
        d.text((tx, ty - tb[1]), tag, fill=hc, font=sfont)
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
