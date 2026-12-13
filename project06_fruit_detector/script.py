# ---- c01 ----
import os, time, zipfile, urllib.request, glob, re, shutil, collections
import numpy as np, pandas as pd

# A small public set of fruit photos with one box drawn around each fruit
DATA = ("https://www.kaggle.com/api/v1/datasets/download/"
        "afsananadia/fruits-images-dataset-object-detection")
if not os.path.exists("fruits.zip"):
    urllib.request.urlretrieve(DATA, "fruits.zip")
    zipfile.ZipFile("fruits.zip").extractall("fruits")
print(f"fruits.zip {os.path.getsize('fruits.zip') / 1e6:.1f} MB")
print(sorted(os.listdir("fruits")))


# ---- c02 ----
# pair every photo with its label file; the file names are messy, so we clean them
def key(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[^a-z0-9_]", "", stem.lower())

def fruit_name(k):
    name = k.split("_", 1)[1]
    return {"lichi": "litchi", "hogpulm": "hogplum"}.get(name, name)

rows = []
for part, folder in [("official train", "fruits/Train File/Train File"),
                     ("test", "fruits/Test File/Test File")]:
    labels = {key(p): p for p in glob.glob(folder + "/*.txt")}
    for img in sorted(glob.glob(folder + "/*.jp*g")):
        k = key(img)
        boxes = [list(map(float, l.split()[1:5])) for l in
                 open(labels[k]).read().splitlines() if l.strip()]
        rows.append({"part": part, "path": img, "fruit": fruit_name(k), "boxes": boxes})
meta = pd.DataFrame(rows)
classes = sorted(meta.fruit.unique())
meta["label"] = meta.fruit.map({c: i for i, c in enumerate(classes)})
meta["n_boxes"] = meta.boxes.map(len)

print(f"{len(meta)} photos, {len(classes)} fruits: {', '.join(classes)}")
print(meta.groupby("part").size().to_dict())
print("boxes per photo (official train):",
      meta[meta.part == "official train"].n_boxes.value_counts().sort_index().to_dict())
print("boxes per photo (test):",
      meta[meta.part == "test"].n_boxes.value_counts().to_dict())
print(meta.groupby(["part", "fruit"]).size().unstack(0).T.to_string())


# ---- c03 ----
from PIL import Image
sizes = np.array([Image.open(p).size for p in meta.path])
wid, hei = sizes[:, 0], sizes[:, 1]
print(f"width  {wid.min()} to {wid.max()}, median {np.median(wid):.0f}")
print(f"height {hei.min()} to {hei.max()}, median {np.median(hei):.0f}")

# how much of the photo does a fruit fill?
# a box is (x centre, y centre, width, height), all as shares of the photo
area = np.array([w * h for bs in meta.boxes for (_, _, w, h) in bs])
print(f"box area as a share of the photo: median {np.median(area):.0%}, "
      f"10th percentile {np.percentile(area, 10):.0%}, "
      f"90th percentile {np.percentile(area, 90):.0%}")


# ---- c04 ----
# our own split: the official test photos stay locked away, the official training
# photos are cut into 260 to learn from and 60 to choose settings with
rng = np.random.RandomState(7)
meta["part2"] = meta.part
tr = meta[meta.part == "official train"]
for f, grp in tr.groupby("fruit"):
    pick = rng.permutation(grp.index)
    meta.loc[pick[:max(1, round(len(grp) * 0.2))], "part2"] = "valid"
meta.loc[meta.part2 == "official train", "part2"] = "train"
print("photos per part:", meta.part2.value_counts().to_dict())

# write the folders the detector library expects: images/ and labels/ per part
shutil.rmtree("yolo", ignore_errors=True)
for part, grp in meta.groupby("part2"):
    os.makedirs(f"yolo/{part}/images"); os.makedirs(f"yolo/{part}/labels")
    for n, (i, r) in enumerate(grp.iterrows()):
        name = f"{n:03d}_{r.fruit}"
        img = Image.open(r.path).convert("RGB")
        img.thumbnail((800, 800))                 # one 4000 x 6000 photo would be slow
        img.save(f"yolo/{part}/images/{name}.jpg", quality=92)
        with open(f"yolo/{part}/labels/{name}.txt", "w") as f:
            for b in r.boxes:
                f.write(f"{r.label} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\n")
        meta.loc[i, "file"] = f"yolo/{part}/images/{name}.jpg"
with open("fruits.yaml", "w") as f:
    f.write(f"path: {os.getcwd()}/yolo\ntrain: train/images\nval: valid/images\n"
            f"test: test/images\nnames:\n")
    for i, c in enumerate(classes):
        f.write(f"  {i}: {c}\n")
print(open("fruits.yaml").read())


# ---- c05 ----
# the two ideas every detection score is built on
def iou(a, b):
    # intersection over union of two boxes given as (x1, y1, x2, y2)
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union

def corners(b):
    # (x centre, y centre, width, height) -> (x1, y1, x2, y2), all between 0 and 1
    return (b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2)

whole = (0, 0, 1, 1)
print("a box around the whole photo, against the true boxes of the valid photos:")
ious = [iou(whole, corners(b)) for bs in meta[meta.part2 == "valid"].boxes for b in bs]
print(f"  mean IoU {np.mean(ious):.2f}, share with IoU of 0.5 or more "
      f"{np.mean(np.array(ious) >= 0.5):.0%}")
# a box with the average shape of the training boxes
train_boxes = np.array([b for bs in meta[meta.part2 == "train"].boxes for b in bs])
avg = corners(train_boxes.mean(0))
ious = [iou(avg, corners(b)) for bs in meta[meta.part2 == "valid"].boxes for b in bs]
print("the average training box, always the same, on the valid photos:")
print(f"  mean IoU {np.mean(ious):.2f}, share with IoU of 0.5 or more "
      f"{np.mean(np.array(ious) >= 0.5):.0%}")
print(f"  and guessing the fruit among {len(classes)} is right "
      f"{1 / len(classes):.0%} of the time")


# ---- c06 ----
# baseline: a detector that already knows 80 everyday objects (trained on COCO)
from ultralytics import YOLO
coco = YOLO("yolo11n.pt")
print("COCO classes that are also in our set:",
      [c for c in classes if c in coco.names.values()])
print("fruits it has never been taught:",
      [c for c in classes if c not in coco.names.values()])

def top_detection(model, path, conf=0.05):
    # the single most confident box of a photo:
    # (class name, confidence, x1 y1 x2 y2), the corners as shares of the photo
    r = model.predict(path, conf=conf, verbose=False, imgsz=416, device="cpu")[0]
    if len(r.boxes) == 0:
        return None
    i = int(r.boxes.conf.argmax())
    return (r.names[int(r.boxes.cls[i])], float(r.boxes.conf[i]),
            tuple(r.boxes.xyxyn[i].tolist()))

def all_boxes(model, path, conf=0.25):
    # every box above the confidence limit, in the same form
    r = model.predict(path, conf=conf, verbose=False, imgsz=416, device="cpu")[0]
    return [(r.names[int(c)], float(s), tuple(b)) for c, s, b in
            zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn.tolist())]

test = meta[meta.part2 == "test"]
known = test[test.fruit.isin(["apple", "banana", "orange"])]
right = 0
for _, r in known.iterrows():
    d = top_detection(coco, r.file)
    right += bool(d and d[0] == r.fruit and iou(d[2], corners(r.boxes[0])) >= 0.5)
print(f"zero training, apple banana orange only ({len(known)} test photos): "
      f"right fruit and box in {right}, that is {right / len(known):.0%}")
print(f"all 10 fruits ({len(test)} test photos): at most {right / len(test):.0%}")


# ---- c07 ----
# the same small detector, learning from our 260 photos with no pretraining at all
EPOCHS = 40
common = dict(data="fruits.yaml", epochs=EPOCHS, imgsz=416, batch=16, workers=2,
              device="cpu", plots=False, verbose=False, seed=0, project="runs")
t0 = time.time()
YOLO("yolo11n.yaml").train(name="scratch", exist_ok=True, **common)   # random weights
print(f"scratch: {EPOCHS} epochs took {time.time() - t0:.0f} seconds")


# ---- c08 ----
# the same detector, but starting from the COCO weights: this is transfer learning
t0 = time.time()
YOLO("yolo11n.pt").train(name="pretrained", exist_ok=True, **common)
print(f"pretrained: {EPOCHS} epochs took {time.time() - t0:.0f} seconds")


# ---- c09 ----
def curve(name):
    log = pd.read_csv(f"runs/detect/runs/{name}/results.csv")
    log.columns = [c.strip() for c in log.columns]
    return log
curves = {n: curve(n) for n in ["scratch", "pretrained"]}
print("epoch   scratch mAP50   pretrained mAP50   (on the 60 valid photos)")
for e in [1, 5, 10, 20, 30, 40]:
    print(f"{e:4d}   {curves['scratch']['metrics/mAP50(B)'][e - 1]:12.3f}"
          f"   {curves['pretrained']['metrics/mAP50(B)'][e - 1]:15.3f}")


# ---- c10 ----
# the final exam: the 80 test photos, seen for the first time
models = {n: YOLO(f"runs/detect/runs/{n}/weights/best.pt")
          for n in ["scratch", "pretrained"]}
exam = {}
print("model          precision  recall  mAP50  mAP50-95")
for n, m in models.items():
    r = m.val(data="fruits.yaml", split="test", imgsz=416, batch=16, device="cpu",
              plots=False, verbose=False, workers=0)
    exam[n] = r
    b = r.box
    print(f"{n:12s}   {b.mp:8.3f}  {b.mr:6.3f}  {b.map50:5.3f}  {b.map:8.3f}")
print()
print("pretrained, average precision at IoU 0.5 for each fruit:")
for c, ap in zip(exam["pretrained"].box.ap_class_index, exam["pretrained"].box.ap50):
    print(f"  {classes[int(c)]:10s} {ap:.3f}")


# ---- c11 ----
# a plainer score: does the most confident box have the right fruit and a good fit?
def judge(model, frame, conf=0.05):
    out = []
    for _, r in frame.iterrows():
        d = top_detection(model, r.file, conf)
        truth = corners(r.boxes[0])
        # is the labelled fruit among ALL boxes drawn above 0.25, not just the top one?
        seen = any(n == r.fruit and iou(b, truth) >= 0.5
                   for n, _, b in all_boxes(model, r.file))
        # how many confident boxes (0.5 or more) carry the right name?
        several = sum(n == r.fruit for n, s, _ in all_boxes(model, r.file, 0.5))
        if d is None:
            out.append(dict(fruit=r.fruit, said=None, conf=0.0, iou=0.0,
                            seen=seen, several=several))
        else:
            out.append(dict(fruit=r.fruit, said=d[0], conf=d[1], iou=iou(d[2], truth),
                            seen=seen, several=several))
    res = pd.DataFrame(out)
    res["right_fruit"] = res.said == res.fruit
    res["good_box"] = res.iou >= 0.5
    res["ok"] = res.right_fruit & res.good_box
    return res

verdict = {n: judge(m, test) for n, m in models.items()}
print("model          right fruit   box fits   both")
for n, v in verdict.items():
    print(f"{n:12s}   {v.right_fruit.mean():10.1%}  {v.good_box.mean():9.1%}  "
          f"{v.ok.mean():5.1%}   seen at all: {v.seen.mean():.1%}")

v = verdict["pretrained"]
boot = np.random.RandomState(0)
rates = [v.ok.to_numpy()[boot.randint(0, len(v), len(v))].mean() for _ in range(2000)]
print(f"pretrained, both right: {v.ok.mean():.1%}, 95% range "
      f"{np.percentile(rates, 2.5):.1%} to {np.percentile(rates, 97.5):.1%} "
      f"(80 photos is a small exam)")


# ---- c12 ----
# where does the pretrained detector go wrong?
v = verdict["pretrained"]
print(f"{(~v.ok).sum()} of {len(v)} test photos not fully right")
print(f"  wrong fruit, box fine : {(~v.right_fruit & v.good_box).sum()}")
print(f"  right fruit, box off  : {(v.right_fruit & ~v.good_box).sum()}")
print(f"  both wrong            : {(~v.right_fruit & ~v.good_box).sum()}")
print(f"  nothing found at all  : {v.said.isna().sum()}")
print()
print(f"photos where the model is confident (0.5 or more) about two or more boxes of")
print(f"the right fruit, while the label has one: {(v.several >= 2).sum()} of {len(v)}")
multi = v.several >= 2
print(f"  and of those, the labelled fruit was among the boxes in "
      f"{v.seen[multi].mean():.0%}")
print()
print("most common mix ups (true fruit -> guessed):")
wrong = v[~v.right_fruit].groupby(["fruit", "said"]).size().sort_values(ascending=False)
for (a, b), n in wrong.head(5).items():
    print(f"  {n}  {a} -> {b}")
print()
print("share of test photos fully right, by fruit:")
print(v.groupby("fruit").ok.mean().sort_values().round(2).to_string())


# ---- c13 ----
# when to trust a box: keep only the answers whose confidence is high enough
v = verdict["pretrained"]
print("threshold   photos answered   fully right among answered")
for t in [0.0, 0.25, 0.5, 0.7, 0.9]:
    keep = v.conf >= t
    print(f"  {t:4.2f}        {keep.mean():6.1%}            {v.ok[keep].mean():6.1%}")


# ---- c14 ----
# trap: the test photos each hold ONE fruit, so what happens with two?
# stick two test photos side by side and see whether both fruits are found
from PIL import Image
def side_by_side(a, b, height=416):
    ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    ia = ia.resize((round(ia.width * height / ia.height), height))
    ib = ib.resize((round(ib.width * height / ib.height), height))
    both = Image.new("RGB", (ia.width + ib.width, height))
    both.paste(ia, (0, 0)); both.paste(ib, (ia.width, 0))
    return both, ia.width / both.width, ib.width / both.width

rng = np.random.RandomState(3)
found_both = found_one = n = 0
for _ in range(60):
    i, j = rng.choice(len(test), 2, replace=False)
    a, b = test.iloc[i], test.iloc[j]
    if a.fruit == b.fruit:
        continue
    img, wa, wb = side_by_side(a.file, b.file)
    img.save("pair.jpg")
    r = models["pretrained"].predict("pair.jpg", conf=0.25, verbose=False,
                                     imgsz=416 * 2, device="cpu")[0]
    n += 1
    hits = 0
    for truth, name, x0, w in [(a.boxes[0], a.fruit, 0, wa),
                               (b.boxes[0], b.fruit, wa, wb)]:
        t = corners(truth); t = (x0 + t[0] * w, t[1], x0 + t[2] * w, t[3])
        for k in range(len(r.boxes)):
            same = r.names[int(r.boxes.cls[k])] == name
            if same and iou(r.boxes.xyxyn[k].tolist(), t) >= 0.5:
                hits += 1; break
    found_both += hits == 2; found_one += hits == 1
print(f"{n} photos with two different fruits side by side")
print(f"  both found with the right name and box: {found_both}  ({found_both / n:.0%})")
print(f"  only one found: {found_one}  ({found_one / n:.0%})")


# ---- c15 ----
# the demo: a photo in, boxes and names out
from PIL import ImageDraw
def detect(path, conf=0.25):
    # every box above the confidence limit, as (fruit, confidence, x1, y1, x2, y2)
    r = models["pretrained"].predict(path, conf=conf, verbose=False,
                                     imgsz=416, device="cpu")[0]
    return [(r.names[int(c)], float(s), *map(float, b))
            for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]

def draw(path, found, out):
    img = Image.open(path).convert("RGB")
    pen = ImageDraw.Draw(img)
    for name, score, x1, y1, x2, y2 in found:
        pen.rectangle((x1, y1, x2, y2), outline=(220, 40, 60), width=4)
        pen.text((x1 + 6, y1 + 4), f"{name} {score:.0%}", fill=(255, 255, 255))
    img.save(out)

for i in [0, 41]:
    row = test.iloc[i]
    print(f"{os.path.basename(row.file)} (really {row.fruit}):")
    for name, score, *box in detect(row.file):
        print(f"   {name:10s} {score:5.1%}  box {[round(x) for x in box]}")

# a photo with no fruit at all
Image.fromarray(np.full((300, 400, 3), (120, 160, 200), np.uint8)).save("sky.jpg")
print("sky.jpg (no fruit):", detect("sky.jpg"))


# ---- c16 ----
# pictures for the book: six test photos with the boxes the model drew
tiles = []
for i in [2, 14, 27, 38, 51, 66]:
    row = test.iloc[i]
    draw(row.file, detect(row.file), f"shot{i}.jpg")
    t = Image.open(f"shot{i}.jpg"); t.thumbnail((300, 300))
    tile = Image.new("RGB", (300, 300), "white")
    tile.paste(t, (0, 0))
    tiles.append(tile)
sheet = Image.new("RGB", (900, 600), "white")
for k, tile in enumerate(tiles):
    sheet.paste(tile, ((k % 3) * 300, (k // 3) * 300))
sheet.save("fig_detections.jpg", quality=88)
CURVES = {n: [round(float(x) * 100, 1) for x in c["metrics/mAP50(B)"]]
          for n, c in curves.items()}
FIGKEYS = ["CURVES"]
print("saved fig_detections.jpg")
