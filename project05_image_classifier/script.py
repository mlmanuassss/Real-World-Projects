# ---- c01 ----
import os, time, zipfile, urllib.request            # download and unzip tools
import numpy as np, pandas as pd

# The Oxford-IIIT Pet Dataset: 37 breeds of cats and dogs, about 200 photos each
PETS = ("https://www.kaggle.com/api/v1/datasets/download/"
        "devdgohil/the-oxfordiiit-pet-dataset")
# ImageNet weights for EfficientNet B0 (a small network), from the timm project
WEIGHTS = ("https://github.com/rwightman/pytorch-image-models/releases/download/"
           "v0.1-weights/tf_efficientnet_b0_aa-827b6e33.pth")
for url, path in [(PETS, "pets.zip"), (WEIGHTS, "effnet_b0.pth")]:
    if not os.path.exists(path):                     # download only once
        urllib.request.urlretrieve(url, path)
    print(f"{path:14s} {os.path.getsize(path) / 1e6:8.1f} MB")
if not os.path.exists("pets"):
    zipfile.ZipFile("pets.zip").extractall("pets")
print(sorted(os.listdir("pets")))


# ---- c02 ----
# the official list: one line per image, with breed number and species
cols = ["name", "breed_id", "species_id", "breed_in_species"]
meta = pd.read_csv("pets/annotations/annotations/list.txt", sep=" ", comment="#",
                   names=cols)
meta["label"] = meta.breed_id - 1                    # 0 to 36
meta["species"] = meta.species_id.map({1: "cat", 2: "dog"})
meta["breed"] = meta.name.str.rsplit("_", n=1).str[0].str.replace("_", " ")
meta["path"] = "pets/images/images/" + meta.name + ".jpg"
print(len(meta), "images,", meta.label.nunique(), "breeds")
print(meta.species.value_counts().to_dict())
counts = meta.label.value_counts()
print(f"photos per breed: {counts.min()} to {counts.max()}, "
      f"most common {meta.breed[meta.label == counts.index[0]].iloc[0]}")
print()
print(meta[["name", "breed", "species", "label"]].sample(5, random_state=3)
      .to_string(index=False))


# ---- c03 ----
# photo sizes: they are all different, so every network input needs a fixed size
from PIL import Image
sample = meta.sample(300, random_state=0)
sizes = np.array([Image.open(p).size for p in sample.path])     # (width, height)
w, h = sizes[:, 0], sizes[:, 1]
print(f"width  {w.min()} to {w.max()}, median {np.median(w):.0f}")
print(f"height {h.min()} to {h.max()}, median {np.median(h):.0f}")
ratio = sizes[:, 0] / sizes[:, 1]
print(f"width / height: {ratio.min():.2f} to {ratio.max():.2f}, "
      f"{(abs(ratio - 4 / 3) < 0.05).mean():.0%} are about 4:3")


# ---- c04 ----
# the official split: trainval for learning, test for the final exam
split = {"trainval": "trainval.txt", "test": "test.txt"}
for k, f in split.items():
    listing = pd.read_csv("pets/annotations/annotations/" + f, sep=" ",
                          names=["name", "b", "s", "i"])
    meta.loc[meta.name.isin(listing.name), "part"] = k
# we also hold out a fifth of trainval to tune settings (validation)
from sklearn.model_selection import train_test_split
tv = meta[meta.part == "trainval"]
tr_idx, va_idx = train_test_split(tv.index, test_size=0.2, stratify=tv.label,
                                  random_state=7)
meta.loc[tr_idx, "part"] = "train"
meta.loc[va_idx, "part"] = "valid"
print("photos per part:", meta.part.value_counts().to_dict())
smallest = meta[meta.part == "train"].label.value_counts().min()
print(f"smallest breed in train: {smallest} photos")
print("chance (a lucky guess among 37 breeds):", f"{1 / 37:.1%}")
idx = {k: np.where(meta.part == k)[0] for k in ["train", "valid", "test"]}


# ---- c05 ----
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(4)

def load_square(path, side=224):
    # shrink so the short side is 256, then cut the middle 224 x 224 square
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = 256 / min(w, h)
    img = img.resize((round(w * scale), round(h * scale)), Image.BILINEAR)
    w, h = img.size
    left, top = (w - side) // 2, (h - side) // 2
    return np.asarray(img.crop((left, top, left + side, top + side)))

if not os.path.exists("images224.npy"):
    pix = np.stack([load_square(p) for p in meta.path])         # 7,349 x 224 x 224 x 3
    np.save("images224.npy", pix)
pix = np.load("images224.npy", mmap_mode="r")
print(pix.shape, pix.dtype, f"{pix.nbytes / 1e9:.2f} GB as bytes")


# ---- c06 ----
# baseline: a small convolutional network trained from scratch on 64 x 64 pictures
def small(images):
    # shrink a batch of uint8 pictures to 64 x 64 floats between 0 and 1
    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 255
    return F.interpolate(x, size=64, mode="area")

X_small = torch.cat([small(pix[i:i + 500]) for i in range(0, len(meta), 500)])
y_all = torch.tensor(meta.label.to_numpy())

torch.manual_seed(0)
scratch = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 37))
opt = torch.optim.AdamW(scratch.parameters(), lr=3e-3, weight_decay=1e-3)
EPOCHS = 20
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)   # lr falls to 0

def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return float((model(X).argmax(1) == y).float().mean())

t0 = time.time()
for epoch in range(EPOCHS):
    scratch.train()
    order = torch.from_numpy(np.random.RandomState(epoch).permutation(idx["train"]))
    for b in range(0, len(order), 64):
        j = order[b:b + 64]
        x = X_small[j]
        flip = torch.rand(len(j)) < 0.5                     # random mirror image
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        loss = F.cross_entropy(scratch(x), y_all[j])
        opt.zero_grad(); loss.backward(); opt.step()
    sched.step()
    if epoch % 4 == 3:
        print(f"epoch {epoch + 1:2d}: valid accuracy "
              f"{accuracy(scratch, X_small[idx['valid']], y_all[idx['valid']]):.1%}")
print(f"training took {time.time() - t0:.0f} seconds")


# ---- c07 ----
# the pretrained network: EfficientNet B0, taught on 1.2 million ImageNet photos
import timm
net = timm.create_model("tf_efficientnet_b0", pretrained=False)
net.load_state_dict(torch.load("effnet_b0.pth", map_location="cpu"))
net.eval()
n_params = sum(p.numel() for p in net.parameters())
print(f"{n_params / 1e6:.1f} million weights, {len(net.blocks)} blocks")
print("input size", net.pretrained_cfg.get("input_size"),
      "mean", net.pretrained_cfg.get("mean"), "std", net.pretrained_cfg.get("std"))

# early layers: cut the network after block 5 of 7 and keep what comes out
def early(x):
    x = net.bn1(net.conv_stem(x))
    return net.blocks[:5](x)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)     # the ImageNet recipe
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def to_input(images, flip=False):
    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 255
    if flip:
        x = x.flip(3)
    return (x - MEAN) / STD
x = to_input(pix[:2])
with torch.no_grad():
    print("early layers turn 3 x 224 x 224 into", tuple(early(x).shape[1:]))


# ---- c08 ----
# run every picture through the early layers once, and keep the result on disk
def cache(name, flip):
    path = f"early_{name}.npy"
    if not os.path.exists(path):
        out = []
        with torch.no_grad():
            for i in range(0, len(meta), 64):
                out.append(early(to_input(pix[i:i + 64], flip)).half().numpy())
        np.save(path, np.concatenate(out))
    return np.load(path, mmap_mode="r")

t0 = time.time()
E = cache("plain", False)                            # every picture
E_flip = cache("flipped", True)                      # every picture, mirrored
print(E.shape, E.dtype, f"{E.nbytes / 1e9:.2f} GB;", f"took {time.time() - t0:.0f} s")


# ---- c09 ----
# frozen: the rest of the pretrained network turns each picture into 1,280 numbers
def late_features(e):
    # blocks 6 and 7, the final 1x1 convolution and the average over the picture
    x = net.blocks[5:](torch.from_numpy(np.asarray(e)).float())
    return net.global_pool(net.bn2(net.conv_head(x))).numpy()

with torch.no_grad():
    feats = np.concatenate([late_features(E[i:i + 256])
                            for i in range(0, len(meta), 256)])
print(feats.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
y = meta.label.to_numpy()
scaler = StandardScaler().fit(feats[idx["train"]])
Z = scaler.transform(feats)
print("C       valid accuracy")
best = (0, None)
for C in [0.001, 0.01, 0.1, 1]:
    clf = LogisticRegression(C=C, max_iter=300).fit(Z[idx["train"]], y[idx["train"]])
    acc = clf.score(Z[idx["valid"]], y[idx["valid"]])
    best = max(best, (acc, C))
    print(f"{C:<7g} {acc:.1%}")
print(f"best C on the validation photos: {best[1]}")


# ---- c10 ----
# trap: forget the normalisation the network was taught with
sub = idx["valid"][:300]
def frozen_accuracy(images, mean, std):
    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 255
    x = (x - mean) / std
    with torch.no_grad():
        f = net.forward_head(net.forward_features(x), pre_logits=True).numpy()
    clf = LogisticRegression(C=best[1], max_iter=300)
    clf.fit(Z[idx["train"]], y[idx["train"]])
    return float((clf.predict(scaler.transform(f)) == y[sub]).mean())

wrong = frozen_accuracy(pix[sub], torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1))
right = frozen_accuracy(pix[sub], MEAN, STD)
print(f"wrong scaling: {wrong:.1%}, right scaling: {right:.1%}")


# ---- c11 ----
# fine tuning: train the last two blocks too, starting from the pretrained weights
import copy
def make_tail(seed=0):
    # a copy of the last part of the network with a fresh 37 way output layer
    torch.manual_seed(seed)
    tail = nn.ModuleDict({"blocks": copy.deepcopy(net.blocks[5:]),
                          "head": copy.deepcopy(net.conv_head),
                          "bn": copy.deepcopy(net.bn2)})
    tail["out"] = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 37))
    return tail

def run_tail(tail, e):
    x = tail["blocks"](e)
    x = tail["bn"](tail["head"](x)).mean((2, 3))     # average over the picture
    return tail["out"](x)

def train_tail(rows, epochs, lr_body=3e-4, lr_head=3e-3, log=None):
    tail = make_tail()
    opt = torch.optim.AdamW([
        {"params": [p for k in ("blocks", "head", "bn") for p in tail[k].parameters()],
         "lr": lr_body},
        {"params": tail["out"].parameters(), "lr": lr_head}], weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(rows) / 64))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[lr_body, lr_head], total_steps=steps, pct_start=0.2)
    for epoch in range(epochs):
        tail.train(); t0 = time.time()
        order = np.random.RandomState(epoch).permutation(rows)
        for b in range(0, len(order), 64):
            j = np.sort(order[b:b + 64])
            use_flip = np.random.RandomState(b + epoch).rand(len(j)) < 0.5
            e = torch.from_numpy(np.where(use_flip[:, None, None, None],
                                          E_flip[j], E[j])).float()
            loss = F.cross_entropy(run_tail(tail, e), torch.from_numpy(y[j]),
                                   label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log:
            print(f"epoch {epoch + 1}: {time.time() - t0:3.0f} s, " + log(tail))
    return tail

def tail_scores(tail, rows):
    tail.eval()
    with torch.no_grad():
        out = [run_tail(tail, torch.from_numpy(np.asarray(E[rows[i:i + 256]])).float())
               for i in range(0, len(rows), 256)]
    return torch.cat(out)

def valid_acc(tail):
    s = tail_scores(tail, idx["valid"])
    hit = (s.argmax(1).numpy() == y[idx["valid"]]).mean()
    return f"valid accuracy {hit:.1%}"
tuned = train_tail(idx["train"], epochs=6, log=valid_acc)


# ---- c12 ----
# the final models: learn from all 3,680 trainval photos, then meet the test photos
rows_tv = np.concatenate([idx["train"], idx["valid"]])
rows_te = idx["test"]
scaler_f = StandardScaler().fit(feats[rows_tv])
frozen = LogisticRegression(C=best[1], max_iter=300)
frozen.fit(scaler_f.transform(feats[rows_tv]), y[rows_tv])
p_frozen = frozen.predict_proba(scaler_f.transform(feats[rows_te]))

tuned_final = train_tail(rows_tv, epochs=6)
p_tuned = F.softmax(tail_scores(tuned_final, rows_te), 1).numpy()
p_scratch = F.softmax(scratch.eval()(X_small[rows_te]), 1).detach().numpy()
p_both = (p_frozen + p_tuned) / 2

y_te = y[rows_te]
def top_k(p, k):
    return float((np.argsort(-p, 1)[:, :k] == y_te[:, None]).any(1).mean())
breed_species = meta.groupby("label").species_id.first().to_numpy()   # cat or dog
print("model                         top 1   top 5   cat or dog")
for name, p in [("small network from scratch", p_scratch),
                ("frozen features + logistic", p_frozen),
                ("fine tuned last blocks", p_tuned),
                ("frozen and tuned averaged", p_both)]:
    same = breed_species[p.argmax(1)] == breed_species[y_te]
    print(f"{name:28s} {top_k(p, 1):6.1%}  {top_k(p, 5):6.1%}   {same.mean():6.1%}")


# ---- c13 ----
# where does the best model go wrong? the most confused pairs of breeds
pred = p_both.argmax(1)
names = meta.groupby("label").breed.first().to_numpy()
wrong = pred != y_te
print(f"{wrong.sum()} of {len(y_te)} test photos wrong ({wrong.mean():.1%})")
pairs = pd.Series(list(zip(names[y_te[wrong]], names[pred[wrong]]))).value_counts()
print("\nmost frequent mistakes (true breed -> guessed breed):")
for (a, b), n in pairs.head(8).items():
    print(f"  {n:2d}  {a} -> {b}")
per_class = pd.Series(pred == y_te).groupby(y_te).mean()
print("\nweakest breeds:")
for c in per_class.sort_values().head(5).index:
    print(f"  {per_class[c]:6.1%}  {names[c]}")
print(f"\nbest breeds: {int((per_class == 1).sum())} of 37 are perfect")
cat_acc = (pred == y_te)[breed_species[y_te] == 1].mean()
dog_acc = (pred == y_te)[breed_species[y_te] == 2].mean()
print(f"accuracy on cats {cat_acc:.1%}, on dogs {dog_acc:.1%}")


# ---- c14 ----
# how sure is the model, and is its confidence honest?
conf = p_both.max(1)
ok = pred == y_te
print("answer only when sure:   threshold   photos answered   accuracy of answers")
for t in [0.0, 0.5, 0.7, 0.9, 0.95]:
    keep = conf >= t
    print(f"                          {t:4.2f}        {keep.mean():6.1%}           "
          f"{ok[keep].mean():6.1%}")
bins = pd.cut(conf, [0, 0.5, 0.7, 0.9, 1.0])
table = pd.DataFrame({"conf": conf, "ok": ok}).groupby(bins, observed=True).agg(
    photos=("ok", "size"), said=("conf", "mean"), right=("ok", "mean"))
print()
print(table.round(3).to_string())


# ---- c15 ----
# save what the demo needs, as a small module any web app can import
import joblib
torch.save(tuned_final.state_dict(), "pets_tail.pt")
joblib.dump({"scaler": scaler_f, "frozen": frozen, "names": list(names)},
            "pets_frozen.joblib")
print(f"pets_tail.pt {os.path.getsize('pets_tail.pt') / 1e6:.1f} MB, "
      f"pets_frozen.joblib {os.path.getsize('pets_frozen.joblib') / 1e6:.2f} MB")

MODULE = '''import copy, joblib, numpy as np, timm, torch
import torch.nn as nn, torch.nn.functional as F
from PIL import Image

net = timm.create_model("tf_efficientnet_b0", pretrained=False)
net.load_state_dict(torch.load("effnet_b0.pth", map_location="cpu"))
net.eval()
tail = nn.ModuleDict({"blocks": copy.deepcopy(net.blocks[5:]),
                      "head": copy.deepcopy(net.conv_head),
                      "bn": copy.deepcopy(net.bn2),
                      "out": nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 37))})
tail.load_state_dict(torch.load("pets_tail.pt"))
tail.eval()
frozen = joblib.load("pets_frozen.joblib")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def predict(path, k=3):
    # a photo in, the k most likely breeds and their probabilities out
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((round(w * s), round(h * s)), Image.BILINEAR)
    w, h = img.size
    img = img.crop(((w - 224) // 2, (h - 224) // 2, (w + 224) // 2, (h + 224) // 2))
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)[None].float() / 255
    with torch.no_grad():
        e = net.blocks[:5](net.bn1(net.conv_stem((x - MEAN) / STD)))
        t = tail["blocks"](e)
        p_tuned = F.softmax(tail["out"](tail["bn"](tail["head"](t)).mean((2, 3))), 1)
        f = net.global_pool(net.bn2(net.conv_head(net.blocks[5:](e)))).numpy()
    p_frozen = frozen["frozen"].predict_proba(frozen["scaler"].transform(f))
    p = (p_tuned.numpy() + p_frozen) / 2
    return [(frozen["names"][i], float(p[0, i])) for i in np.argsort(-p[0])[:k]]
'''
open("pets_model.py", "w").write(MODULE)
APP = '''import gradio as gr
from pets_model import predict

def classify(image):
    # gradio passes a picture; the label widget wants {breed: probability}
    image.save("upload.jpg")
    return dict(predict("upload.jpg", k=5))

gr.Interface(classify, gr.Image(type="pil"), gr.Label(num_top_classes=5),
             title="Which breed is it?").launch()
'''
open("app.py", "w").write(APP)
print("wrote pets_model.py and app.py")


# ---- c16 ----
from pets_model import predict                       # the module we just wrote

for i in [3, 1500]:
    row = meta.iloc[rows_te[i]]
    print(f"{row['name']} (really {row.breed}):")
    for breed, prob in predict(row.path):
        print(f"   {breed:28s} {prob:6.1%}")

# a picture that is not a pet at all: stripes of colour
stripes = np.zeros((224, 300, 3), np.uint8)
stripes[:, ::40] = [220, 40, 60]
Image.fromarray(stripes).save("stripes.jpg")
print("stripes.jpg (not a pet):")
for breed, prob in predict("stripes.jpg"):
    print(f"   {breed:28s} {prob:6.1%}")


# ---- c17 ----
# pictures for the figures: a contact sheet of the data, and the most confused pair
def sheet(paths, cols, size=150):
    rows = (len(paths) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * size, rows * size), "white")
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        w, h = img.size; s = min(w, h)
        box = ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)
        img = img.crop(box).resize((size, size))
        canvas.paste(img, ((i % cols) * size, (i // cols) * size))
    return canvas

breeds = [0, 6, 11, 17, 20, 30, 4, 12, 24, 27, 33, 36]
picks = [meta[meta.label == c].path.iloc[3] for c in breeds]
sheet(picks, 6).save("fig_samples.jpg", quality=85)
(a, b) = pairs.index[0]
la, lb = [int(np.where(names == n)[0][0]) for n in (a, b)]
twin = [meta[meta.label == c].path.iloc[i] for c in (la, lb) for i in (5, 9, 14)]
sheet(twin, 3).save("fig_twins.jpg", quality=85)
print("top row:", a, "| bottom row:", b)
FIGKEYS = ["conf", "ok", "table"]
