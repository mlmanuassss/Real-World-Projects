import copy, joblib, numpy as np, timm, torch, torch.nn as nn, torch.nn.functional as F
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
