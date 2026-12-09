"""Layr Premium: turn Gemini images into phone wallpapers and add them to walls/originals/index.json.
Usage: python3 process.py <repo_root> <name1>=<image1> [<name2>=<image2> ...]
Each image is centre-cropped to 9:20 (this also trims Gemini's corner mark), resized to 1440x3200,
lightly sharpened, saved as walls/originals/premium/<id>.jpg plus a 400x889 thumbnail, and listed
at the top of index.json as {"type":"premium"}."""
import sys, json, re, time
from PIL import Image, ImageFilter
root = sys.argv[1]; B = "https://greyline2207.github.io/walls/originals/premium/"
out = f"{root}/walls/originals/premium"; import os; os.makedirs(out, exist_ok=True)
idx_p = f"{root}/walls/originals/index.json"; idx = json.load(open(idx_p))
new = []
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    im = Image.open(path).convert("RGB"); w, h = im.size
    tw = min(w, round(h * 9 / 20)); th = min(h, round(tw * 20 / 9))
    # keep the centre, and drop a little more from the bottom-right where the Gemini mark sits
    l = (w - tw) // 2; t = max(0, (h - th) // 2 - int(h * 0.01))
    im = im.crop((l, t, l + tw, t + th)).resize((1440, 3200), Image.LANCZOS)
    im = im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
    pid = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") + "-" + time.strftime("%y%m%d")
    im.save(f"{out}/{pid}.jpg", quality=90, optimize=True, progressive=True)
    im.resize((400, 889), Image.LANCZOS).save(f"{out}/{pid}_thumb.jpg", quality=86)
    new.append({"id": pid, "name": name, "type": "premium", "thumb": B + pid + "_thumb.jpg", "full": B + pid + ".jpg"})
ids = {n["id"] for n in new}
idx["items"] = new + [x for x in idx["items"] if x["id"] not in ids]
json.dump(idx, open(idx_p, "w"), indent=1)
print("added", len(new), [n["id"] for n in new])
