# Layr Originals weekly drop 2026-12-14 (second set): seamless loops "Birch Snowfall" and "Pearl Silk".
# Every motion term completes an integer number of cycles over t in [0, 2*pi), so frame N == frame 0.
# Run from repo root: python3 tools/originals/drop_2026_12_14b_loops.py [birch|silk]   (writes into out/)
import numpy as np, subprocess, sys, os
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, zoom
W, H, N, FPS = 1080, 2400, 120, 15
TAU = 2 * np.pi
os.makedirs("out", exist_ok=True)
ONLY = sys.argv[1] if len(sys.argv) > 1 else None

def fbm(h, w, octs, seed, base=3, rough=0.5):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); a = 1.0; tot = 0
    for o in range(octs):
        n = base * 2 ** o
        g = r.random((max(2, int(n * h / w) + 2), n + 2)).astype(np.float32)
        out += np.asarray(Image.fromarray(g).resize((w, h), Image.BICUBIC)) * a
        tot += a; a *= rough
    return out / tot

def enc(name, fn, thumb_at=0.3):
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-t", "8", f"out/{name}.mp4"], stdin=subprocess.PIPE)
    for k in range(N):
        f = np.clip(fn(k / N * TAU), 0, 255).astype(np.uint8)
        if k == int(N * thumb_at):
            Image.fromarray(f).resize((360, 800), Image.LANCZOS).save(f"out/{name}_thumb.jpg", quality=90)
            Image.fromarray(f).resize((540, 1200), Image.LANCZOS).save(f"out/{name}_check.jpg", quality=90)
        if k in (0, N - 1):
            Image.fromarray(f).resize((540, 1200), Image.LANCZOS).save(f"out/{name}_f{k}.jpg", quality=90)
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait(); print(name, "done")

# ---------------------------------------------------------------- Birch Snowfall
# Blue-hour birch wood in fog; snow falls in three depth layers (far specks, mid flakes, near bokeh).
def birch_snowfall():
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    v = Y / H
    sky = np.stack([np.interp(v, [0, 0.5, 1], c) for c in ([40, 92, 122], [70, 118, 150], [98, 140, 170])], -1)
    img = sky.astype(np.float32)
    img += np.exp(-(((X - 700) / 700) ** 2 + ((Y - 900) / 900) ** 2))[..., None] * np.array([40, 34, 30]) * 0.6   # last light
    rg = np.random.default_rng(7)
    ground = 1900
    # trunks in 4 depth tiers; nearer = wider, sharper, more contrast; far tiers dissolve into fog
    fogc = np.array([104, 146, 172], np.float32)
    for tier, (n, wr, fog, blur) in enumerate([(24, (10, 16), 0.82, 2.2), (13, (20, 30), 0.62, 1.4), (6, (40, 58), 0.34, 0.6), (3, (96, 140), 0.06, 0)]):
        S = 2
        if tier == 3:
            gnd = np.clip((Y - 2200 - 30 * np.sin(X / 300)) / 40, 0, 1)
            img = img * (1 - gnd[..., None]) + np.array([204, 222, 234]) * (1 - 0.18 * np.clip((Y - 2200) / 200, 0, 1))[..., None] * gnd[..., None]
        cimg = Image.new("RGB", (W * S, H * S)); mimg = Image.new("L", (W * S, H * S), 0)
        dc, dm = ImageDraw.Draw(cimg), ImageDraw.Draw(mimg)
        xs = rg.uniform(-60, W + 60, n)
        if tier == 3: xs = np.array([60, 1010, 800]) + rg.uniform(-20, 20, 3)
        if tier == 2: xs = np.array([230, 420, 640, 900, 120, 1060]) + rg.uniform(-30, 30, 6)
        base = ground + tier * 150
        ys = np.linspace(-60, H + 60, 40)
        for xc in xs:
            w = rg.uniform(*wr); lean = rg.uniform(-0.015, 0.015)
            cxs = xc + lean * (base - ys) + 6 * np.sin(ys / 500 + xc)
            NS = 28
            for j in range(NS):                                   # vertical strips give a lit cylinder
                f0, f1 = j / NS, (j + 1) / NS
                lit = 0.5 + 0.5 * np.cos(((f0 + f1) / 2 - 0.3) * np.pi * 0.95) ** 1.0
                col = tuple(int(v) for v in np.array([236, 234, 228]) * lit + np.array([0, 6, 18]) * (1 - lit))
                L_ = [(cx - w / 2 + w * f0, y) for cx, y in zip(cxs, ys)]; R_ = [(cx - w / 2 + w * f1 + 0.6, y) for cx, y in zip(cxs, ys)]
                poly = [(p * S, q * S) for p, q in L_ + R_[::-1]]
                dc.polygon(poly, fill=col); dm.polygon(poly, fill=255)
            # lenticels: thin dark dashes, denser and darker low on the trunk; a few soft branch scars
            for _ in range(int(H / 26)):
                y = rg.uniform(-60, H); i_ = int(np.clip((y + 60) / (H + 120) * 39, 0, 39)); lx = cxs[i_]
                ww = w * rg.uniform(0.12, 0.55); off = rg.uniform(-0.45, 0.45) * w
                ww = min(ww, w / 2 - abs(off) + ww / 2)
                th = rg.uniform(1.2, 3.5) * (w / 50) ** 0.5
                g = int(rg.uniform(30, 70))
                dc.ellipse([(lx + off - ww / 2) * S, (y - th / 2) * S, (lx + off + ww / 2) * S, (y + th / 2) * S], fill=(g, g - 4, g - 2))
        c = np.asarray(cimg.resize((W, H), Image.LANCZOS), np.float32); a = np.asarray(mimg.resize((W, H), Image.LANCZOS), np.float32) / 255
        c = gaussian_filter(c, (0.8, 0.8, 0)); c = c / np.maximum(gaussian_filter(a, 0.8)[..., None], 1e-3)
        if blur: c = gaussian_filter(c * a[..., None], (blur, blur, 0)); a = gaussian_filter(a, blur); c = c / np.maximum(a[..., None], 1e-3)
        hfog = fog + (1 - fog) * 0.25 * np.clip((Y - base + 500) / 900, 0, 1) * (tier < 3)      # trunk bases sink into ground mist
        c = c * (1 - hfog[..., None]) + fogc * hfog[..., None]
        img = img * (1 - a[..., None]) + c * a[..., None]
        g = np.clip((Y - base - 20 * np.sin(X / 230 + tier)) / 30, 0, 1) * (tier < 3)
        gcol = np.array([186, 208, 222]) * (1 - fog * 0.5) + fogc * fog * 0.5
        img = img * (1 - g[..., None]) + gcol * g[..., None]
        mist = np.exp(-((Y - base) / 220) ** 2) * 0.4
        img = img * (1 - mist[..., None]) + np.array([140, 176, 196]) * mist[..., None]
    drift = np.clip((Y - 2330 - 25 * np.sin(X / 140)) / 30, 0, 1)                   # snow drift in front of the near trunks
    img = img * (1 - drift[..., None]) + np.array([214, 228, 238]) * (1 - 0.2 * np.clip((Y - 2330) / 80, 0, 1))[..., None] * drift[..., None]
    img = img * (1 - 0.25 * (((X - W / 2) / W) ** 2 * 2 + ((Y - H * 0.45) / H) ** 2))[..., None]
    bg = img.astype(np.float32)

    # snow layers: (count, size px, blur, speed wraps over the loop, sway px, brightness)
    layers = [(1600, 1.4, 0.0, 1, 10, 0.55), (420, 3.2, 0.6, 2, 22, 0.8), (40, 18, 7.0, 3, 60, 0.5)]
    parts = []
    for li, (n, sz, bl, wraps, sway, br) in enumerate(layers):
        r = np.random.default_rng(100 + li)
        R = int(np.ceil(sz * 2 + bl * 3)) + 2
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
        sprite = np.exp(-(xx ** 2 + yy ** 2) / (2 * max(sz * 0.6, 0.7) ** 2))
        if bl: sprite = gaussian_filter((xx ** 2 + yy ** 2 <= sz ** 2).astype(np.float32), bl) * 0.9
        sprite /= sprite.max()
        parts.append(dict(x0=r.uniform(0, W, n), y0=r.uniform(0, 1, n), ph=r.uniform(0, TAU, n), m=r.integers(1, 3, n),
                          wr=wraps, sway=sway, sprite=sprite * br, R=R, s=r.uniform(0.6, 1.0, n)))
    def frame(t):
        img = bg.copy()
        add = np.zeros((H, W), np.float32)
        for P in parts:
            R = P["R"]; L = H + 2 * R
            ys = ((P["y0"] + P["wr"] * t / TAU) % 1.0) * L - R
            xs = P["x0"] + P["sway"] * np.sin(P["m"] * t + P["ph"])
            xs = xs % W
            for xi, yi, s in zip(xs.astype(int), ys.astype(int), P["s"]):
                y0, y1, x0, x1 = yi - R, yi + R + 1, xi - R, xi + R + 1
                sy0, sx0 = max(0, -y0), max(0, -x0); y0c, x0c = max(0, y0), max(0, x0); y1c, x1c = min(H, y1), min(W, x1)
                if y1c <= y0c or x1c <= x0c: continue
                add[y0c:y1c, x0c:x1c] += P["sprite"][sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)] * s
        add = np.clip(add, 0, 1)[..., None]
        return img * (1 - add) + np.array([242, 246, 250]) * add
    enc("birch_snowfall", frame)

# ---------------------------------------------------------------- Pearl Silk
# Ivory satin draped in slow folds; anisotropic sheen; computed at half res and upscaled (it is smooth).
def pearl_silk():
    w, h = W * 2 // 3, H * 2 // 3
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = X / w, Y / w
    ang = 0.42                                            # folds run diagonally, top-left to bottom-right
    xp = u * np.cos(ang) - v * np.sin(ang); yp = u * np.sin(ang) + v * np.cos(ang)
    rng = np.random.default_rng(1216)
    folds = [(k, rng.uniform(0, TAU), rng.uniform(0.6, 1.6), rng.uniform(0, TAU), int(rng.choice([1, -1])), a)
             for k, a in [(3.6, 1.0), (6.1, 0.45), (9.7, 0.18)]]
    L = np.array([-0.55, -0.55, 0.63]); L /= np.linalg.norm(L)
    Hv = (L + np.array([0, 0, 1.0])); Hv /= np.linalg.norm(Hv)
    base = np.array([246, 238, 228], np.float32); shadow = np.array([128, 104, 98], np.float32); hi = np.array([255, 255, 255], np.float32)
    def frame(t):
        hgt = np.zeros_like(u)
        for (k, ph, fq, p2, m, a) in folds:
            phase = ph + 0.9 * np.sin(yp * fq * 1.6 + p2 + m * t) + 0.35 * np.sin(yp * fq * 3.1 - p2 + 2 * m * t)
            s_ = np.sin(k * xp * TAU / 4 + phase)
            hgt += a / k * (s_ - 0.3 * np.abs(s_) ** 3)
        gy, gx = np.gradient(hgt * w * 0.6)
        n = np.stack([-gx, -gy, np.ones_like(gx)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
        diff = np.clip(n @ L, 0, 1) ** 1.6
        nh = np.clip(n @ Hv, 0, 1)
        spec = nh ** 90; sheen = nh ** 8
        col = shadow[None, None] * (1 - diff[..., None]) + base[None, None] * diff[..., None]
        col = col + hi * (spec[..., None] * 0.38 + sheen[..., None] * 0.2)
        col = col * (1 - 0.12 * ((u - 0.5) ** 2 * 2 + (v / (h / w) - 0.4) ** 2))[..., None]
        return zoom(col, (H / h, W / w, 1), order=1)
    enc("pearl_silk", frame)

if ONLY in (None, "birch"): birch_snowfall()
if ONLY in (None, "silk"): pearl_silk()
