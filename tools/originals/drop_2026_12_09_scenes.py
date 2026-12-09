# Layr Originals weekly drop 2026-12-09: depth scenes "Jade Karst" and "Kelp Light".
# Run from repo root: python3 tools/originals/drop_2026_12_09_scenes.py  (writes into out/)
import numpy as np, os
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter
W, H = 1440, 3200
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
os.makedirs("out", exist_ok=True)

def fbm(h, w, octs, seed, base=3, rough=0.5):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); a = 1.0; tot = 0
    for o in range(octs):
        n = base * 2 ** o
        g = r.random((max(2, int(n * h / w) + 2), n + 2)).astype(np.float32)
        out += np.asarray(Image.fromarray(g).resize((w, h), Image.BICUBIC)) * a
        tot += a; a *= rough
    return out / tot
def noise1d(n, octs, seed, rough=0.5, base=3):
    return fbm(1, n, octs, seed, base, rough)[0] * 2 - 1
def vgrad(stops):
    t = Y / H; img = np.zeros((H, W, 3), np.float32)
    for c in range(3): img[..., c] = np.interp(t, [s[0] for s in stops], [s[1][c] for s in stops])
    return img
def over(img, m, col):
    m = m[..., None]; col = np.asarray(col, np.float32)
    return img * (1 - m) + col * m
def below(yline, soft=1.2):
    return np.clip((Y - yline[None, :]) / soft + 0.5, 0, 1)
def glow(img, cx, cy, rx, ry, col, s):
    g = np.exp(-(((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2)) * s
    return img + np.asarray(col, np.float32) * g[..., None]
def screen(img, add):
    return 255 - (255 - img) * (255 - np.clip(add, 0, 255)) / 255
def grain(a, s, seed):
    return a + np.random.default_rng(seed).normal(0, s, a.shape[:2])[..., None]
def save(name, bg, fga, fgrgb):
    bg8 = np.clip(grain(bg, 3.0, 11), 0, 255).astype(np.uint8)
    Image.fromarray(bg8).save(f"out/{name}_bg.jpg", quality=92, optimize=True)
    m = np.clip(fga, 0, 1)
    fg8 = np.clip(grain(fgrgb, 2.5, 12), 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([fg8, (m * 255).astype(np.uint8)]), "RGBA").save(f"out/{name}_fg.png", optimize=True)
    comp = bg8 * (1 - m[..., None]) + fg8 * m[..., None]
    Image.fromarray(comp.astype(np.uint8)).resize((360, 800), Image.LANCZOS).save(f"out/{name}_thumb.jpg", quality=90)
    Image.fromarray(comp.astype(np.uint8)).resize((720, 1600), Image.LANCZOS).save(f"out/{name}_check.jpg", quality=90)
    print(name, "fg top row:", np.argmax((m > 0.5).any(1)))

x = np.arange(W, dtype=np.float32)

# ---------------------------------------------------------------- Jade Karst
def karst_line(base, towers, seed, rough=0.02):
    r = np.random.default_rng(seed); h = np.zeros(W, np.float32)
    for cx, top, w in towers:
        d = np.clip(1 - ((x - cx) / w) ** 2, 0, 1)
        lean = r.uniform(-0.35, 0.35)
        d = np.clip(1 - ((x - cx) / w + lean * (1 - d)) ** 2, 0, 1)
        prof = d ** r.uniform(0.18, 0.3) * (1 + 0.06 * np.sin((x - cx) / w * 5 + r.random() * 6))
        h = np.maximum(h, prof * (base - top))
    h += noise1d(W, 6, seed + 50, 0.55, 8) * rough * H * (h > 4)
    return (base - h) * 1.0

sky = vgrad([(0, (118, 146, 150)), (0.18, (178, 196, 186)), (0.36, (232, 222, 196)), (0.5, (240, 214, 178)), (1, (220, 214, 190))])
sky = glow(sky, 470, 1280, 900, 650, (255, 214, 160), 0.38)
sky = glow(sky, 470, 1280, 160, 160, (255, 245, 225), 0.55)
cloud = fbm(H, W, 6, 3, 2, 0.55)
band = np.exp(-((Y - 820) / 380) ** 2)
sky = sky + ((cloud - 0.5) * 70 * band)[..., None] * np.array([0.9, 0.95, 1.0])
img = sky
mistcol = np.array([238, 228, 206], np.float32)
layers = [  # base y, colour, towers (cx, top y, half width), seed
    (1700, (176, 190, 176), [(120, 1180, 150), (360, 1300, 130), (980, 1150, 170), (1260, 1260, 140), (700, 1420, 120)], 1),
    (1950, (130, 158, 142), [(-40, 1250, 200), (560, 1330, 160), (820, 1480, 130), (1180, 1300, 190)], 2),
    (2250, (86, 120, 104), [(20, 1720, 120), (240, 1500, 190), (720, 1640, 150), (1050, 1580, 170), (1400, 1450, 160)], 3),
    (2560, (52, 84, 72), [(500, 1820, 210), (900, 1950, 170)], 4),
]
for base, col, tw, s in layers:
    yl = karst_line(base, tw, s)
    m = below(yl)
    tex = fbm(H, W, 5, s + 20, 6, 0.6)
    shade = np.asarray(col, np.float32) * (0.9 + 0.2 * tex[..., None])
    # mist rising from each layer's base
    fog = np.clip((Y - (base - 380)) / 420, 0, 1) ** 1.4
    shade = shade * (1 - fog[..., None] * 0.85) + mistcol * fog[..., None] * 0.85
    img = over(img, m, shade)
    # drifting mist band in front of this layer
    mb = np.exp(-((Y - base + 60) / 110) ** 2) * (0.45 + 0.55 * fbm(H, W, 5, s + 40, 3))
    img = img * (1 - mb[..., None] * 0.6) + mistcol * mb[..., None] * 0.6
# low ground mist that swallows every tower base evenly
gm = np.clip((Y - 1950) / 520, 0, 1) ** 1.2 * (0.85 + 0.15 * fbm(H, W, 4, 60, 4))
img = img * (1 - gm[..., None] * 0.9) + mistcol * gm[..., None] * 0.9
# river at the bottom with soft reflections
wy = 2620
water = vgrad([(0, (200, 205, 188)), (0.82, (176, 190, 170)), (1, (96, 120, 108))])
ripple = 0.5 + 0.5 * np.sin(Y * 0.9 + noise1d(W, 5, 9)[None, :] * 6)
water = water * (0.94 + 0.06 * ripple[..., None])
water = glow(water, 470, 2700, 140, 500, (255, 236, 200), 0.35 * (ripple > 0.6)[..., None].mean())
wm = np.clip((Y - wy) / 2, 0, 1)
img = over(img, wm, water)
# a lone bamboo raft (far, small) on the water
rd = Image.new("L", (W, H), 0); dd = ImageDraw.Draw(rd)
dd.rectangle([600, 2760, 690, 2768], fill=255); dd.line([(650, 2762), (668, 2690)], fill=255, width=4)
dd.polygon([(630, 2718), (680, 2712), (660, 2736)], fill=255)
img = over(img, np.asarray(rd.filter(ImageFilter.GaussianBlur(0.8)), np.float32) / 255 * 0.8, (60, 70, 62))
bg = img

# foreground: karst pillar on the right crowned with scrub, low rocky bank on the left
S = 2
fm = Image.new("L", (W * S, H * S), 0); d = ImageDraw.Draw(fm)
r = np.random.default_rng(21)
ys = np.arange(640, 3201, 6).astype(np.float32)
lx = 1060 + 40 * np.sin(ys / 520.0) - 90 * np.clip((ys - 2300) / 900, 0, 1) + noise1d(len(ys), 6, 31, 0.6, 10) * 38
lx = lx - 50 * np.clip((1100 - ys) / 400, 0, 1) ** 0.7 + 60 * np.clip((760 - ys) / 120, 0, 1) ** 2  # rounded shoulder
top = 640 + noise1d(80, 5, 32, 0.6, 6) * 20
cx_ = np.linspace(lx[0], 1460, 80)
poly = [((W + 20) * S, H * S)] + [((W + 20) * S, top[-1] * S)] + [(a * S, b * S) for a, b in zip(cx_[::-1], top[::-1])] + [(a * S, b * S) for a, b in zip(lx, ys)]
d.polygon(poly, fill=255)
def blob(cx, cy, rr): d.ellipse([(cx - rr) * S, (cy - rr) * S, (cx + rr) * S, (cy + rr) * S], fill=255)
# scrub canopy on the crown: clustered blobs, taller in the middle
for _ in range(1600):
    t = r.random(); xx = lx[0] - 40 + t * (W + 60 - lx[0]); hh = 150 * np.sin(np.clip(t * 1.2, 0, 1) * np.pi) ** 0.7 + 30
    blob(xx + r.normal(0, 8), 650 - r.random() ** 1.5 * hh, r.uniform(4, 13))
# hanging vines / ledges of greenery off the pillar face
for _ in range(220):
    t = r.integers(0, len(ys)); yy = ys[t]; xx = lx[t]
    if yy > 2500: continue
    L = r.uniform(20, 140) * (1.5 if yy < 1300 else 0.8)
    cx, cy = xx + r.uniform(-12, 18), yy
    for k in range(int(L / 8)):
        blob(cx, cy, r.uniform(3, 7) * (1 - k * 8 / L * 0.6)); cx += r.uniform(-3, 2); cy += r.uniform(3, 6)
# left bank: low boulders sloping into the water with reeds
bx = np.arange(-20, 820, 5).astype(np.float32)
by = 2500 + ((bx + 20) / 840) ** 2.2 * 760 + noise1d(len(bx), 6, 33, 0.55, 7) * 34
d.polygon([(-20 * S, H * S)] + [(a * S, b * S) for a, b in zip(bx, by)] + [(830 * S, H * S)], fill=255)
for _ in range(90):
    xx = r.uniform(0, 720); yb = 2500 + ((xx + 20) / 840) ** 2.2 * 760 + 10; L = r.uniform(90, 300) * (1 - xx / 1100); bend = r.uniform(-0.3, 0.5)
    q = [(xx + bend * L * f * f, yb - L * f) for f in np.linspace(0, 1, 12)]
    for (p0, p1), f in zip(zip(q[:-1], q[1:]), np.linspace(1, 0, 11)): d.line([(p0[0] * S, p0[1] * S), (p1[0] * S, p1[1] * S)], fill=255, width=max(1, int(S * 5 * f + 1)))
for _ in range(60): xx = r.uniform(-20, 380); blob(xx, 2500 + ((xx + 20) / 840) ** 2.2 * 760 - r.uniform(0, 40), r.uniform(14, 34))
fm = fm.resize((W, H), Image.LANCZOS)
fga = np.asarray(fm, np.float32) / 255
tex = fbm(H, W, 7, 77, 10, 0.6)
streak = fbm(H // 10, W, 4, 78, 40, 0.6); streak = np.asarray(Image.fromarray(streak).resize((W, H), Image.BICUBIC))
moss = np.clip((fbm(H, W, 5, 79, 8, 0.55) - 0.45) * 4, 0, 1) * np.clip(1.3 - Y / 2000, 0, 1)
fg = np.zeros((H, W, 3), np.float32) + np.array([58, 62, 58]) * (1 - moss[..., None]) + np.array([38, 66, 44]) * moss[..., None]
fg *= (0.7 + 0.45 * tex[..., None]) * (0.85 + 0.3 * streak[..., None])
fg = fg * np.clip(1.05 - 0.5 * (Y / H), 0.4, 1)[..., None]
# soft warm light on the sun-facing (left) faces, modulated so it is not a uniform outline
edge = gaussian_filter(fga, 10)
rim = np.clip(fga - np.roll(edge, 18, axis=1), 0, 1) * (0.4 + 0.8 * tex)
fg += gaussian_filter(rim, 1.5)[..., None] * np.array([150, 125, 85]) * np.clip(1.15 - Y / 2400, 0, 1)[..., None]
# foreground sits slightly in the mist near the water
fogf = np.clip((Y - 2500) / 700, 0, 1) * 0.25
fg = fg * (1 - fogf[..., None]) + mistcol * fogf[..., None] * 0.6
save("jade_karst", bg, fga, fg)

# ---------------------------------------------------------------- Kelp Light
img = vgrad([(0, (140, 232, 236)), (0.12, (48, 178, 196)), (0.42, (12, 98, 128)), (0.75, (5, 44, 72)), (1, (3, 20, 38))])
# sun through the surface + caustic shimmer near the top
img = glow(img, 860, -120, 700, 520, (210, 255, 250), 0.45)
caus = fbm(H, W, 4, 5, 18, 0.5)
cl = gaussian_filter(np.exp(-((caus - 0.5) / 0.05) ** 2), 2.5) * np.exp(-Y / 300)
img = img + cl[..., None] * np.array([150, 220, 220]) * 0.22
# god rays fanning from above the top edge
ang = np.arctan2(X - 860, Y + 600)
rays = fbm(1, 2000, 6, 8, 40, 0.6)[0]
ra = rays[np.clip(((ang + 1.2) / 2.4 * 1999).astype(int), 0, 1999)]
rays = np.clip((ra - 0.42) * 3.2, 0, 1) ** 1.5 * np.exp(-Y / 1500)
img = screen(img, rays[..., None] * np.array([150, 235, 230]) * 0.75)
# distant kelp forest in the haze (two depth tiers)
def kelp_mask(n, ytop, wmin, wmax, seed, S=1, bladeful=True, xr=(0, W)):
    r = np.random.default_rng(seed); m = Image.new("L", (W * S, H * S), 0); d = ImageDraw.Draw(m)
    for _ in range(n):
        x0 = r.uniform(*xr); top = r.uniform(*ytop); ph = r.uniform(0, 6); A = r.uniform(20, 70); wv = r.uniform(wmin, wmax)
        yy = np.arange(top, H + 20, 6.0)
        xs = x0 + A * np.sin(yy / r.uniform(420, 700) + ph) + (yy - H) * r.uniform(-0.05, 0.05)
        wd = wv * (0.35 + 0.65 * np.clip((yy - top) / 900, 0, 1))
        left = [(a - w / 2, b) for a, b, w in zip(xs, yy, wd)]; right = [(a + w / 2, b) for a, b, w in zip(xs, yy, wd)][::-1]
        d.polygon([(p * S, q * S) for p, q in left + right], fill=255)
        if bladeful:
            side = 1
            for i in range(0, len(yy), r.integers(14, 20)):
                bx, by = xs[i], yy[i]; L = r.uniform(9, 16) * wv; ang2 = r.uniform(0.3, 0.6)
                tipx = bx + side * L * np.sin(ang2); tipy = by - L * np.cos(ang2)
                bw = wv * r.uniform(0.35, 0.55)
                nx, ny = np.cos(ang2), side * np.sin(ang2)
                pts = []
                for f in np.linspace(0, 1, 14):
                    cxp = bx + (tipx - bx) * f + 0.35 * L * f * f + 0.06 * L * np.sin(f * 7 + i); cyp = by + (tipy - by) * f + 0.25 * L * f ** 2.5
                    ww = bw * np.sin(np.pi * f ** 0.6) * (1 + 0.15 * np.sin(f * 40))
                    pts.append((cxp + nx * ww, cyp + ny * ww * 0.3))
                for f in np.linspace(1, 0, 14):
                    cxp = bx + (tipx - bx) * f + 0.35 * L * f * f + 0.06 * L * np.sin(f * 7 + i); cyp = by + (tipy - by) * f + 0.25 * L * f ** 2.5
                    ww = bw * np.sin(np.pi * f ** 0.6) * (1 + 0.15 * np.sin(f * 40))
                    pts.append((cxp - nx * ww, cyp - ny * ww * 0.3))
                d.polygon([(p * S, q * S) for p, q in pts], fill=255); side = -side
            # gas bladder floats at the tip
    if S > 1: m = m.resize((W, H), Image.LANCZOS)
    return np.asarray(m, np.float32) / 255
haze = lambda c, k: np.asarray(c, np.float32) * (1 - k) + img * k
far = gaussian_filter(kelp_mask(22, (900, 1500), 8, 12, 41, bladeful=True), 5.0)
img = img * (1 - far[..., None] * 0.55) + np.array([10, 80, 104]) * far[..., None] * 0.55
mid = gaussian_filter(kelp_mask(14, (700, 1300), 14, 22, 42), 2.2)
img = img * (1 - mid[..., None] * 0.8) + (np.array([6, 54, 74]) * (1 - Y / H * 0.5)[..., None]) * mid[..., None] * 0.8
# a distant school of fish (tiny silhouettes in a loose arc)
r = np.random.default_rng(55); fm2 = Image.new("L", (W * 2, H * 2), 0); d2 = ImageDraw.Draw(fm2)
for i in range(70):
    t = r.random(); cx = 380 + t * 560 + r.normal(0, 40); cy = 1350 - 160 * np.sin(t * np.pi) + r.normal(0, 30)
    s = r.uniform(5, 8)
    d2.polygon([((cx - s * 2) * 2, cy * 2), ((cx + s * 1.6) * 2, (cy - s * 0.6) * 2), ((cx + s * 2.2) * 2, cy * 2), ((cx + s * 1.6) * 2, (cy + s * 0.6) * 2)], fill=255)
    d2.polygon([((cx - s * 2) * 2, cy * 2), ((cx - s * 3) * 2, (cy - s * 0.8) * 2), ((cx - s * 3) * 2, (cy + s * 0.8) * 2)], fill=255)
fish = np.asarray(fm2.resize((W, H), Image.LANCZOS), np.float32) / 255
img = img * (1 - fish[..., None] * 0.75) + np.array([6, 58, 82]) * fish[..., None] * 0.75
# marine snow
r = np.random.default_rng(66); sn = np.zeros((H, W), np.float32)
px = r.integers(0, W, 1500); py = r.integers(0, H, 1500); sn[py, px] = r.random(1500) ** 2.5
sn = gaussian_filter(sn, 1.1) * 40 + gaussian_filter(sn, 4) * 30
img = img + sn[..., None] * np.array([150, 220, 220]) * (1 - Y / H * 0.6)[..., None]
# sandy floor with rocks, fading into the deep
fl = 2700 + noise1d(W, 6, 71, 0.55, 3) * 60
img = over(img, below(fl, 30), (8, 46, 62))
bg = img

# foreground kelp: two great stalks left and right rising high, rock at the base
S = 2
k1 = kelp_mask(1, (360, 380), 30, 30, 101, S=S, xr=(170, 190))
k2 = kelp_mask(1, (720, 760), 26, 26, 103, S=S, xr=(1250, 1290))
k3 = kelp_mask(2, (1500, 1800), 20, 24, 107, S=S, xr=(40, 420))
rk = Image.new("L", (W * S, H * S), 0); d = ImageDraw.Draw(rk)
rxs = np.arange(-20, W + 21, 8); rys = 2880 + noise1d(len(rxs), 6, 91, 0.6, 4) * 140 - 180 * np.exp(-((rxs - 250) / 260) ** 2) - 120 * np.exp(-((rxs - 1250) / 220) ** 2)
d.polygon([(-20 * S, H * S)] + [(a * S, b * S) for a, b in zip(rxs, rys)] + [((W + 20) * S, H * S)], fill=255)
rk = np.asarray(rk.resize((W, H), Image.LANCZOS), np.float32) / 255
fga = np.clip(k1 + k2 + k3 + rk, 0, 1)
tex = fbm(H, W, 6, 88, 12, 0.6)
fg = np.zeros((H, W, 3), np.float32) + np.array([18, 58, 46])
fg = fg * (0.75 + 0.5 * tex[..., None])
# kelp gets a golden-olive translucency near the light, rocks stay dark
kel = np.clip(k1 + k2 + k3, 0, 1)
warm = np.clip(1.3 - Y / 2200, 0, 1)
fg = fg + (kel * warm)[..., None] * np.array([60, 70, 18])
fg = fg * (1 - 0.55 * (Y / H))[..., None]
edge = gaussian_filter(fga, 5)
rim = np.clip(fga - np.roll(np.roll(edge, 8, 0), 6, 1), 0, 1) * 0.9
fg += gaussian_filter(rim, 1.2)[..., None] * np.array([110, 200, 170]) * np.clip(1.1 - Y / 3000, 0, 1)[..., None]
fg = over(fg, rk * 0 + 0, (0, 0, 0))
fg = np.where(rk[..., None] > kel[..., None], np.array([10, 30, 34]) * (0.7 + 0.6 * tex[..., None]), fg)
save("kelp_light", bg, fga, fg)
