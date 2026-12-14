# Layr Originals weekly drop 2026-12-14: depth scenes "Larch Valley" and "Basalt Coast".
# Run from repo root: python3 tools/originals/drop_2026_12_14_scenes.py [name]  (writes into out/)
import numpy as np, os, sys
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates
W, H = 1440, 3200
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
os.makedirs("out", exist_ok=True)
x = np.arange(W, dtype=np.float32)
ONLY = sys.argv[1] if len(sys.argv) > 1 else None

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
def vgrad(stops, t=None):
    t = Y / H if t is None else t; img = np.zeros(t.shape + (3,), np.float32)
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
    bg8 = np.clip(grain(bg, 2.6, 11), 0, 255).astype(np.uint8)
    Image.fromarray(bg8).save(f"out/{name}_bg.jpg", quality=92, optimize=True)
    m = np.clip(fga, 0, 1)
    fg8 = np.clip(grain(fgrgb, 2.2, 12), 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([fg8, (m * 255).astype(np.uint8)]), "RGBA").save(f"out/{name}_fg.png", optimize=True)
    comp = bg8 * (1 - m[..., None]) + fg8 * m[..., None]
    Image.fromarray(comp.astype(np.uint8)).resize((360, 800), Image.LANCZOS).save(f"out/{name}_thumb.jpg", quality=90)
    Image.fromarray(comp.astype(np.uint8)).resize((720, 1600), Image.LANCZOS).save(f"out/{name}_check.jpg", quality=90)
    Image.fromarray(comp.astype(np.uint8)).save(f"out/{name}_full.jpg", quality=90)
    print(name, "fg top row:", np.argmax((m > 0.5).any(1)))
def hillshade(h, lx, ly, k):
    gy, gx = np.gradient(h)
    return np.clip(0.5 + k * (gx * lx + gy * ly), 0, 1.4)

# ============================================================ Larch Valley (alpine autumn morning)
def larch_valley():
    SUN = (1180, 380)
    sky = vgrad([(0, (34, 78, 150)), (0.18, (62, 118, 186)), (0.38, (132, 174, 214)), (0.52, (196, 214, 226)), (1, (200, 214, 222))])
    sky = glow(sky, *SUN, 900, 700, (255, 240, 205), 0.35)
    # thin cirrus streaks
    ci = fbm(H, W // 10, 6, 5, 2, 0.55); ci = np.asarray(Image.fromarray(ci).resize((W, H), Image.BICUBIC))
    sh_y = Y - (X - 720) * 0.25                                   # slight diagonal set to the streaks
    ci = np.clip((ci - 0.55) * 3.0, 0, 1) * np.exp(-((sh_y - 560) / 300) ** 2) * (0.6 + 0.4 * fbm(H, W, 5, 6, 4))
    img = sky * (1 - ci[..., None] * 0.45) + np.array([248, 248, 246]) * ci[..., None] * 0.45

    # --- main snow peak with ridged heightfield
    ridge = 1500 - 560 * np.exp(-((x - 820) / 330) ** 2) ** 0.8 - 260 * np.exp(-((x - 300) / 260) ** 2) - 180 * np.exp(-((x - 1330) / 220) ** 2)
    ridge = ridge + noise1d(W, 7, 7, 0.55, 6) * 55 + np.abs(noise1d(W, 6, 8, 0.6, 14)) * -28
    rn = fbm(H, W, 7, 9, 6, 0.55)
    rid = 1 - np.abs(rn * 2 - 1)                                  # ridged noise -> couloirs and aretes
    wx = gaussian_filter(fbm(H, W, 4, 10, 4), 1)
    hf = -np.abs(X - 820 - 120 * (wx - 0.5)) * 0.9 - (Y - 900) * 0.3 + rid ** 2 * 120
    hf = gaussian_filter(hf, 1.2)
    sh = hillshade(hf, 1.0, -0.5, 0.6)                           # light from the right
    m = below(ridge, 1.5)
    snowline = 1260 + 90 * noise1d(W, 5, 12)[None, :]
    snowamt = np.clip((snowline - Y) / 160 + (rid - 0.55) * 2.2, 0, 1)
    snow = np.array([240, 244, 250]) * (0.55 + 0.45 * sh[..., None]) + np.array([-40, -18, 10]) * (1 - np.clip(sh, 0, 1))[..., None]
    rock = np.array([92, 88, 92]) * (0.5 + 0.6 * sh[..., None])
    peak = rock * (1 - snowamt[..., None]) + snow * snowamt[..., None]
    haze = np.clip((Y - 900) / 700, 0, 1) * 0.55 + 0.12
    peak = peak * (1 - haze[..., None]) + np.array([176, 198, 220]) * haze[..., None]
    img = over(img, m, peak)

    # --- forested slopes: individual conifers and larches, three depth tiers
    def forest(base_fn, n, hrange, gold_frac, haze_amt, seed, S=2, yfill=None, depth=260):
        r = np.random.default_rng(seed)
        cimg = Image.new("RGB", (W * S, H * S)); mimg = Image.new("L", (W * S, H * S), 0)
        dc = ImageDraw.Draw(cimg); dm = ImageDraw.Draw(mimg)
        if yfill is not None:  # solid ground under the trees
            poly = [(0, H * S)] + [(xx * S, base_fn(xx) * S) for xx in range(0, W + 8, 8)] + [(W * S, H * S)]
            dm.polygon(poly, fill=255); dc.polygon(poly, fill=yfill)
        items = []
        for _ in range(n):
            xx = r.uniform(-20, W + 20); yy = base_fn(xx) + r.uniform(0, 1) ** 1.3 * depth
            items.append((yy, xx))
        items.sort()
        for yy, xx in items:
            h = r.uniform(*hrange) * (1 + (yy - 1400) / 3000); w = h * r.uniform(0.15, 0.21)
            gold = r.random() < gold_frac
            if gold:
                c = np.array([222, 150, 46]) * r.uniform(0.75, 1.05) + r.normal(0, 8, 3)
            else:
                c = np.array([38, 62, 50]) * r.uniform(0.75, 1.1)
            lit = c * 1.18 + np.array([18, 12, 0]); dk = c * 0.7
            lit = tuple(int(v) for v in np.clip(lit * (1 - haze_amt) + np.array([170, 196, 214]) * haze_amt, 0, 255))
            dk = tuple(int(v) for v in np.clip(dk * (1 - haze_amt) + np.array([150, 176, 200]) * haze_amt, 0, 255))
            # irregular spire: tiers of branch tips with random reach, darker shadow side on the left
            k = r.integers(6, 10)
            ys = np.linspace(yy - h, yy, k + 1)
            reach = np.linspace(0.05, 1, k + 1) ** 0.9 * w * r.uniform(0.75, 1.2, k + 1)
            L, R = [], []
            for i in range(k + 1):
                L += [(xx - reach[i], ys[i]), (xx - reach[i] * 0.45, ys[i] - h / k * 0.15)]
                R += [(xx + reach[i] * r.uniform(0.85, 1.1), ys[i] + r.uniform(-2, 2)), (xx + reach[i] * 0.45, ys[i] - h / k * 0.15)]
            dm.polygon([(p * S, q * S) for p, q in [(xx, yy - h)] + R + L[::-1]], fill=255)
            dc.polygon([(p * S, q * S) for p, q in [(xx, yy - h)] + R + L[::-1]], fill=dk)
            split = xx - w * 0.15
            dc.polygon([(p * S, q * S) for p, q in [(xx, yy - h)] + R + [(split, yy)]], fill=lit)
        c = np.asarray(cimg.resize((W, H), Image.LANCZOS), np.float32)
        a = np.asarray(mimg.resize((W, H), Image.LANCZOS), np.float32) / 255
        return c, a
    t1 = lambda xx: 1520 + 120 * np.sin(xx / 260 + 1) + 60 * np.sin(xx / 90)
    c, a = forest(t1, 7000, (16, 30), 0.55, 0.45, 21, yfill=(122, 146, 150), depth=300)
    img = img * (1 - a[..., None]) + c * a[..., None]
    mist = np.exp(-((Y - 1700) / 120) ** 2) * (0.5 + 0.5 * fbm(H, W, 5, 22, 3))
    img = img * (1 - mist[..., None] * 0.5) + np.array([222, 230, 236]) * mist[..., None] * 0.5
    t2 = lambda xx: 1760 + 140 * np.sin(xx / 330 + 3.2) + 30 * np.sin(xx / 70)
    c, a = forest(t2, 5200, (30, 54), 0.6, 0.25, 23, yfill=(98, 112, 100), depth=300)
    img = img * (1 - a[..., None]) + c * a[..., None]
    t3 = lambda xx: 1980 + 90 * np.sin(xx / 400 + 0.4)
    c, a = forest(t3, 2600, (52, 90), 0.62, 0.1, 24, yfill=(62, 66, 50), depth=260)
    img = img * (1 - a[..., None]) + c * a[..., None]

    # --- alpine lake with reflection of everything above the shoreline
    shore = 2150 + 12 * noise1d(W, 5, 30)
    lake_top = int(shore.min())
    yy = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, W), np.float32)
    rip = noise1d(W * 4, 6, 31, 0.6, 30)
    wob = np.sin(Y * 0.22 + fbm(H, W, 3, 32, 8) * 9) * np.clip((Y - lake_top) / 600, 0, 1) * 6
    src_y = 2 * shore[None, :] - Y - 4 + wob * 0.4
    src_x = X + wob
    refl = np.stack([map_coordinates(img[..., ch], [np.clip(src_y, 0, H - 1), np.clip(src_x, 0, W - 1)], order=1) for ch in range(3)], -1)
    refl = gaussian_filter(refl, (2.5, 0.6, 0))
    water = refl * 0.78 + np.array([22, 40, 56]) * 0.22
    sheen = np.clip((np.sin(Y * 0.5 + fbm(H, W, 4, 33, 20) * 14) - 0.85) * 6, 0, 1) * np.clip((Y - lake_top) / 300, 0, 1)
    water += sheen[..., None] * np.array([60, 70, 80]) * 0.35
    lm = np.clip((Y - shore[None, :]) / 1.5, 0, 1)
    img = over(img, lm, water)
    # thin bright shoreline
    sl = np.exp(-((Y - shore[None, :] - 2) / 2.0) ** 2) * 0.45
    img = img + sl[..., None] * np.array([200, 190, 160])
    bg = img

    # --- foreground: rocky bank with tall golden larches on both sides
    S = 2
    cimg = Image.new("RGB", (W * S, H * S)); mimg = Image.new("L", (W * S, H * S), 0)
    dc = ImageDraw.Draw(cimg); dm = ImageDraw.Draw(mimg)
    r = np.random.default_rng(41)
    # ground: rises at both edges, lowest in the middle
    gx = np.arange(-20, W + 30, 6).astype(np.float32)
    gy = 2700 + 380 * ((gx - 760) / 760) ** 2 * -1 + 520 + noise1d(len(gx), 6, 42, 0.55, 8) * 30
    gy = 2960 - 330 * np.abs((gx - 700) / 740) ** 2.5 + noise1d(len(gx), 6, 42, 0.55, 8) * 22
    poly = [(-20 * S, H * S)] + [(a * S, b * S) for a, b in zip(gx, gy)] + [((W + 30) * S, H * S)]
    dm.polygon(poly, fill=255); dc.polygon(poly, fill=(70, 58, 40))
    gyf = lambda xx: float(np.interp(xx, gx, gy))
    def larch(bx, by, h, seed, pal=(228, 158, 46), alt=(200, 110, 34), wid=0.2):
        q = np.random.default_rng(seed)
        top = by - h; lean = q.uniform(-0.04, 0.04)
        tx = lambda yv: bx + (by - yv) * lean
        dm.line([(bx * S, by * S), (tx(top) * S, top * S)], fill=255, width=int(S * h * 0.014) + 2)
        dc.line([(bx * S, by * S), (tx(top) * S, top * S)], fill=(52, 36, 26), width=int(S * h * 0.014) + 2)
        nb = int(h / 14)
        for j in range(nb):
            f = j / nb; yv = top + f * h * 0.92 + q.uniform(-6, 6)
            Lmax = h * wid * (0.15 + 0.85 * np.sin(np.pi * min(1, f * 0.95 + 0.05)) ** 0.8) * (0.25 + 0.75 * f ** 0.6)
            for side in (-1, 1):
                L = Lmax * q.uniform(0.55, 1.1)
                droop = q.uniform(0.15, 0.4)
                xs0 = tx(yv)
                pts = [(xs0 + side * L * s, yv - L * 0.25 * s + droop * L * s * s) for s in np.linspace(0, 1, 9)]
                dm.line([(p * S, v * S) for p, v in pts], fill=255, width=S * 2)
                dc.line([(p * S, v * S) for p, v in pts], fill=(58, 40, 28), width=S * 2)
                for s in np.linspace(0.08, 1, int(L / 6) + 2):
                    px = xs0 + side * L * s + q.normal(0, 4); py = yv - L * 0.25 * s + droop * L * s * s + q.normal(0, 4) + 3
                    rr = q.uniform(4, 9) * (1.2 - 0.5 * s)
                    lightk = 0.65 + 0.55 * (side > 0) * s + q.uniform(-0.1, 0.15) - 0.25 * (1 - f) * 0
                    base = np.array(pal) * lightk + q.normal(0, 6, 3)
                    if q.random() < 0.12: base = np.array(alt) * lightk
                    col = tuple(int(v) for v in np.clip(base, 0, 255))
                    box = [(px - rr) * S, (py - rr * 0.8) * S, (px + rr) * S, (py + rr * 0.8) * S]
                    dm.ellipse(box, fill=255); dc.ellipse(box, fill=col)
    # left: two big larches, right: one tall plus one medium; small dark spruce between
    for bx, h, sd in [(-30, 1650, 55), (190, 2420, 51), (1330, 1950, 53)]:
        larch(bx, gyf(bx) + 10, h, sd)
    for bx, h in [(440, 420), (520, 300), (1090, 380), (1170, 260)]:
        larch(bx, gyf(bx) + 8, h, int(bx), pal=(46, 82, 58), alt=(36, 64, 46), wid=0.16)
    for _ in range(2600):
        bx = r.uniform(-10, W + 10); dep = r.random(); by = gyf(bx) + dep * 300 - 4; L = r.uniform(18, 60) * (1 + dep); bend = r.uniform(-0.4, 0.4)
        c = tuple(int(v) for v in np.array([200, 152, 72]) * r.uniform(0.5, 1.05) * (1 - 0.35 * dep))
        dm.line([(bx * S, by * S), ((bx + bend * L) * S, (by - L) * S)], fill=255, width=S * 2)
        dc.line([(bx * S, by * S), ((bx + bend * L) * S, (by - L) * S)], fill=c, width=S * 2)
    fc = np.asarray(cimg.resize((W, H), Image.LANCZOS), np.float32)
    fga = np.asarray(mimg.resize((W, H), Image.LANCZOS), np.float32) / 255
    fc = fc / np.maximum(fga[..., None], 1e-3)
    tex = fbm(H, W, 7, 60, 12, 0.6)
    fc *= (0.82 + 0.3 * tex[..., None])
    # boulder shading and ground darkening toward the bottom
    fc *= np.clip(1.1 - (Y - 2600) / 1600, 0.55, 1.1)[..., None]
    # sun-side rim light on the larch canopies
    edge = gaussian_filter(fga, 6)
    rim = np.clip(fga - np.roll(edge, -12, axis=1), 0, 1)
    fc += gaussian_filter(rim, 1.2)[..., None] * np.array([120, 90, 40]) * np.clip(1.2 - Y / 3000, 0.2, 1)[..., None]
    # light haze on the tallest crowns so they sit in the same air as the valley
    hz = np.clip((1300 - Y) / 1300, 0, 1) * 0.12
    fc = fc * (1 - hz[..., None]) + np.array([200, 214, 226]) * hz[..., None]
    # warm sun bloom crossing in front of everything
    save("larch_valley", bg, fga, fc)

# ============================================================ Basalt Coast (hexagonal causeway at golden hour)
def basalt_coast():
    HOR = 1640; SUN = (1080, 1480)
    sky = vgrad([(0, (44, 54, 70)), (0.2, (78, 92, 110)), (0.4, (150, 150, 150)), (HOR / H, (232, 196, 150)), (1, (232, 196, 150))])
    # layered stratocumulus with sun-lit undersides
    cl = fbm(H, W, 7, 70, 3, 0.55)
    cl = np.asarray(Image.fromarray(cl).resize((W, H // 2), Image.BICUBIC).resize((W, H), Image.BICUBIC)) * 0.4 + cl * 0.6
    cd = np.clip((cl - 0.45) * 3.0, 0, 1) * np.clip((HOR - 120 - Y) / 300, 0, 1)
    lit = np.clip(np.roll(cl, -14, axis=0) - cl + 0.5, 0, 1)
    dsun = np.sqrt(((X - SUN[0]) / 1.2) ** 2 + (Y - SUN[1]) ** 2)
    warm = np.exp(-dsun / 650)
    ccol = np.array([62, 66, 78])[None, None] * (0.75 + 0.6 * lit[..., None]) + (np.array([255, 170, 90]) * warm[..., None] * (lit[..., None] ** 2) * 0.9)
    img = sky * (1 - cd[..., None] * 0.85) + ccol * cd[..., None] * 0.85
    img = glow(img, *SUN, 520, 260, (255, 200, 130), 0.55)
    img = glow(img, *SUN, 70, 70, (255, 245, 220), 1.1)
    # crepuscular rays through the cloud gaps
    ang = np.arctan2(X - SUN[0], SUN[1] - Y + 1)
    rr = fbm(1, 1600, 6, 71, 30, 0.6)[0]
    ra = rr[np.clip(((ang + 1.6) / 3.2 * 1599).astype(int), 0, 1599)]
    rays = np.clip((ra - 0.5) * 3, 0, 1) * np.exp(-dsun / 900) * (Y < HOR) * (1 - cd * 0.7)
    img = screen(img, rays[..., None] * np.array([255, 200, 140]) * 0.2)
    # --- sea, textured in ground-plane perspective so swells compress toward the horizon
    f = 1500.0; camh = 3.0; cx0 = 560.0
    dy = np.maximum(Y - HOR, 0.6)
    gz = camh * f / dy; gxp = (X - cx0) * gz / f
    T = fbm(1024, 1024, 7, 72, 4, 0.55); T = (T - T.mean()) / T.std()
    Tt = np.concatenate([T, T[:, ::-1]], 1); Tt = np.concatenate([Tt, Tt[::-1]], 0)  # mirrored = seamless
    def samp(tex, uu, vv):
        n = tex.shape[0]
        return map_coordinates(tex, [np.mod(vv, n), np.mod(uu, n)], order=1, mode="wrap")
    uu = gxp * 26.0; vv = gz * 90.0
    wv = samp(Tt, uu, vv) + 0.5 * samp(Tt, uu * 2.3 + 300, vv * 2.3 + 500)
    dwv = np.gradient(wv, axis=0)
    d = np.clip((Y - HOR) / (H - HOR), 0, 1)
    sea = vgrad([(0, (128, 130, 132)), (0.08, (78, 88, 98)), (0.5, (40, 52, 62)), (1, (22, 32, 42))], d)
    path = np.exp(-((X - SUN[0]) / (40 + np.maximum(Y - HOR, 0) * 0.5)) ** 2)
    glit = np.clip(-dwv * 4 - 0.15, 0, 1) ** 1.5 * path
    sea = sea * (0.9 + 0.1 * np.tanh(wv)[..., None]) + np.clip(-dwv, 0, 1)[..., None] * np.array([40, 44, 50]) * np.exp(-(Y - HOR) / 700)[..., None]
    sea = sea + glit[..., None] * np.array([255, 212, 150]) * 1.1 + path[..., None] * np.array([110, 70, 30]) * 0.4 * np.exp(-(Y - HOR) / 400)[..., None]
    img = np.where((Y > HOR)[..., None], sea, img)
    img += np.exp(-((Y - HOR) / 2.5) ** 2)[..., None] * np.array([70, 56, 40])
    # --- distant sea stacks with haze and foam at their bases
    S = 2
    m = Image.new("L", (W * S, H * S), 0); dd = ImageDraw.Draw(m)
    stacks = [(720, 170, 330, 0.62), (865, 70, 150, 0.6), (1330, 140, 250, 0.7), (380, 110, 140, 0.45)]
    r = np.random.default_rng(73)
    for cx, w, h, fl in stacks:
        base = HOR + 3
        n_ = 80; yy_ = np.linspace(0, 1, n_)
        lx_ = cx - w / 2 * (1 + 0.25 * yy_ ** 3) + noise1d(n_, 6, int(cx), 0.6, 5) * w * 0.12 + (1 - yy_) ** 4 * w * 0.2
        rx_ = cx + w / 2 * (1 + 0.3 * yy_ ** 3) + noise1d(n_, 6, int(cx) + 1, 0.6, 5) * w * 0.12 - (1 - yy_) ** 4 * w * 0.15
        topn = noise1d(30, 5, int(cx) + 2, 0.65, 4)
        toppts = [(lx_[0] + (rx_[0] - lx_[0]) * t_, base - h + topn[i] * h * 0.05 + abs(t_ - 0.45) ** 2 * h * 0.25) for i, t_ in enumerate(np.linspace(0, 1, 30))]
        pts = [(a_, base - h * (1 - t_)) for a_, t_ in zip(lx_[::-1], yy_[::-1])][::-1]
        pts = [(lx_[i], base - h * (1 - yy_[i])) for i in range(n_)][::-1] + toppts + [(rx_[i], base - h * (1 - yy_[i])) for i in range(n_)]
        dd.polygon([(p * S, q * S) for p, q in pts], fill=255)
    m = np.asarray(m.resize((W, H), Image.LANCZOS), np.float32) / 255
    stex = gaussian_filter(fbm(H, W // 6, 5, 74, 6, 0.55), 0.5); stex = np.asarray(Image.fromarray(stex).resize((W, H), Image.BICUBIC))
    vcol = np.array([66, 68, 76]) * (0.8 + 0.4 * stex[..., None])
    vcol = vcol * 0.6 + np.array([168, 156, 146]) * 0.4
    # sun-side rim on the stacks
    srim = np.clip(m - np.roll(gaussian_filter(m, 3), -6, axis=1), 0, 1)
    vcol = vcol + srim[..., None] * np.array([255, 190, 120]) * 0.5
    img = over(img, m, vcol)
    foam = np.clip(gaussian_filter(m, (1.5, 10)) * 3 - m * 3, 0, 1) * (Y > HOR + 2) * (0.4 + fbm(H, W, 4, 75, 30))
    img = img + foam[..., None] * np.array([190, 186, 178]) * 0.5
    bg = img

    # --- foreground: hexagonal causeway in perspective + column cliff on the left
    S = 2
    cimg = Image.new("RGB", (W * S, H * S)); mimg = Image.new("L", (W * S, H * S), 0)
    dc = ImageDraw.Draw(cimg); dm = ImageDraw.Draw(mimg)
    def proj(gx, gz, hgt): return cx0 + f * gx / gz, HOR + f * (camh - hgt) / gz
    R = 0.26
    cells = []
    q = np.random.default_rng(80)
    for j in range(-10, 60):
        for i in range(-60, 80):
            gx = R * 1.5 * i; gz = R * np.sqrt(3) * (j + 0.5 * (i % 2)) + 1.0
            if gz < 2.0 or gz > 16: continue
            edge_z = 5.4 + 0.5 * gx + 0.9 * np.sin(gx * 1.3) + q.normal(0, 0.22)
            if gz > edge_z: continue
            sx, sy = proj(gx, gz, 0)
            if sx < 150 or sx > W + 200: continue
            hgt = 0.3 * np.sin(gx * 0.9 + 1) + 0.28 * np.cos(gz * 1.1 + gx * 0.4) + q.uniform(-0.16, 0.2) - 0.35 * max(0, gz - edge_z + 2.0)
            cells.append((gz, gx, hgt))
    cells.sort(key=lambda c: -c[0])
    LX, LZ = 0.75, 0.66   # low sun to the right, out at sea
    for gz, gx, hgt in cells:
        rot = q.normal(0, 0.05); rr = R * q.uniform(0.9, 1.0)
        verts = [(gx + rr * np.cos(rot + k * np.pi / 3) * q.uniform(0.93, 1.05), gz + rr * np.sin(rot + k * np.pi / 3) * q.uniform(0.93, 1.05)) for k in range(6)]
        top = [proj(a, b, hgt) for a, b in verts]
        bot = [proj(a, b, -2.0) for a, b in verts]
        for k in range(6):
            a0, b0 = verts[k]; a1, b1 = verts[(k + 1) % 6]
            nx, nz = (b1 - b0), -(a1 - a0)
            mx, mz = (a0 + a1) / 2 - gx, (b0 + b1) / 2 - gz
            if nx * mx + nz * mz < 0: nx, nz = -nx, -nz
            if nx * -(a0 + a1) / 2 + nz * -(b0 + b1) / 2 <= 0: continue
            nl = np.hypot(nx, nz); lam = max(0, (nx * LX + nz * LZ) / nl)
            col = np.array([30, 31, 35]) * (0.8 + 0.7 * lam) + np.array([120, 70, 30]) * lam ** 4
            poly = [top[k], top[(k + 1) % 6], bot[(k + 1) % 6], bot[k]]
            dc.polygon([(p * S, v * S) for p, v in poly], fill=tuple(int(c) for c in np.clip(col, 0, 255)))
            dm.polygon([(p * S, v * S) for p, v in poly], fill=255)
        sx, sy = proj(gx, gz, hgt)
        wet = q.random() ** 0.6
        skyc = bg[int(np.clip(2 * HOR - sy, 0, HOR - 1)), int(np.clip(sx, 0, W - 1))]
        col = np.array([50, 49, 52]) * (1 - wet * 0.45) + skyc * wet * 0.5 * (0.35 + 0.65 * np.exp(-abs(sx - SUN[0]) / 420))
        dc.polygon([(p * S, v * S) for p, v in top], fill=tuple(int(c) for c in np.clip(col, 0, 255)))
        dm.polygon([(p * S, v * S) for p, v in top], fill=255)
        # crisp lit lip on the sun-facing top edges
        for k in range(6):
            a0, b0 = verts[k]; a1, b1 = verts[(k + 1) % 6]
            nx, nz = (b1 - b0), -(a1 - a0)
            if nx * ((a0 + a1) / 2 - gx) + nz * ((b0 + b1) / 2 - gz) < 0: nx, nz = -nx, -nz
            lam = (nx * LX + nz * LZ) / np.hypot(nx, nz)
            if lam > 0.5:
                dc.line([(top[k][0] * S, top[k][1] * S), (top[(k + 1) % 6][0] * S, top[(k + 1) % 6][1] * S)], fill=(150, 116, 80), width=S)
    # column cliff on the left: irregular prisms with stepped, tilted tops
    xx = -30.0; k = 0
    prev = 560
    while xx < 600:
        w = q.uniform(20, 46)
        base_top = 560 + (max(xx, 0) / 600) ** 1.8 * 1500
        topy = base_top + q.uniform(-110, 110) + (q.random() < 0.3) * q.uniform(80, 300)
        tilt = q.uniform(-8, 12)
        nf = 2 if w < 30 else 3
        cuts = np.sort(q.uniform(0.2, 0.8, nf - 1)); edges = [xx] + list(xx + cuts * w) + [xx + w]
        shades = [0.5, 0.85, 1.15] if nf == 3 else [0.55, 1.05]
        for s_ in range(nf):
            c = np.array([38, 38, 42]) * shades[s_] * q.uniform(0.85, 1.1) + (s_ == nf - 1) * np.array([22, 12, 4])
            t0 = topy + tilt * (edges[s_] - xx) / w; t1 = topy + tilt * (edges[s_ + 1] - xx) / w
            poly = [(edges[s_], t0), (edges[s_ + 1], t1), (edges[s_ + 1], H + 10), (edges[s_], H + 10)]
            dc.polygon([(float(p * S), float(v * S)) for p, v in poly], fill=tuple(int(v) for v in c))
            dm.polygon([(float(p * S), float(v * S)) for p, v in poly], fill=255)
        # flat top face catching the low sun
        capp = [(xx, topy), (xx + w * 0.35, topy - 6), (xx + w, topy + tilt - 4), (xx + w, topy + tilt), (xx, topy + 1)]
        dc.polygon([(float(p * S), float(v * S)) for p, v in capp], fill=tuple(int(v) for v in np.array([128, 100, 72]) * q.uniform(0.75, 1.1)))
        dm.polygon([(float(p * S), float(v * S)) for p, v in capp], fill=255)
        yj = topy + q.uniform(60, 220)
        while yj < H:
            off = q.uniform(-6, 6)
            dc.line([(float(xx * S), float(yj * S)), (float((xx + w) * S), float((yj + off) * S))], fill=(16, 16, 20), width=S * 2)
            dc.line([(float(xx * S), float((yj + 2.5) * S)), (float((xx + w) * S), float((yj + off + 2.5) * S))], fill=(78, 70, 64), width=S)
            yj += q.uniform(110, 330)
        dc.line([(float(xx * S), float(topy * S)), (float(xx * S), float(H * S))], fill=(12, 12, 16), width=S * 2)
        xx += w; k += 1
    fc = np.asarray(cimg.resize((W, H), Image.LANCZOS), np.float32)
    fga = np.asarray(mimg.resize((W, H), Image.LANCZOS), np.float32) / 255
    fc = fc / np.maximum(fga[..., None], 1e-3)
    tex = fbm(H, W, 7, 81, 14, 0.6)
    vt = np.asarray(Image.fromarray(fbm(H // 8, W, 5, 83, 30, 0.6)).resize((W, H), Image.BICUBIC))  # vertical weathering streaks
    fc *= (0.82 + 0.3 * tex[..., None]) * (0.88 + 0.24 * vt[..., None])
    # sparse ochre lichen on the cliff, fine-grained
    li = np.clip((fbm(H, W, 7, 82, 40, 0.65) - 0.62) * 6, 0, 1) * 0
    fc = fc * (1 - li[..., None]) + np.array([150, 128, 70]) * li[..., None]
    edge = gaussian_filter(fga, 8)
    rim = np.clip(fga - np.roll(edge, -14, axis=1), 0, 1) * (X < 650)
    fc += gaussian_filter(rim, 1.2)[..., None] * np.array([220, 150, 80]) * 0.45
    fc *= np.clip(1.05 - (Y - 2400) / 2400, 0.72, 1.05)[..., None]
    save("basalt_coast", bg, fga, fc)

if ONLY in (None, "larch"): larch_valley()
if ONLY in (None, "basalt"): basalt_coast()
