# Layr Originals weekly drop 2026-12-14 (second set): depth scenes "Ice Hollow" and "Poppy Hill".
# Run from repo root: python3 tools/originals/drop_2026_12_14b_scenes.py [ice|poppy]  (writes into out/)
import numpy as np, os, sys
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.spatial import cKDTree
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
def grain(a, s, seed):
    return a + np.random.default_rng(seed).normal(0, s, a.shape[:2])[..., None]
def save(name, bg, fga, fgrgb):
    bg8 = np.clip(grain(bg, 2.4, 11), 0, 255).astype(np.uint8)
    Image.fromarray(bg8).save(f"out/{name}_bg.jpg", quality=92, optimize=True)
    m = np.clip(fga, 0, 1)
    fg8 = np.clip(grain(fgrgb, 2.0, 12), 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([fg8, (m * 255).astype(np.uint8)]), "RGBA").save(f"out/{name}_fg.png", optimize=True)
    comp = (bg8 * (1 - m[..., None]) + fg8 * m[..., None]).astype(np.uint8)
    Image.fromarray(comp).resize((360, 800), Image.LANCZOS).save(f"out/{name}_thumb.jpg", quality=90)
    Image.fromarray(comp).resize((720, 1600), Image.LANCZOS).save(f"out/{name}_check.jpg", quality=90)
    Image.fromarray(comp).save(f"out/{name}_full.jpg", quality=90)
    print(name, "fg top row:", np.argmax((m > 0.5).any(1)))
def hillshade(h, lx, ly, k):
    gy, gx = np.gradient(h)
    return np.clip(0.5 + k * (gx * lx + gy * ly), 0, 1.4)
def worley(spacing, seed, jitter=0.9):
    r = np.random.default_rng(seed)
    gy, gx = np.mgrid[-1:H // spacing + 2, -1:W // spacing + 2]
    pts = np.stack([(gx + 0.5 + r.uniform(-jitter, jitter, gx.shape) / 2) * spacing,
                    (gy + 0.5 + r.uniform(-jitter, jitter, gy.shape) / 2) * spacing], -1).reshape(-1, 2)
    d, _ = cKDTree(pts).query(np.stack([X.ravel(), Y.ravel()], -1), k=2, workers=-1)
    return (d[:, 0].reshape(H, W) / spacing).astype(np.float32), (d[:, 1].reshape(H, W) / spacing).astype(np.float32)

# ============================================================ Ice Hollow: looking out of a glacier cave
def ice_hollow():
    # ---- outside: clear alpine sky, sunlit peaks, glacier valley
    sky = vgrad([(0, (40, 92, 168)), (0.25, (78, 138, 204)), (0.45, (150, 196, 232)), (0.56, (214, 232, 244)), (1, (214, 232, 244))])
    sky = glow(sky, 1040, 760, 520, 420, (255, 246, 226), 0.35)
    img = sky
    # far peaks (hazy), main massif (sharp), with ridged snow faces lit from the right
    for (base, amp, cx, sw, seed, haze) in [(1810, 420, 500, 360, 3, 0.5), (1870, 700, 880, 300, 4, 0.14)]:
        ridge = base - amp * np.exp(-((x - cx) / sw) ** 2) - amp * 0.45 * np.exp(-((x - cx + 520) / 260) ** 2) \
                - amp * 0.35 * np.exp(-((x - cx - 470) / 230) ** 2)
        ridge = ridge + noise1d(W, 7, seed, 0.55, 6) * 38 + np.abs(noise1d(W, 6, seed + 1, 0.6, 16)) * -22
        rn = fbm(H, W, 7, seed + 2, 5, 0.55); rid = 1 - np.abs(rn * 2 - 1)
        hf = -np.abs(X - cx - 90 * (fbm(H, W, 3, seed + 3, 3) - 0.5)) * 0.8 + rid ** 2 * 90
        sh = hillshade(gaussian_filter(hf, 2.6), 1.0, -0.4, 0.75)
        snow = np.array([246, 248, 252]) * (0.62 + 0.4 * sh[..., None]) + np.array([-110, -60, 0]) * np.clip(1 - sh, 0, 1)[..., None]
        rockamt = np.clip((rid - 0.7) * 4, 0, 1) * np.clip(1.2 - sh, 0, 1) * np.clip((Y - ridge[None, :] - 60) / 200, 0, 1)
        face = snow * (1 - rockamt[..., None] * 0.7) + np.array([70, 74, 90]) * rockamt[..., None] * 0.7
        h = np.clip((Y - 1450) / 500, 0, 1) * 0.35 + haze
        face = face * (1 - h[..., None]) + np.array([196, 220, 240]) * h[..., None]
        img = over(img, below(ridge, 1.3), face)
    # glacier valley floor: wide snowfield with crevasse lines receding to the horizon
    hz = 1800 + 10 * noise1d(W, 4, 9)
    t = np.clip((Y - 1800) / 600, 0, 1)
    field = np.array([232, 240, 248]) * (1 - t[..., None]) + np.array([150, 186, 224]) * t[..., None]
    sast = gaussian_filter(fbm(H, W, 6, 11, 5, 0.55), (1, 6))
    field *= (0.95 + 0.09 * sast[..., None])
    drift = np.exp(-((Y - 2000 - 40 * np.sin(X / 300)) / 90) ** 2) * 0.12
    field = field * (1 - drift[..., None]) + np.array([120, 160, 210]) * drift[..., None]
    img = over(img, below(hz, 1.2), field)
    # sun spill on the snow and a soft haze band on the horizon
    img = glow(img, 1000, 1810, 700, 60, (255, 250, 236), 0.35)

    # ---- inside: glossy cave floor that reflects the bright mouth
    floor_y = 2260 + 30 * noise1d(W, 4, 12)
    tf = np.clip((Y - 2260) / 900, 0, 1)
    ice = np.array([60, 150, 210]) * (1 - tf[..., None]) + np.array([8, 34, 82]) * tf[..., None]
    streak = np.exp(-((X - 760) / (220 + tf * 400)) ** 2) * (1 - tf) * 0.7
    ice = ice + streak[..., None] * np.array([170, 200, 220])
    ice *= (0.9 + 0.18 * fbm(H, W, 6, 13, 10)[..., None])
    from scipy.ndimage import map_coordinates
    sy = np.clip(1800 - (Y - 2262) * 0.8, 0, H - 1)
    refl = np.stack([map_coordinates(img[..., ch], [sy, X], order=1) for ch in range(3)], -1)
    refl = gaussian_filter(refl, (6, 2, 0))
    w = 0.6 * (1 - tf[..., None]) ** 1.5; ice = ice * (1 - w) + (refl * 0.8 + np.array([10, 40, 70])) * w
    img = over(img, below(floor_y, 2), ice)
    bg = img

    # ---- foreground: the cave walls, ceiling and hanging icicles
    cx, cy, rx, ry = 760, 1560, 560, 1230
    edge = fbm(H, W, 6, 20, 3, 0.55) - 0.5
    r = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2
    wall = (r > 1 + edge * 0.55).astype(np.float32)
    # foreground ice lip across the bottom
    lip = 2880 - 160 * np.exp(-((x - 260) / 300) ** 2) - 90 * np.exp(-((x - 1220) / 260) ** 2) + noise1d(W, 6, 21) * 36
    wall = np.maximum(wall, below(lip, 1.5))
    # icicles hanging from the ceiling into the clock zone
    ic = Image.new("L", (W * 2, H * 2), 0); d = ImageDraw.Draw(ic)
    rg = np.random.default_rng(22)
    top = np.array([np.argmax(wall[:, int(xx)] < 0.5) if (wall[:, int(xx)] < 0.5).any() else 0 for xx in x]).astype(np.float32)
    top = gaussian_filter(np.where(top < 1, 2000, top), 25)
    for _ in range(140):
        xx = rg.uniform(cx - 520, cx + 520); xi = int(np.clip(xx, 0, W - 1))
        y0 = top[xi] - 90
        L = rg.uniform(110, 260) * (1.0 + 1.8 * np.exp(-((xx - cx) / 260) ** 2) * rg.random() ** 0.6)
        wv = rg.uniform(6, 16) * (L / 160) ** 0.5
        pts = [(xx - wv, y0), (xx + wv, y0), (xx + wv * 0.35, y0 + L * 0.6), (xx + 0.6, y0 + L), (xx - 0.6, y0 + L), (xx - wv * 0.4, y0 + L * 0.55)]
        d.polygon([(p * 2, q * 2) for p, q in pts], fill=255)
    icm = np.asarray(ic.resize((W, H), Image.LANCZOS), np.float32) / 255
    ws = gaussian_filter(wall, 0.8)
    icm = icm * (1 - gaussian_filter(wall, 6))
    fga = np.clip(np.maximum(ws, icm), 0, 1)

    # ice shading: scalloped surface (worley dimples), lit through from the opening
    f1, f2 = worley(120, 23, 1.0)
    f1b, _ = worley(46, 24, 1.0)
    hsc = -(f1 ** 2) * 1.0 - (f1b ** 2) * 0.18 + fbm(H, W, 4, 25, 3) * 2.5
    gy, gx = np.gradient(gaussian_filter(hsc, 5))
    dx, dy = cx - X, (cy - 400) - Y; nd = np.sqrt(dx ** 2 + dy ** 2) + 1
    facing = np.clip(0.6 + 30 * (gx * dx / nd + gy * dy / nd), 0, 1.6)
    dist = distance_transform_edt(fga > 0.5).astype(np.float32)
    rim = np.exp(-dist / 160)
    deep = np.array([8, 30, 78]); mid = np.array([24, 110, 182]); bright = np.array([168, 228, 250])
    col = deep * (1 - rim[..., None]) + mid * rim[..., None]
    col = col * (0.55 + 0.6 * facing[..., None])
    col = col + bright * (np.exp(-dist / 34) * 0.9)[..., None]                       # glowing translucent edge
    rr = np.sqrt(r)
    bands = 0.5 + 0.5 * np.sin(rr * 46 + fbm(H, W, 4, 28, 3) * 7)               # sediment layers following the tunnel
    col = col * (1 - 0.18 * np.clip((bands - 0.8) * 5, 0, 1) * (1 - rim))[..., None]
    col = col * (0.75 + 0.25 * np.clip(1.6 - rr, 0, 1))[..., None]
    bub = np.clip((fbm(H, W, 7, 26, 60, 0.7) - 0.8) * 8, 0, 1) * rim                  # trapped air bubbles
    col = col + np.array([80, 120, 150]) * bub[..., None] * 0.5
    # icicles: clear, brighter, with a cool highlight down the lit side
    icol = np.array([150, 214, 244]) * (0.8 + 0.3 * fbm(H, W, 5, 27, 20)[..., None])
    icol = icol + np.array([90, 40, 10]) * np.clip(np.gradient(gaussian_filter(icm, 2), axis=1) * -6, 0, 1)[..., None]
    col = col * (1 - icm[..., None]) + icol * icm[..., None]
    # light bounce on the bottom lip
    lipglow = np.exp(-((Y - lip[None, :]) / 60) ** 2) * np.exp(-((X - 760) / 500) ** 2) * 0.6
    col = col + np.array([120, 190, 230]) * lipglow[..., None]
    save("ice_hollow", bg, fga, col)

# ============================================================ Poppy Hill: summer meadow, macro poppies in front
def cumulus(sky, seed, cx, cy, span, scale, n=26):
    rg = np.random.default_rng(seed)
    dens = np.zeros((H, W), np.float32)
    for _ in range(n):                                   # cluster of soft puffs, larger in the middle
        px = cx + rg.normal(0, span); dd = abs(px - cx) / span
        r = scale * rg.uniform(0.5, 1.0) * (1.25 - 0.5 * min(dd, 1.2))
        py = cy - rg.uniform(0, 1) * r * 0.9 * (1.3 - 0.6 * min(dd, 1))
        dens += np.exp(-(((X - px) / r) ** 2 + ((Y - py) / (r * 0.85)) ** 2) * 2.2)
    bd = gaussian_filter(dens, scale * 0.08)
    detail = fbm(H, W, 7, seed + 1, 14, 0.62)
    dens = dens * (0.35 + 1.3 * detail) * np.clip((cy + scale * 0.35 - Y) / (scale * 0.25), 0, 1)
    a = np.clip((dens - 0.45) * 2.2, 0, 1)
    lit = np.clip(0.6 + (bd - np.roll(np.roll(bd, int(scale * 0.2), 0), -int(scale * 0.14), 1)) * 1.1, 0, 1)
    lit = lit * (0.55 + 0.45 * np.clip((cy + scale * 0.3 - Y) / (scale * 0.7), 0, 1)) + 0.12 * (detail - 0.5)
    shade = np.array([146, 160, 186]); hi = np.array([255, 252, 246])
    col = shade * (1 - lit[..., None]) + hi * lit[..., None]
    a = gaussian_filter(a, 0.8)
    return sky * (1 - a[..., None]) + col * a[..., None]

def poppy_mesh(draw, cx, cy, R, beta, rot, seed, S, mdraw=None):
    """Draw one poppy: 4 crinkled cup-shaped petals + seed pod, painter's order, light from upper right/behind."""
    rg = np.random.default_rng(seed)
    quads = []
    NT, NR = 26, 12
    L = np.array([0.5, -0.4, 0.75]); L /= np.linalg.norm(L)
    for pi in range(4):
        phi = rot + pi * np.pi / 2 + rg.uniform(-0.2, 0.2)
        half = np.pi / 2 * 0.78; lift = rg.uniform(0.75, 1.0)
        for it in range(NT):
            for ir in range(NR):
                cell = []
                for (a_, b_) in ((it, ir), (it + 1, ir), (it + 1, ir + 1), (it, ir + 1)):
                    th = phi - half + 2 * half * a_ / NT
                    rel = (th - phi) / half
                    redge = R * (1 - 0.32 * rel ** 2) * (1 + 0.04 * np.sin(rel * 9 + pi))
                    r = 0.08 * R + (redge - 0.08 * R) * b_ / NR
                    z = lift * 0.95 * (r / R) ** 1.6 * R + 0.05 * R * np.sin(r / R * 11 + th * 5 + pi) * (r / R)
                    xx, yy = r * np.cos(th), r * np.sin(th)
                    yv = yy * np.cos(beta) - z * np.sin(beta); zv = yy * np.sin(beta) + z * np.cos(beta)
                    cell.append((xx, yv, zv, r / R))
                c = np.array([[q[0], q[1], q[2]] for q in cell])
                n = np.cross(c[1] - c[0], c[3] - c[0]); n /= (np.linalg.norm(n) + 1e-6)
                diff = abs(float(n @ L)); rr = np.mean([q[3] for q in cell])
                quads.append((np.mean(c[:, 1]), cell, diff, rr))
    quads.sort(key=lambda q: -q[0])                     # far (large y) first
    red, deep, glowc = np.array([232, 40, 24.]), np.array([110, 6, 12.]), np.array([255, 110, 50.])
    pod_drawn = False
    for (d, cell, diff, rr) in quads:
        if not pod_drawn and d < 0:
            pod_drawn = True
            pr = R * 0.17; pzv = 0.16 * R * np.cos(beta); py = cy - pzv
            draw.ellipse([(cx - pr) * S, (py - pr * (0.5 + 0.5 * np.sin(beta))) * S, (cx + pr) * S, (py + pr * (0.5 + 0.5 * np.sin(beta))) * S], fill=(96, 112, 74))
            for k in range(14):
                a_ = k / 14 * 2 * np.pi; sx = cx + np.cos(a_) * pr * 1.15; sy = py + np.sin(a_) * pr * 1.15 * (0.5 + 0.5 * np.sin(beta))
                draw.ellipse([(sx - 5) * S, (sy - 5) * S, (sx + 5) * S, (sy + 5) * S], fill=(26, 18, 30))
        t = 0.35 + 0.65 * diff
        col = deep * (1 - t) + red * t
        col = col + (glowc - col) * max(0, rr - 0.65) * 0.9 * (0.5 + 0.5 * diff)   # thin rims glow when backlit
        if rr < 0.3: col = col * (rr / 0.3) * 0.75 + np.array([24, 8, 16.]) * (1 - rr / 0.3)   # dark basal blotch
        col = tuple(int(v) for v in np.clip(col + rg.normal(0, 3, 3), 0, 255))
        poly = [((cx + q[0]) * S, (cy - q[2]) * S) for q in cell]
        draw.polygon(poly, fill=col)
        if mdraw is not None: mdraw.polygon(poly, fill=255)

def poppy_hill():
    sky = vgrad([(0, (40, 98, 176)), (0.3, (82, 146, 212)), (0.55, (170, 206, 234)), (1, (196, 220, 236))])
    sky = cumulus(sky, 31, 980, 1000, 260, 230)
    sky = cumulus(sky, 33, 260, 1380, 200, 150)
    st = np.exp(-((Y - 1600) / 70) ** 2) * (0.5 + 0.5 * fbm(H, W, 6, 36, 4, 0.6)) * 0.55
    sky = sky * (1 - st[..., None]) + np.array([236, 242, 248]) * st[..., None]
    img = sky
    hills = [(1700, 60, 330, 41, (128, 158, 140), 0.5, 0.0),
             (1800, 90, 420, 42, (108, 148, 86), 0.32, 0.3),
             (1960, 120, 520, 43, (94, 142, 62), 0.16, 0.7),
             (2160, 90, 640, 44, (78, 128, 48), 0.0, 1.0)]
    for i, (base, amp, wl, seed, c, hz, pop) in enumerate(hills):
        line = base - amp * np.sin(x / wl + seed) - amp * 0.4 * np.sin(x / (wl * 0.43) + seed * 2) + noise1d(W, 6, seed, 0.5, 8) * 8
        t = np.clip((Y - line[None, :]) / 500, 0, 1)
        tex = fbm(H, W, 7, seed + 100, 8, 0.6)
        col = np.array(c, np.float32) * (1.1 - 0.25 * t[..., None]) * (0.88 + 0.24 * tex[..., None])
        if pop > 0:
            sp = fbm(H, W, 6, seed + 200, 30 + i * 30, 0.75)
            dens = np.clip((sp - (0.62 - 0.08 * pop)) * 7, 0, 1) * np.clip((Y - line[None, :]) / 40, 0, 1)
            col = col * (1 - dens[..., None] * 0.9) + np.array([214, 38, 24]) * dens[..., None] * 0.9
        col = col * (1 - hz) + np.array([186, 210, 226]) * hz
        img = over(img, below(line, 1.5), col)
        if i == 1:   # lone oak on the second ridge
            tx = 1080; ty = line[tx]
            tm = Image.new("L", (W * 2, H * 2), 0); dd = ImageDraw.Draw(tm)
            rg = np.random.default_rng(45)
            dd.rectangle([(tx - 3) * 2, (ty - 60) * 2, (tx + 3) * 2, ty * 2], fill=255)
            for _ in range(70):
                a = rg.uniform(0, 2 * np.pi); rr = rg.uniform(0, 1) ** 0.5
                px = tx + np.cos(a) * rr * 70; py = ty - 110 + np.sin(a) * rr * 50
                s_ = rg.uniform(14, 28); dd.ellipse([(px - s_) * 2, (py - s_) * 2, (px + s_) * 2, (py + s_) * 2], fill=255)
            tma = np.asarray(tm.resize((W, H), Image.LANCZOS), np.float32) / 255
            tsh = np.clip((X - tx) / 80 + 0.4 + (fbm(H, W, 5, 46, 30) - 0.5), 0, 1)
            tcol = np.array([50, 76, 46]) * (1 - tsh[..., None]) + np.array([96, 128, 70]) * tsh[..., None]
            tcol = tcol * 0.75 + np.array([186, 210, 226]) * 0.25
            img = over(img, tma, tcol)
    # out-of-focus mid meadow: a blurred layer of grass and poppies just behind the hero plants
    S = 2
    rg = np.random.default_rng(51)
    mc = Image.new("RGB", (W * S, H * S)); mm = Image.new("L", (W * S, H * S), 0)
    dmc, dmm = ImageDraw.Draw(mc), ImageDraw.Draw(mm)
    for _ in range(500):
        x0 = rg.uniform(0, W); y0 = H; L_ = rg.uniform(300, 900); bend = rg.uniform(-120, 120); w0 = rg.uniform(4, 9)
        g = tuple(int(v) for v in np.array([84, 128, 52]) * rg.uniform(0.75, 1.15))
        pts = [(x0 + bend * (k / 10) ** 2 - w0 * (1 - k / 10), y0 - L_ * k / 10) for k in range(11)] + \
              [(x0 + bend * (k / 10) ** 2 + w0 * (1 - k / 10), y0 - L_ * k / 10) for k in range(10, -1, -1)]
        dmc.polygon([(p * S, q * S) for p, q in pts], fill=g); dmm.polygon([(p * S, q * S) for p, q in pts], fill=255)
    for _ in range(26):
        px, py = rg.uniform(0, W), rg.uniform(2250, 2800); R = rg.uniform(30, 55) * (py / 2400)
        dmc.line([(px * S, py * S), ((px + rg.uniform(-30, 30)) * S, H * S)], fill=(80, 116, 56), width=5 * S)
        dmm.line([(px * S, py * S), ((px) * S, H * S)], fill=255, width=5 * S)
        poppy_mesh(dmc, px, py, R, rg.uniform(0.2, 0.9), rg.uniform(0, 6), int(rg.integers(1e6)), S, dmm)
    mca = np.asarray(mc.resize((W, H), Image.LANCZOS), np.float32); mma = np.asarray(mm.resize((W, H), Image.LANCZOS), np.float32) / 255
    mca = gaussian_filter(mca * mma[..., None], (5, 5, 0)); mma = gaussian_filter(mma, 5)
    mca = mca / np.maximum(mma[..., None], 1e-3)
    img = gaussian_filter(img, (2.5, 2.5, 0))
    img = img * (1 - mma[..., None]) + mca * mma[..., None]
    bg = glow(img, 1300, 260, 900, 900, (255, 232, 196), 0.16)

    # ---- foreground: sharp hero poppies on tall hairy stems, with a few grass blades
    rg = np.random.default_rng(50)
    cimg = Image.new("RGB", (W * S, H * S)); mimg = Image.new("L", (W * S, H * S), 0)
    dc = ImageDraw.Draw(cimg); dm = ImageDraw.Draw(mimg)
    def curve(x0, top, lean, wig, seed_):
        pts = []
        for k in range(60):
            s_ = k / 59; py = H + 10 - (H + 10 - top) * s_
            pts.append((x0 + lean * (H - py) + wig * np.sin(s_ * 2.6 + seed_), py))
        return pts
    for _ in range(90):        # sharp grass blades, mostly low, a few reaching up
        x0 = rg.uniform(-40, W + 40); L_ = rg.uniform(250, 700) * (1.9 if rg.random() < 0.1 else 1)
        bend = rg.uniform(-0.4, 0.4); w0 = rg.uniform(5, 11)
        g = np.array([62, 104, 38]) * rg.uniform(0.8, 1.15)
        left = [(x0 + bend * (k / 14) ** 2 * L_ - w0 * (1 - k / 14) ** 0.8, H + 10 - L_ * k / 14) for k in range(15)]
        right = [(x0 + bend * (k / 14) ** 2 * L_ + w0 * (1 - k / 14) ** 0.8, H + 10 - L_ * k / 14) for k in range(15)]
        dc.polygon([(p * S, q * S) for p, q in left + right[::-1]], fill=tuple(int(v) for v in g))
        dm.polygon([(p * S, q * S) for p, q in left + right[::-1]], fill=255)
        dc.polygon([(p * S, q * S) for p, q in [(x0, H + 10)] + right[1:]], fill=tuple(int(v) for v in g * 1.25 + 10))
    heads = []
    for i, (sx, top, lean, wig, R, beta, rot) in enumerate([
            (300, 760, 0.05, 26, 132, 0.45, 0.3), (1120, 600, -0.06, 30, 118, 0.85, 1.1),
            (640, 1180, 0.02, 20, 112, 0.25, 2.0), (1280, 1500, -0.03, 18, 96, 0.6, 0.7),
            (110, 1580, 0.03, 16, 92, 0.15, 1.5), (900, 1820, -0.02, 14, 84, 1.0, 0.2)]):
        pts = curve(sx, top, lean, wig, i)
        for (p0, p1) in zip(pts[:-1], pts[1:]):
            dc.line([(p0[0] * S, p0[1] * S), (p1[0] * S, p1[1] * S)], fill=(74, 106, 50), width=10)
            dm.line([(p0[0] * S, p0[1] * S), (p1[0] * S, p1[1] * S)], fill=255, width=10)
        for k in range(0, 60, 2):   # fine hairs catching the light
            px, py = pts[k]
            for sgn in (-1, 1):
                dc.line([(px * S, py * S), ((px + sgn * 7) * S, (py - 5) * S)], fill=(150, 170, 110), width=1)
        heads.append((pts[-1][0], pts[-1][1], R, beta, rot, i))
    for (px, py, R, beta, rot, i) in heads:
        poppy_mesh(dc, px, py, R, beta, rot, 70 + i, S, dm)
    c = np.asarray(cimg.resize((W, H), Image.LANCZOS), np.float32)
    a = np.asarray(mimg.resize((W, H), Image.LANCZOS), np.float32) / 255
    c = c / np.maximum(a[..., None], 1e-3) * (a[..., None] > 0)
    rimg = np.clip(-np.gradient(gaussian_filter(a, 1.2), axis=1) * 3, 0, 1)
    c = c + np.array([110, 120, 60]) * rimg[..., None] * 0.6
    save("poppy_hill", bg, a, c)

if ONLY in (None, "ice"): ice_hollow()
if ONLY in (None, "poppy"): poppy_hill()
