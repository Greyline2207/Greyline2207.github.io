# Layr Originals weekly drop 2026-12-14: seamless loops "Caustic Pool" and "Paper Tide".
# Every motion term uses an integer number of cycles over t in [0, 2*pi), so frame N == frame 0.
# Run from repo root: python3 tools/originals/drop_2026_12_14_loops.py [caustic|paper]   (writes into out/)
import numpy as np, subprocess, sys, os
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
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

# ---------------------------------------------------------------- Caustic Pool
# Sunlight refracted by a gently moving water surface onto a rippled sand floor.
# Caustic brightness = 1/|det J| of the refraction map, computed per colour channel for a faint prismatic fringe.
KK = float(os.environ.get('KK', '0.4'))
def caustic_pool():
    S = 1                               # compute at full resolution, upsample (caustics are soft anyway)
    w, h = W // S, H // S
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = X / w, Y / w                 # square units, v runs 0..2.22
    rng = np.random.default_rng(1214)
    waves = []
    for i in range(14):
        ang = rng.uniform(0, TAU); k = rng.uniform(22, 48)
        m = int(rng.choice([1, 1, 2, 2, 3])) * int(rng.choice([-1, 1]))
        waves.append((np.cos(ang) * k, np.sin(ang) * k, rng.uniform(0, TAU), m, 1.0 / k ** 2))
    # sand floor: soft ripple marks + grain, static
    Yf, Xf = np.mgrid[0:H, 0:W].astype(np.float32)
    warp = fbm(H, W, 5, 3, 3, 0.55)
    rip = np.sin((Yf * 0.9 + Xf * 0.25) / 34 + warp * 9)
    sand = fbm(H, W, 7, 4, 24, 0.6)
    floor = np.array([226, 212, 176], np.float32) * (0.86 + 0.08 * rip[..., None] + 0.12 * (sand[..., None] - 0.5))
    pebbles = np.clip((fbm(H, W, 6, 5, 40, 0.6) - 0.7) * 5, 0, 1)
    floor = floor * (1 - 0.25 * pebbles[..., None])
    vv = Yf / H; uu = Xf / W
    depth_tint = np.array([120, 226, 242], np.float32) * (1 - vv[..., None]) + np.array([36, 150, 200], np.float32) * vv[..., None]
    vig = (1 - 0.35 * ((uu - 0.5) ** 2 * 2 + (vv - 0.4) ** 2))[..., None]
    def frame(t):
        hx = np.zeros((h, w), np.float32); hy = np.zeros_like(hx); hxx = np.zeros_like(hx); hyy = np.zeros_like(hx); hxy = np.zeros_like(hx)
        for kx, ky, ph, m, a in waves:
            arg = kx * u + ky * v + ph + m * t
            c = np.cos(arg); s_ = np.sin(arg)
            hx += a * kx * c; hy += a * ky * c
            hxx -= a * kx * kx * s_; hyy -= a * ky * ky * s_; hxy -= a * kx * ky * s_
        out = []
        for kk in (KK * 0.985, KK, KK * 1.02):  # R, G, B refraction strength -> slight dispersion
            det = (1 + kk * hxx) * (1 + kk * hyy) - (kk * hxy) ** 2
            out.append(1.0 / (np.abs(det) + 0.12))
        cau = np.stack(out, -1)
        cau = gaussian_filter(cau, (1.0, 1.0, 0))
        cau = np.clip((cau - 0.8) * 0.36, 0, 1.5) ** 1.15
        cau = np.asarray(Image.fromarray(np.clip(cau * 80, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 80
        # floor seen through the moving surface: small refraction offset
        dx = np.asarray(Image.fromarray(hx).resize((W, H), Image.BICUBIC)) * 9
        dy = np.asarray(Image.fromarray(hy).resize((W, H), Image.BICUBIC)) * 9
        fl = np.stack([map_coordinates(floor[..., c], [np.clip(Yf + dy, 0, H - 1), np.clip(Xf + dx, 0, W - 1)], order=1) for c in range(3)], -1)
        img = fl * (depth_tint / 255 * 0.85 + 0.1)
        img = img + cau * np.array([190, 240, 250]) * (0.75 - 0.3 * vv[..., None])
        img = img * vig
        # soft surface sheen bands near the top
        img = img + np.exp(-vv / 0.12)[..., None] * np.array([40, 70, 70]) * 0.6
        return img
    if os.environ.get("TEST"):
        Image.fromarray(np.clip(frame(1.0), 0, 255).astype(np.uint8)).resize((540, 1200), Image.LANCZOS).save(f"out/ctest_{KK}.jpg"); return
    enc("caustic_pool", frame)

# ---------------------------------------------------------------- Paper Tide
# Layered cut-paper waves in terracotta, sand and sage under a paper sun, each layer casting a soft shadow on the one behind.
def paper_tide():
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    x = np.arange(W, dtype=np.float32) / W
    paper = fbm(H, W, 7, 21, 30, 0.65)
    fib = np.asarray(Image.fromarray(fbm(H // 3, W, 4, 22, 120, 0.6)).resize((W, H), Image.BICUBIC))
    ptex = (0.94 + 0.08 * (paper - 0.5) + 0.04 * (fib - 0.5))[..., None]
    sky = np.array([246, 234, 214], np.float32) * (1 - Y / H * 0.3)[..., None] + np.array([240, 196, 160], np.float32) * (Y / H * 0.3)[..., None]
    # paper sun with two concentric paper rings
    SUN = (720, 760)
    rr = np.sqrt((X - SUN[0]) ** 2 + (Y - SUN[1]) ** 2)
    layers = [  # base y, colour, amplitude px, wave number (cycles across width), time cycles m (signed)
        (1080, (226, 172, 140), 36, 1.5, 1),
        (1230, (210, 140, 108), 46, 2.0, -1),
        (1390, (196, 112, 84), 52, 1.5, 2),
        (1540, (170, 178, 150), 58, 2.5, -1),
        (1690, (132, 154, 132), 62, 2.0, 1),
        (1850, (234, 206, 166), 60, 3.0, -2),
        (2010, (92, 124, 116), 66, 2.0, 1),
        (2170, (186, 96, 72), 70, 2.5, -1),
        (2320, (52, 80, 84), 60, 1.5, 2),
    ]
    rng = np.random.default_rng(7)
    params = [(rng.uniform(0, TAU), rng.uniform(0, TAU), rng.uniform(0, TAU)) for _ in layers]
    def frame(t):
        img = sky.copy()
        disc = np.clip(260 - rr, 0, 1); ring1 = np.clip(330 - rr, 0, 1) * (1 - disc); ring2 = np.clip(400 - rr, 0, 1) * (1 - np.clip(330 - rr, 0, 1))
        bob = 10 * np.sin(t)
        for m, col, sh in ((ring2, (244, 212, 178), 0), (ring1, (238, 184, 140), 0), (disc, (226, 120, 82), 0)):
            mm = np.roll(m, int(round(bob)), axis=0)
            shade = np.roll(np.clip((np.roll(mm, 10, axis=0) - mm), 0, 1), 0, axis=0)
            img = img * (1 - 0.18 * gaussian_filter(np.roll(mm, 8, axis=0), 6)[..., None] * (1 - mm[..., None]))
            img = img * (1 - mm[..., None]) + np.array(col, np.float32) * mm[..., None]
        for (base, col, A, kc, m), (p1, p2, p3) in zip(layers, params):
            yl = (base + A * np.sin(TAU * kc * x + p1 + m * t)
                  + A * 0.35 * np.sin(TAU * kc * 2 * x + p2 - 2 * m * t)
                  + A * 0.15 * np.sin(TAU * 7 * x + p3 + t * (1 if m > 0 else -1)))
            d = Y - yl[None, :]
            cover = np.clip(d + 0.5, 0, 1)
            shadow = np.exp(-np.maximum(-d, 0) / 22) * (d < 0) * 0.32          # soft shadow on the layer behind
            img = img * (1 - shadow[..., None])
            lay = np.array(col, np.float32) * (1.06 - 0.16 * np.clip(d / 260, 0, 1))[..., None]
            lay = lay + np.exp(-np.maximum(d, 0) / 2.2)[..., None] * 26 * (d >= 0)[..., None]   # lit paper edge
            img = img * (1 - cover[..., None]) + lay * cover[..., None]
        return img * ptex
    enc("paper_tide", frame)

if ONLY in (None, "caustic"): caustic_pool()
if ONLY in (None, "paper"): paper_tide()
