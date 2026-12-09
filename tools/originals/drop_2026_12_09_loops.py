# Layr Originals weekly drop 2026-12-09: seamless loops "Contour Drift" and "Firefly Meadow".
# Every motion term uses an integer number of cycles over t in [0, 2*pi), so frame N == frame 0.
# Run from repo root: python3 tools/originals/drop_2026_12_09_loops.py [name]   (writes into out/)
import numpy as np, subprocess, sys, os
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
W, H, N, FPS = 1080, 2400, 120, 15
TAU = 2 * np.pi
Y, X = np.mgrid[0:H, 0:W].astype(np.float32); u = X / W; v = Y / H
os.makedirs("out", exist_ok=True)

def enc(name, fn, thumb_at=0.3):
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-t", "8", f"out/{name}.mp4"], stdin=subprocess.PIPE)
    for k in range(N):
        f = np.clip(fn(k / N * TAU), 0, 255).astype(np.uint8)
        if k == int(N * thumb_at):
            Image.fromarray(f).resize((360, 800), Image.LANCZOS).save(f"out/{name}_thumb.jpg", quality=90)
            Image.fromarray(f).resize((540, 1200), Image.LANCZOS).save(f"out/{name}_check.jpg", quality=90)
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait(); print(name, "done")

# ---------------------------------------------------------------- Contour Drift
rng = np.random.default_rng(1209)
terms = []
for i in range(9):
    ang = rng.uniform(0, TAU); k = rng.uniform(1.6, 4.8) * (1 if i < 6 else 1.9)
    terms.append((np.cos(ang) * k, np.sin(ang) * k, rng.uniform(0, TAU), int(rng.choice([-1, 1])) * (1 if i < 6 else 2), 1 / (1 + i * 0.35)))
px, py = u * 1.0, v * (H / W)
def field(t):
    wx = px + 0.10 * np.sin(py * 2.3 + t + 1.0); wy = py + 0.10 * np.sin(px * 2.9 - t + 2.0)
    f = np.zeros_like(px)
    for kx, ky, ph, m, a in terms: f += a * np.sin(kx * wx + ky * wy + ph + m * t)
    return f
bgc = (np.array([16, 30, 27], np.float32) * (1 - v[..., None]) + np.array([7, 14, 15], np.float32) * v[..., None])
vig = (1 - 0.45 * ((u - 0.5) ** 2 * 2 + (v - 0.45) ** 2 * 1.2))[..., None]
SP = 0.16
def contour(t):
    f = field(t)
    gy, gx = np.gradient(f); g = np.sqrt(gx ** 2 + gy ** 2) + 1e-6
    q = f / SP; d = np.abs(q - np.round(q)) * SP / g          # distance to nearest iso-line in px
    idx = (np.round(q).astype(int) % 5 == 0)
    width = np.where(idx, 1.5, 0.75)
    line = np.clip(width + 0.5 - d, 0, 1)
    # hillshade: light from upper left, elevation tint from deep teal to copper
    shade = np.clip(0.55 + (-gx * 0.7 - gy * 0.7) / (g.mean() * 2.5), 0.25, 1.2)
    e = np.clip((f - f.min()) / (np.ptp(f) + 1e-6), 0, 1)[..., None]
    tint = np.array([20, 52, 48], np.float32) * (1 - e) + np.array([92, 62, 40], np.float32) * e
    img = (bgc + tint * 0.55 * shade[..., None]) * vig
    lc = np.array([228, 214, 182], np.float32) * (0.55 + 0.45 * e) * np.where(idx, 1.0, 0.7)[..., None]
    return img * (1 - line[..., None] * 0.9) + lc * line[..., None] * 0.9

# ---------------------------------------------------------------- Firefly Meadow
r = np.random.default_rng(77)
sky = (np.array([5, 10, 22], np.float32) * (1 - v[..., None]) ** 1.2 + np.array([18, 46, 52], np.float32) * v[..., None])
sky += np.exp(-((v - 0.62) / 0.12) ** 2)[..., None] * np.array([20, 34, 30])
st = np.zeros((H, W), np.float32); n = 900
sx = r.integers(0, W, n); sy = (r.random(n) ** 1.8 * H * 0.55).astype(int); st[sy, sx] = r.random(n) ** 3
sky += (gaussian_filter(st, 0.8) * 500)[..., None] * np.array([0.8, 0.9, 1.0])
def treeline(base, amp, seed, col, S=2):
    rr = np.random.default_rng(seed); m = Image.new("L", (W * S, H * S), 0); d = ImageDraw.Draw(m)
    xs = np.arange(0, W + 8, 4); yy = base + amp * np.cumsum(rr.normal(0, 0.08, len(xs))) * 0
    d.polygon([(0, H * S)] + [(a * S, (base + 30 * np.sin(a / 170 + seed)) * S) for a in xs] + [(W * S, H * S)], fill=255)
    for _ in range(int(W / 14)):
        cx = rr.uniform(-20, W + 20); h = rr.uniform(0.5, 1) * amp; w = h * rr.uniform(0.18, 0.28)
        b = base + 30 * np.sin(cx / 170 + seed) + 10
        d.polygon([(cx * S, (b - h) * S), ((cx - w) * S, b * S), ((cx + w) * S, b * S)], fill=255)
    a = np.asarray(m.resize((W, H), Image.LANCZOS), np.float32) / 255
    return gaussian_filter(a, 1.2 if seed == 3 else 0.6)
for base, amp, seed, col in [(1500, 220, 3, (14, 34, 40)), (1640, 300, 4, (9, 22, 28))]:
    a = treeline(base, amp, seed, col)
    sky = sky * (1 - a[..., None]) + np.array(col, np.float32) * a[..., None]
# meadow: misty rolling midground, then tall dark grass in the foreground
gm = Image.new("L", (W * 2, H * 2), 0); d = ImageDraw.Draw(gm)
xs = np.arange(0, W + 8, 4)
gl = 1880 + 60 * np.sin(xs / 260) + 40 * np.sin(xs / 90 + 1)
d.polygon([(0, H * 2)] + [(a * 2, b * 2) for a, b in zip(xs, gl)] + [(W * 2, H * 2)], fill=255)
for _ in range(30):
    gx0 = r.uniform(0, W); gy0 = 1880 + 60 * np.sin(gx0 / 260) + 40 * np.sin(gx0 / 90 + 1) + 5; L = r.uniform(40, 110)
    d.line([(gx0 * 2, gy0 * 2), ((gx0 + r.uniform(-8, 8)) * 2, (gy0 - L) * 2)], fill=255, width=3)
    d.ellipse([(gx0 - 4) * 2, (gy0 - L - 10) * 2, (gx0 + 4) * 2, (gy0 - L + 8) * 2], fill=255)
mid = np.asarray(gm.resize((W, H), Image.LANCZOS), np.float32) / 255
midcol = np.array([14, 32, 34], np.float32) * (1 - np.clip((v - 0.78) / 0.2, 0, 1) * 0.6)[..., None]
sky = sky * (1 - mid[..., None]) + midcol * mid[..., None]
fgm = Image.new("L", (W * 2, H * 2), 0); d = ImageDraw.Draw(fgm)
d.rectangle([0, 2330 * 2, W * 2, H * 2], fill=255)
for _ in range(700):
    gx0 = r.uniform(-30, W + 30); gy0 = r.uniform(2330, 2420)
    edge = min(gx0, W - gx0) / (W / 2)
    L = r.uniform(120, 420) * (1.6 - 0.9 * edge) * r.uniform(0.7, 1.2); bend = r.uniform(-0.5, 0.5); wd = r.uniform(3, 8)
    q = [(gx0 + bend * L * f * f, gy0 - L * f) for f in np.linspace(0, 1, 12)]
    for j in range(11): d.line([(q[j][0] * 2, q[j][1] * 2), (q[j + 1][0] * 2, q[j + 1][1] * 2)], fill=255, width=max(1, int(2 * wd * (1 - j / 11) + 1)))
ga = np.asarray(fgm.resize((W, H), Image.LANCZOS), np.float32) / 255
ground = np.array([3, 8, 10], np.float32) * np.ones_like(v)[..., None]
# periodic ground mist (wraps horizontally so it can drift a full width per loop)
mist = gaussian_filter(r.random((H // 8, W // 8)).astype(np.float32), (3, 10), mode="wrap")
mist = (mist - mist.min()) / np.ptp(mist)
mist = np.asarray(Image.fromarray(mist).resize((W, H), Image.BICUBIC))
mist_band = np.exp(-((v - 0.74) / 0.08) ** 2) * (1 - ga * 0.8)
# fireflies: integer-frequency orbits and blinks
NF = 170
fb = np.stack([r.uniform(-40, W + 40, NF), 1100 + r.random(NF) ** 0.7 * 1250], 1)
depth = r.random(NF) ** 1.5
fA = np.stack([r.uniform(20, 90, NF), r.uniform(15, 60, NF)], 1) * (0.5 + depth[:, None])
fm = np.stack([r.integers(1, 3, NF), r.integers(1, 3, NF)], 1); fph = r.uniform(0, TAU, (NF, 2))
blink = r.integers(2, 6, NF); bph = r.uniform(0, TAU, NF)
size = 2.4 + depth * 8.5
def sprite(img, cx, cy, s, b):
    R = int(s * 8)
    x0, x1 = max(0, int(cx) - R), min(W, int(cx) + R + 1); y0, y1 = max(0, int(cy) - R), min(H, int(cy) + R + 1)
    if x0 >= x1 or y0 >= y1: return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); dd = (xx - cx) ** 2 + (yy - cy) ** 2
    core = np.exp(-dd / (s * s * 0.5)); halo = np.exp(-dd / (s * s * 12)) * 0.35
    img[y0:y1, x0:x1] += (core[..., None] * np.array([255, 246, 190]) + halo[..., None] * np.array([255, 190, 70])) * b
def meadow(t):
    shift = int(round(t / TAU * W)) % W
    m = np.roll(mist, shift, axis=1) * mist_band
    base = sky * (1 - ga[..., None]) + ground * ga[..., None]
    base = base + m[..., None] * np.array([40, 70, 72]) * 0.55
    light = np.zeros((H, W, 3), np.float32)
    for i in range(NF):
        cx = fb[i, 0] + fA[i, 0] * np.sin(fm[i, 0] * t + fph[i, 0]); cy = fb[i, 1] + fA[i, 1] * np.sin(fm[i, 1] * t + fph[i, 1])
        b = np.clip(np.sin(blink[i] * t + bph[i]), 0, 1) ** 3 * (0.7 + 0.6 * depth[i])
        if b > 0.01: sprite(light, cx, cy, size[i], b)
    # fireflies glow on the grass around them
    spill = gaussian_filter(light[..., 0], 40)[..., None] * np.array([1.0, 0.75, 0.3]) * 1.6
    return 255 - (255 - base) * (255 - np.clip(light + spill, 0, 255)) / 255

if __name__ == "__main__":
    which = sys.argv[1:] or ["contour_drift", "firefly_meadow"]
    if "contour_drift" in which: enc("contour_drift", contour)
    if "firefly_meadow" in which: enc("firefly_meadow", meadow, 0.25)
