"""Generate fundus-like synthetic sample images (no real patient data).

A clean synthetic fundus: dark-red circular field, bright optic disc,
branching vessel-like curves, a darker macula, slight noise. Degraded
variants: blurred, darkened, low contrast.
"""
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent.parent / "samples"
SIZE = 512
CX, CY, R = SIZE // 2, SIZE // 2, 235


def make_clean(seed=7):
    rng = random.Random(seed)
    arr = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    dist = np.sqrt((xx - CX) ** 2 + (yy - CY) ** 2)
    inside = dist <= R
    # radial falloff: brighter centre, darker rim
    fall = np.clip(1.0 - (dist / R) ** 2 * 0.45, 0.0, 1.0)
    base = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    base[..., 0] = 150 * fall  # red
    base[..., 1] = 62 * fall   # green
    base[..., 2] = 42 * fall   # blue
    arr[inside] = base[inside]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # optic disc: bright ellipse, right of centre
    d.ellipse([CX + 95, CY - 42, CX + 155, CY + 42], fill=(235, 205, 150))
    d.ellipse([CX + 112, CY - 18, CX + 138, CY + 18], fill=(250, 225, 175))
    # macula: darker spot, left of centre
    d.ellipse([CX - 165, CY - 22, CX - 115, CY + 22], fill=(90, 32, 22))
    # vessels: branching dark curves out of the disc
    for _ in range(9):
        ang = rng.uniform(-1.1, 1.1) + rng.choice([0, math.pi])
        x, y = CX + 125, CY
        w = rng.randint(5, 8)
        pts = [(x, y)]
        for _step in range(26):
            ang += rng.uniform(-0.35, 0.35)
            step = rng.uniform(8, 16)
            x += math.cos(ang) * step
            y += math.sin(ang) * step
            if math.hypot(x - CX, y - CY) > R - 8:
                break
            pts.append((x, y))
            w = max(1, w - 0.18)
        d.line(pts, fill=(110, 18, 12), width=max(1, int(w)), joint="curve")
    # slight sensor noise
    noise = np.random.default_rng(seed).normal(0, 4, (SIZE, SIZE, 3))
    out = np.clip(np.asarray(img, dtype=np.float32) + noise, 0, 255)
    out[~inside] = 0
    return Image.fromarray(out.astype(np.uint8))


clean = make_clean()
clean.save(OUT / "good.png")
clean.filter(ImageFilter.GaussianBlur(radius=7)).save(OUT / "blurry.png")
clean.point(lambda p: int(p * 0.35)).save(OUT / "dark.png")
grey = Image.new("RGB", clean.size, (110, 60, 45))
Image.blend(clean, grey, 0.65).save(OUT / "low_contrast.png")
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
