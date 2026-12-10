"""Make a 2D obstacle mask of the car for the 2D wind tunnel.

Modes:
  slab       (default) project only the middle strip of the car, |x| <= --half-width.
             Wheels and outer sidepods are left out (in 3D, air goes around them),
             so the nose, floor, ground-effect gap and rear-wing profile survive.
             Enclosed holes are filled, so the mesh does not need to be watertight.
  silhouette full side projection of the whole car (one merged blob).

Output: binary PGM (P5), one byte per cell, 255 = solid, 0 = fluid.
Row 0 is the TOP; the bottom row is ground level (where the tyres touch).
The nose points LEFT, towards the inlet.

Usage:
    uv run --with trimesh --with numpy --with scipy --with pillow \
        tools/make_side_mask.py assets/aston_martin_f1_amr23_2023.glb assets/amr23_side_400.pgm --length 400
"""
import argparse

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out_pgm")
ap.add_argument("--length", type=int, default=400, help="car length in cells")
ap.add_argument("--mode", choices=["slab", "silhouette"], default="slab")
ap.add_argument("--half-width", type=float, default=0.2, help="slab half-width (model units)")
args = ap.parse_args()

mesh = trimesh.load(args.model, force="scene").to_geometry()
V, F = mesh.vertices, mesh.faces      # glTF: x = width, y = up, z = forward (nose at +z)
zmin, zmax = V[:, 2].min(), V[:, 2].max()
ymin, ymax = V[:, 1].min(), V[:, 1].max()
cpu = args.length / (zmax - zmin)     # cells per model unit
W, H = args.length, int(np.ceil((ymax - ymin) * cpu))
SS = 4                                # supersampling factor

img = Image.new("L", (W * SS, H * SS), 0)
draw = ImageDraw.Draw(img)

def fill(p):                          # project polygon onto (z, y), nose on the left
    draw.polygon(list(zip((zmax - p[:, 2]) * cpu * SS, (ymax - p[:, 1]) * cpu * SS)), fill=255)

def clip_slab(poly, w):               # Sutherland-Hodgman against -w <= x <= w
    for sign in (1.0, -1.0):
        out, n = [], len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            ina, inb = sign * a[0] <= w, sign * b[0] <= w
            if ina:
                out.append(a)
            if ina != inb:
                out.append(a + (w - sign * a[0]) / (sign * (b[0] - a[0])) * (b - a))
        poly = out
        if not poly:
            break
    return np.array(poly)

tri = V[F]
if args.mode == "silhouette":
    for t in tri:
        fill(t)
else:
    w = args.half_width
    xs = tri[:, :, 0]
    inside = (np.abs(xs) <= w).all(axis=1)
    crossing = ~inside & (xs.min(axis=1) <= w) & (xs.max(axis=1) >= -w)
    for t in tri[inside]:
        fill(t)
    for t in tri[crossing]:
        p = clip_slab(list(t), w)
        if len(p) >= 3:
            fill(p)

fine = ndimage.binary_fill_holes(np.asarray(img) > 0)
cov = fine.reshape(H, SS, W, SS).mean(axis=(1, 3))
mask = (cov >= 0.25).astype(np.uint8) * 255   # solid if >= 1/4 of the cell is covered

with open(args.out_pgm, "wb") as f:
    f.write(f"P5\n{W} {H}\n255\n".encode())
    f.write(mask.tobytes())
Image.fromarray(mask).save(args.out_pgm.rsplit(".", 1)[0] + "_preview.png")

rows = np.where(mask.any(axis=1))[0]
print(f"{args.out_pgm}: {W} x {H} cells ({args.mode}), solid fraction {mask.mean() / 255:.3f}, "
      f"1 cell = {1000 / cpu:.1f} mm model units, lowest solid row {rows.max()} of {H - 1}")
