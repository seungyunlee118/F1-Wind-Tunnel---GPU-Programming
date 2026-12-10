# Assets

## Aston Martin F1 AMR23 2023 (3D model)

- Author: Redgrund — https://sketchfab.com/redgrund
- Source: https://sketchfab.com/3d-models/aston-martin-f1-amr23-2023-f6ba825a43b146a9b669934a4e1fd529
- License: CC BY 4.0 — http://creativecommons.org/licenses/by/4.0/
- File: `aston_martin_f1_amr23_2023.glb` (not committed, 54 MB; download it from the source link)

Derived files made with `tools/make_side_mask.py` (geometry only, no textures):

- `amr23_side_400.pgm` — 2D side mask, centre slab |x| <= 0.2, car length 400 cells
- `amr23_side_400_preview.png` — the same mask as a picture

The pictures in `docs/` are captures of the program with the textured model in it; in some of them the
DRS flap, separated from the mesh by `src/moving_parts.cpp`, is turned open.
