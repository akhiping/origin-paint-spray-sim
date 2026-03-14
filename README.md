# Paint spray simulation (Origin assignment)

Akhila Pingali — NVIDIA Warp 1.12, OpenUSD 26.3, Python 3.12

---

Spray nozzle painting a wall. The nozzle moves in a snake pattern (boustrophedon) and shoots rays in a cone; hits get written to a coverage texture. Output is USD stages plus PNGs so you can open them in usdview.

**What’s in here**

- `spray_sim.py` — runs the sim: Warp kernel does the ray casting, then we build USD (wall mesh, material, texture) and save at a few frames
- `visualize.py` — reads the PNGs from output/, makes a 2×2 comparison sheet and per-frame screenshots. No PIL or anything, just numpy + stdlib PNG read/write
- `output/` — where the .usda files and paint_coverage_*.png go
- `screenshots/` — where visualize.py writes the comparison images

**Wall** — 4×3×0.1 m cuboid, UV’d so we can stick the paint texture on. Front face at z=0.

**Spray kernel** — One Warp thread per ray. Rays are laid out in a 2D cone (square grid of angles, ±SPRAY_HALF_ANGLE in X and Y). For each ray we: intersect with the z=0 plane, check it’s inside the wall bounds, get (u,v), apply a simple radial falloff (heavier in the center), then atomic_add into the coverage texture so we don’t get races when multiple rays hit the same pixel.

**Nozzle path** — 10 horizontal sweeps at different heights, alternating left→right / right→left so we don’t waste a pass just moving back. Same idea as CNC or spray robots.

**USD** — For each saved frame we write a .usda with the wall mesh, a sphere for the nozzle position, and a PBR material that uses the paint_coverage_NNNN.png. We also stash frame number and coverage % in customLayerData.

---

**Parameters** (tweak at top of spray_sim.py)

| Param | Value | What it is |
|-------|--------|------------|
| WALL_WIDTH / HEIGHT | 4m, 3m | Wall size |
| NOZZLE_DIST | 1.0 m | How far the nozzle is from the wall |
| SPRAY_HALF_ANGLE | 30° | Cone half-angle |
| SPRAY_DENSITY | 1024 | Rays per frame (32×32) |
| NUM_FRAMES | 200 | Total frames |
| 10 passes | (in code) | Number of horizontal sweeps |

**Rough results**

Frame 0 → ~2.4% coverage, frame 60 → ~37%, 130 → ~74%, 199 → ~91%. Coverage = % of texels with paint > 0.01. The bit we don’t cover is mostly the far corners where the cone never reaches with this path; you’d fix that in practice with extra passes or different wrist angles.

---

**Run it**

```bash
pip install warp-lang usd-core
python3 spray_sim.py
```

Then to build the comparison images:

```bash
python3 visualize.py
```

To look at the result in usdview:

```bash
usdview output/frame_0199.usda
```

(Or frame_0000, frame_0060, frame_0130 to see progression.)

If you don’t have a GPU, Warp will run on CPU.

---

**Misc**

- **Atomics** — Multiple rays can hit the same pixel in one frame, so we use wp.atomic_add. Without it the accumulation would be wrong.
- **Triangular falloff** — Spray is stronger in the center; triangular is the simple version. Gaussian would be more realistic.
- **~91% plateau** — Geometry limit: with this standoff and cone angle we can’t reach the very corners. Real setup would do corner passes or different poses.
