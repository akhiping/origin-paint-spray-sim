# Paint spray on a wall mesh. Warp for the sim kernels, USD for the scene.
# Akhila Pingali — Origin Robotics Simulation Apprentice

import numpy as np
import warp as wp
import os
import math
from pathlib import Path

# USD imports
from pxr import Usd, UsdGeom, Gf, Sdf, Vt, UsdShade

# config
WALL_WIDTH       = 4.0    # meters
WALL_HEIGHT      = 3.0    # meters
WALL_DEPTH       = 0.1    # meters (thin cuboid)
WALL_Z           = 0.0    # wall front face at z=0

NOZZLE_DIST      = 1.0    # distance of nozzle from wall (z)
NOZZLE_START_X   = -1.8   # nozzle start x position
NOZZLE_END_X     =  1.8   # nozzle end x position
NOZZLE_Y         = 1.5    # nozzle height (mid-wall)

SPRAY_HALF_ANGLE = 30.0   # degrees, half-angle of cone
SPRAY_DENSITY    = 1024   # rays per frame (32x32)
SPRAY_RANGE      = 2.5    # max spray reach in meters

COVERAGE_RES_X   = 128    # paint texture resolution
COVERAGE_RES_Y   = 128

NUM_FRAMES       = 200    # total simulation frames
SAVE_FRAMES      = [0, 60, 130, 199]  # frames to save USD snapshots

OUTPUT_DIR       = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

wp.init()

@wp.kernel
def spray_kernel(
    nozzle_pos:    wp.vec3,
    half_angle:    float,
    spray_density: int,
    wall_x_min:    float,
    wall_x_max:    float,
    wall_y_min:    float,
    wall_y_max:    float,
    wall_z:        float,
    spray_range:   float,
    coverage:      wp.array(dtype=float, ndim=2),
    tex_w:         int,
    tex_h:         int,
    paint_amount:  float,
):
    # one thread = one ray from nozzle. 2D cone pattern; hits update coverage tex
    tid = wp.tid()
    N = spray_density

    # tid -> 2D grid for cone
    side = int(wp.sqrt(float(N)))
    ix = tid % side
    iy = tid // side

    tx = float(ix) / float(side - 1)  # [0,1]
    ty = float(iy) / float(side - 1)
    ax = (tx - 0.5) * 2.0 * half_angle
    ay = (ty - 0.5) * 2.0 * half_angle

    ax_rad = ax * 3.14159265 / 180.0
    ay_rad = ay * 3.14159265 / 180.0

    # ray dir: cone in X,Y, pointing -Z
    dir_x = wp.sin(ax_rad)
    dir_y = wp.sin(ay_rad)
    dir_z = -1.0
    dir = wp.normalize(wp.vec3(dir_x, dir_y, dir_z))

    if wp.abs(dir[2]) < 1e-6:
        return

    t_hit = (wall_z - nozzle_pos[2]) / dir[2]
    if t_hit < 0.0 or t_hit > spray_range:
        return

    hit_x = nozzle_pos[0] + t_hit * dir[0]
    hit_y = nozzle_pos[1] + t_hit * dir[1]

    if hit_x < wall_x_min or hit_x > wall_x_max:
        return
    if hit_y < wall_y_min or hit_y > wall_y_max:
        return

    u = (hit_x - wall_x_min) / (wall_x_max - wall_x_min)
    v = (hit_y - wall_y_min) / (wall_y_max - wall_y_min)

    px = int(u * float(tex_w - 1))
    py = int(v * float(tex_h - 1))

    # falloff from center (triangular)
    r = wp.sqrt(ax * ax + ay * ay) / half_angle
    weight = wp.max(1.0 - r, 0.0)

    wp.atomic_add(coverage, py, px, paint_amount * weight)


def create_wall_mesh(stage: Usd.Stage, path: str) -> UsdGeom.Mesh:
    """cuboid wall in USD"""
    mesh = UsdGeom.Mesh.Define(stage, path)

    hw = WALL_WIDTH / 2
    hh = WALL_HEIGHT / 2
    hd = WALL_DEPTH / 2

    points = [
        (-hw, -hh, -hd), ( hw, -hh, -hd), ( hw,  hh, -hd), (-hw,  hh, -hd),  # front face
        (-hw, -hh,  hd), ( hw, -hh,  hd), ( hw,  hh,  hd), (-hw,  hh,  hd),
    ]
    face_counts = [4, 4, 4, 4, 4, 4]
    face_indices = [
        0, 1, 2, 3,   # front
        5, 4, 7, 6,   # back
        4, 0, 3, 7,   # left
        1, 5, 6, 2,   # right
        3, 2, 6, 7,   # top
        4, 5, 1, 0,   # bottom
    ]
    st_coords = [
        (0,0),(1,0),(1,1),(0,1),
        (0,0),(1,0),(1,1),(0,1),
        (0,0),(1,0),(1,1),(0,1),
        (0,0),(1,0),(1,1),(0,1),
        (0,0),(1,0),(1,1),(0,1),
        (0,0),(1,0),(1,1),(0,1),
    ]

    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(face_counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(face_indices))

    primvarsAPI = UsdGeom.PrimvarsAPI(mesh)
    st = primvarsAPI.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                   UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(*uv) for uv in st_coords]))

    mesh.GetDoubleSidedAttr().Set(True)
    return mesh


def coverage_to_rgba(coverage: np.ndarray) -> np.ndarray:
    """coverage [0,1] float -> RGBA uint8. white wall, blue where painted"""
    coverage_clipped = np.clip(coverage, 0.0, 1.0)
    r = np.uint8((1.0 - coverage_clipped) * 255)
    g = np.uint8((1.0 - coverage_clipped * 0.8) * 255)
    b = np.uint8(255 * np.ones_like(coverage_clipped))
    a = np.uint8(255 * np.ones_like(coverage_clipped))
    return np.stack([r, g, b, a], axis=-1)


def save_texture_png(coverage: np.ndarray, path: str):
    """write coverage as PNG, stdlib+numpy only"""
    import struct, zlib

    rgba = coverage_to_rgba(coverage)
    h, w = rgba.shape[:2]

    def write_png(filename, img_rgba):
        def pack_chunk(chunk_type, data):
            c = chunk_type + data
            return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)

        raw_rows = b''
        for row in img_rgba:
            raw_rows += b'\x00' + row.tobytes()

        compressed = zlib.compress(raw_rows, 9)
        ihdr_data = struct.pack('>II', w, h) + bytes([8, 6, 0, 0, 0])

        png = b'\x89PNG\r\n\x1a\n'
        png += pack_chunk(b'IHDR', ihdr_data)
        png += pack_chunk(b'IDAT', compressed)
        png += pack_chunk(b'IEND', b'')

        with open(filename, 'wb') as f:
            f.write(png)

    write_png(path, rgba)


def save_stage_snapshot(coverage_np: np.ndarray, nozzle_pos_np, frame: int):
    """write one USD stage + texture for this frame"""
    stage_path = str(OUTPUT_DIR / f"frame_{frame:04d}.usda")
    stage = Usd.Stage.CreateNew(stage_path)

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    stage.SetMetadata("metersPerUnit", 1.0)

    root = UsdGeom.Xform.Define(stage, "/World")
    wall_mesh = create_wall_mesh(stage, "/World/Wall")
    tex_path = str(OUTPUT_DIR / f"paint_coverage_{frame:04d}.png")
    save_texture_png(coverage_np, tex_path)
    mat = UsdShade.Material.Define(stage, "/World/WallMaterial")
    pbr = UsdShade.Shader.Define(stage, "/World/WallMaterial/PBRShader")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)

    tex_shader = UsdShade.Shader.Define(stage, "/World/WallMaterial/DiffuseTexture")
    tex_shader.CreateIdAttr("UsdUVTexture")
    tex_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.basename(tex_path))
    tex_shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tex_shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")

    tex_out = tex_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_out)
    surf_out = pbr.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf_out)
    UsdShade.MaterialBindingAPI(wall_mesh).Bind(mat)

    nozzle_sphere = UsdGeom.Sphere.Define(stage, "/World/Nozzle")
    nozzle_sphere.GetRadiusAttr().Set(0.05)
    xf = UsdGeom.XformCommonAPI(nozzle_sphere)
    xf.SetTranslate(Gf.Vec3d(float(nozzle_pos_np[0]),
                              float(nozzle_pos_np[1]),
                              float(nozzle_pos_np[2])))

    coverage_pct = float(np.mean(coverage_np > 0.01)) * 100.0
    stage.GetRootLayer().customLayerData = {
        "frame": frame,
        "coverage_percent": coverage_pct,
        "nozzle_x": float(nozzle_pos_np[0]),
        "nozzle_y": float(nozzle_pos_np[1]),
        "nozzle_z": float(nozzle_pos_np[2]),
    }

    stage.Save()
    return stage_path, coverage_pct


def run_simulation():
    print("=" * 60)
    print("  Origin Paint Spray Simulation")
    print("  Using NVIDIA Warp + OpenUSD")
    print("=" * 60)

    coverage_wp = wp.zeros((COVERAGE_RES_Y, COVERAGE_RES_X), dtype=float)

    wall_x_min = -WALL_WIDTH / 2
    wall_x_max =  WALL_WIDTH / 2
    wall_y_min = -WALL_HEIGHT / 2
    wall_y_max =  WALL_HEIGHT / 2

    paint_per_ray = 0.5

    saved_stages = []

    for frame in range(NUM_FRAMES):
        # boustrophedon: 10 horizontal passes
        num_passes = 10
        frames_per_pass = NUM_FRAMES // num_passes
        pass_idx = frame // frames_per_pass
        frame_in_pass = frame % frames_per_pass

        t = frame_in_pass / max(frames_per_pass - 1, 1)
        if pass_idx % 2 == 0:
            nozzle_x = NOZZLE_START_X + t * (NOZZLE_END_X - NOZZLE_START_X)
        else:
            nozzle_x = NOZZLE_END_X - t * (NOZZLE_END_X - NOZZLE_START_X)

        y_positions = [1.3, 1.0, 0.7, 0.3, 0.0, -0.3, -0.7, -1.0, -1.3, -1.3]
        nozzle_y = y_positions[min(pass_idx, len(y_positions) - 1)]

        nozzle_pos = wp.vec3(nozzle_x, nozzle_y, NOZZLE_DIST)
        nozzle_np  = np.array([nozzle_x, nozzle_y, NOZZLE_DIST])

        wp.launch(
            kernel=spray_kernel,
            dim=SPRAY_DENSITY,
            inputs=[
                nozzle_pos,
                float(SPRAY_HALF_ANGLE),
                SPRAY_DENSITY,
                float(wall_x_min),
                float(wall_x_max),
                float(wall_y_min),
                float(wall_y_max),
                float(WALL_Z),
                float(SPRAY_RANGE),
                coverage_wp,
                COVERAGE_RES_X,
                COVERAGE_RES_Y,
                float(paint_per_ray),
            ],
        )

        coverage_np = coverage_wp.numpy()
        if frame in SAVE_FRAMES:
            stage_path, cov_pct = save_stage_snapshot(coverage_np, nozzle_np, frame)
            saved_stages.append((frame, stage_path, cov_pct))
            print(f"  Frame {frame:3d} | nozzle=({nozzle_x:+.2f},{nozzle_y:+.2f}) | coverage={cov_pct:.1f}% | saved -> {stage_path}")
        else:
            cov_pct = float(np.mean(coverage_np > 0.01)) * 100.0
            print(f"  Frame {frame:3d} | nozzle=({nozzle_x:+.2f},{nozzle_y:+.2f}) | coverage={cov_pct:.1f}%")

    print("\n" + "=" * 60)
    print("  Simulation complete.")
    print(f"  Saved {len(saved_stages)} USD stage snapshots:")
    for frame, path, cov in saved_stages:
        print(f"    Frame {frame:3d} -> {path}  [{cov:.1f}% covered]")
    print("=" * 60)

    return saved_stages


if __name__ == "__main__":
    run_simulation()
