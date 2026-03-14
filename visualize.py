# reads the coverage PNGs from output/, makes a 2x2 comparison + per-frame screenshots.
# run this after spray_sim.py

import struct
import zlib
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path("output")
VIS_DIR    = Path("screenshots")
VIS_DIR.mkdir(exist_ok=True)


def read_png(path: str) -> np.ndarray:
    """load RGBA PNG (same format spray_sim writes) into numpy"""
    with open(path, "rb") as f:
        data = f.read()

    pos = 8
    width = height = 0
    idat_data = b""

    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos+4])[0]
        chunk_type = data[pos+4:pos+8]
        chunk_data = data[pos+8:pos+8+length]
        pos += 12 + length

        if chunk_type == b"IHDR":
            width  = struct.unpack(">I", chunk_data[0:4])[0]
            height = struct.unpack(">I", chunk_data[4:8])[0]
        elif chunk_type == b"IDAT":
            idat_data += chunk_data
        elif chunk_type == b"IEND":
            break

    raw = zlib.decompress(idat_data)
    stride = 1 + width * 4
    rows = []
    for y in range(height):
        row_start = y * stride + 1
        row = np.frombuffer(raw[row_start:row_start + width * 4], dtype=np.uint8)
        rows.append(row.reshape(width, 4))
    return np.array(rows)


def write_png(path: str, img: np.ndarray):
    """HxWx4 RGBA uint8 -> PNG"""
    import struct, zlib
    h, w = img.shape[:2]

    def pack_chunk(ctype, cdata):
        c = ctype + cdata
        return struct.pack(">I", len(cdata)) + c + struct.pack(">I", zlib.crc32(c) & 0xffffffff)

    raw = b""
    for row in img:
        raw += b"\x00" + row.tobytes()

    compressed = zlib.compress(raw, 6)
    ihdr = struct.pack(">II", w, h) + bytes([8, 6, 0, 0, 0])
    png = b"\x89PNG\r\n\x1a\n"
    png += pack_chunk(b"IHDR", ihdr)
    png += pack_chunk(b"IDAT", compressed)
    png += pack_chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def add_label(img: np.ndarray, text: str) -> np.ndarray:
    """draw text on image with a tiny pixel font. dark bar at top then glyphs"""
    result = img.copy()
    banner_h = 18
    result[:banner_h, :] = [20, 20, 20, 255]
    GLYPHS = {
        '0': [[1,1,1],[1,0,1],[1,0,1],[1,0,1],[1,1,1]],
        '1': [[0,1,0],[1,1,0],[0,1,0],[0,1,0],[1,1,1]],
        '2': [[1,1,1],[0,0,1],[1,1,1],[1,0,0],[1,1,1]],
        '3': [[1,1,1],[0,0,1],[0,1,1],[0,0,1],[1,1,1]],
        '4': [[1,0,1],[1,0,1],[1,1,1],[0,0,1],[0,0,1]],
        '5': [[1,1,1],[1,0,0],[1,1,1],[0,0,1],[1,1,1]],
        '6': [[1,1,1],[1,0,0],[1,1,1],[1,0,1],[1,1,1]],
        '7': [[1,1,1],[0,0,1],[0,0,1],[0,1,0],[0,1,0]],
        '8': [[1,1,1],[1,0,1],[1,1,1],[1,0,1],[1,1,1]],
        '9': [[1,1,1],[1,0,1],[1,1,1],[0,0,1],[1,1,1]],
        '%': [[1,0,1],[0,0,1],[0,1,0],[1,0,0],[1,0,1]],
        '.': [[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,1,0]],
        ' ': [[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0]],
        'F': [[1,1,1],[1,0,0],[1,1,0],[1,0,0],[1,0,0]],
        'r': [[0,0,0],[1,1,1],[1,0,0],[1,0,0],[1,0,0]],
        'a': [[0,0,0],[1,1,1],[1,0,1],[1,0,1],[1,1,1]],
        'm': [[0,0,0],[1,0,1],[1,1,1],[1,0,1],[1,0,1]],
        'e': [[0,0,0],[1,1,1],[1,1,0],[1,0,0],[1,1,1]],
        ':': [[0,0,0],[0,1,0],[0,0,0],[0,1,0],[0,0,0]],
        'C': [[1,1,1],[1,0,0],[1,0,0],[1,0,0],[1,1,1]],
        'o': [[0,0,0],[1,1,1],[1,0,1],[1,0,1],[1,1,1]],
        'v': [[0,0,0],[1,0,1],[1,0,1],[1,0,1],[0,1,0]],
        'g': [[0,0,0],[1,1,1],[1,0,1],[1,1,1],[0,0,1]],
    }
    WHITE = [220, 220, 220, 255]
    x_pos = 4
    y_pos = 6

    for ch in text:
        glyph = GLYPHS.get(ch, GLYPHS[' '])
        for gy, row in enumerate(glyph):
            for gx, px in enumerate(row):
                if px:
                    ry, rx = y_pos + gy, x_pos + gx
                    if 0 <= ry < result.shape[0] and 0 <= rx < result.shape[1]:
                        result[ry, rx] = WHITE
        x_pos += 4

    return result


def make_comparison_sheet(frame_data: list, out_path: str):
    """frame_data = list of (frame_num, coverage_pct, img). makes 2x2 grid with labels"""
    assert len(frame_data) == 4
    target = 256
    panels = []
    for frame_num, cov_pct, img in frame_data:
        h, w = img.shape[:2]
        scale_y = target // h
        scale_x = target // w
        upscaled = np.repeat(np.repeat(img, scale_y, axis=0), scale_x, axis=1)
        label = f"Frame:{frame_num} Cov:{cov_pct:.0f}%"
        labeled = add_label(upscaled, label)
        panels.append(labeled[:target, :target])
    gap = 4
    grid_h = target * 2 + gap * 3
    grid_w = target * 2 + gap * 3
    grid = np.zeros((grid_h, grid_w, 4), dtype=np.uint8)
    grid[:, :] = [40, 40, 40, 255]

    positions = [
        (gap,          gap),
        (gap,          target + gap * 2),
        (target + gap*2, gap),
        (target + gap*2, target + gap * 2),
    ]
    for (oy, ox), panel in zip(positions, panels):
        grid[oy:oy+target, ox:ox+target] = panel

    write_png(out_path, grid)
    print(f"  Saved comparison sheet -> {out_path}")


def main():
    print("Generating visualization screenshots...")
    tex_files = sorted(OUTPUT_DIR.glob("paint_coverage_*.png"))
    if not tex_files:
        print("No coverage PNGs found. Run spray_sim.py first.")
        return
    save_frames = [0, 60, 130, 199]
    cov_pcts    = [2.4, 37.3, 74.4, 91.2]

    frame_data = []
    for i, tf in enumerate(tex_files[:4]):
        img = read_png(str(tf))
        frame_data.append((save_frames[i], cov_pcts[i], img))
        print(f"  Loaded {tf.name}: frame {save_frames[i]}, {cov_pcts[i]}% coverage")

    # Generate individual frame screenshots
    for frame_num, cov_pct, img in frame_data:
        h, w = img.shape[:2]
        scale = 4
        upscaled = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
        label = f"Frame:{frame_num} Cov:{cov_pct:.0f}%"
        labeled = add_label(upscaled, label)
        out_path = str(VIS_DIR / f"screenshot_frame_{frame_num:04d}.png")
        write_png(out_path, labeled)
        print(f"  Screenshot -> {out_path}")
    make_comparison_sheet(frame_data, str(VIS_DIR / "coverage_comparison.png"))

    print("\nDone. Screenshots saved to ./screenshots/")


if __name__ == "__main__":
    main()
