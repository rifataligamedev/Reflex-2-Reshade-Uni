#!/usr/bin/env python3
"""Convert FrameWarp one-shot D3D12 raw dumps into PNGs (Python standard library only)."""
import argparse
import math
import pathlib
import struct
import sys
import zlib

# DXGI_FORMAT numeric values emitted by FrameWarp.
R32G32B32A32_FLOAT, R16G16B16A16_FLOAT = 2, 10
R16G16B16A16_UNORM, R10G10B10A2_UNORM = 11, 24
R8G8B8A8_UNORM, R32_FLOAT, R16_UNORM, B8G8R8A8_UNORM = 28, 41, 56, 87


def png_chunk(kind, data):
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xffffffff)


def write_png(path, width, height, channels, pixels):
    stride = width * channels
    if channels not in (1, 3, 4) or len(pixels) != stride * height:
        raise ValueError("invalid PNG pixel buffer")
    rows = b"".join(b"\0" + pixels[y * stride:(y + 1) * stride] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0 if channels == 1 else (6 if channels == 4 else 2), 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) +
                     png_chunk(b"IDAT", zlib.compress(rows, 6)) + png_chunk(b"IEND", b""))


def raw_file(folder, name, width, height, row_bytes, bpp):
    expected_row = width * bpp
    if row_bytes != expected_row:
        raise ValueError(f"{name}: row_bytes={row_bytes}, expected {expected_row}")
    data = (folder / name).read_bytes()
    if len(data) != row_bytes * height:
        raise ValueError(f"{name}: unexpected file size")
    return data


def tone(value):
    if not math.isfinite(value) or value <= 0:
        return 0
    # Approximate Reinhard display mapping for linear FP16; not color-managed HDR.
    mapped = value / (1.0 + value)
    return max(0, min(255, int((mapped ** (1.0 / 2.2)) * 255 + 0.5)))


def colour_rgb(data, width, height, fmt):
    count = width * height
    out = bytearray(count * 3)
    if fmt in (R8G8B8A8_UNORM, B8G8R8A8_UNORM):
        bgra = fmt == B8G8R8A8_UNORM
        for i in range(count):
            j, k = i * 4, i * 3
            out[k:k + 3] = (data[j + 2], data[j + 1], data[j]) if bgra else data[j:j + 3]
    elif fmt == R10G10B10A2_UNORM:
        for i, (v,) in enumerate(struct.iter_unpack("<I", data)):
            j = i * 3
            out[j] = ((v & 1023) * 255 + 511) // 1023
            out[j + 1] = (((v >> 10) & 1023) * 255 + 511) // 1023
            out[j + 2] = (((v >> 20) & 1023) * 255 + 511) // 1023
    elif fmt in (R32G32B32A32_FLOAT, R16G16B16A16_FLOAT):
        code = "<4f" if fmt == R32G32B32A32_FLOAT else "<4e"
        for i, rgba in enumerate(struct.iter_unpack(code, data)):
            j = i * 3
            out[j:j + 3] = bytes((tone(rgba[0]), tone(rgba[1]), tone(rgba[2])))
    elif fmt == R16G16B16A16_UNORM:
        for i, rgba in enumerate(struct.iter_unpack("<4H", data)):
            j = i * 3
            out[j:j + 3] = bytes(((rgba[0] * 255 + 32767) // 65535,
                                  (rgba[1] * 255 + 32767) // 65535,
                                  (rgba[2] * 255 + 32767) // 65535))
    else:
        raise ValueError(f"unsupported colour DXGI_FORMAT {fmt}")
    return bytes(out)


def colour_rgba(data, width, height, fmt):
    count = width * height
    out = bytearray(count * 4)
    if fmt in (R8G8B8A8_UNORM, B8G8R8A8_UNORM):
        bgra = fmt == B8G8R8A8_UNORM
        for i in range(count):
            j = i * 4
            out[j:j + 3] = (data[j + 2], data[j + 1], data[j]) if bgra else data[j:j + 3]
            out[j + 3] = data[j + 3]
    elif fmt in (R32G32B32A32_FLOAT, R16G16B16A16_FLOAT):
        code = "<4f" if fmt == R32G32B32A32_FLOAT else "<4e"
        for i, rgba in enumerate(struct.iter_unpack(code, data)):
            j = i * 4
            out[j:j + 4] = bytes((tone(rgba[0]), tone(rgba[1]), tone(rgba[2]),
                                  max(0, min(255, int(max(0.0, min(1.0, rgba[3])) * 255 + 0.5)))))
    elif fmt == R16G16B16A16_UNORM:
        for i, rgba in enumerate(struct.iter_unpack("<4H", data)):
            j = i * 4
            out[j:j + 4] = bytes(((rgba[0] * 255 + 32767) // 65535,
                                  (rgba[1] * 255 + 32767) // 65535,
                                  (rgba[2] * 255 + 32767) // 65535,
                                  (rgba[3] * 255 + 32767) // 65535))
    else:
        raise ValueError(f"unsupported UI-layer DXGI_FORMAT {fmt}")
    return bytes(out)


def depth_gray(data, width, height, fmt, inverted):
    if fmt == R32_FLOAT:
        values = [v[0] for v in struct.iter_unpack("<f", data)]
    elif fmt == R16_UNORM:
        values = [v[0] / 65535.0 for v in struct.iter_unpack("<H", data)]
    else:
        raise ValueError(f"unsupported depth DXGI_FORMAT {fmt}")
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return bytes(width * height)
    low, high = min(finite), max(finite)
    span = high - low
    if span <= 1e-20:
        return bytes([128]) * (width * height)
    out = bytearray(width * height)
    for i, value in enumerate(values):
        if math.isfinite(value):
            n = max(0.0, min(1.0, (value - low) / span))
            if inverted:
                n = 1.0 - n
            out[i] = int((1.0 - n) * 255 + 0.5)
    return bytes(out)


def read_meta(path):
    result = {}
    for line in path.read_text(encoding="ascii").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip()] = int(value.strip(), 0)
    return result


def convert(folder):
    meta = read_meta(folder / "framewarp-capture.txt")
    w, h = meta["width"], meta["height"]
    if w <= 0 or h <= 0:
        raise ValueError("invalid capture dimensions")
    colour_bpp = {R8G8B8A8_UNORM: 4, B8G8R8A8_UNORM: 4,
                  R10G10B10A2_UNORM: 4, R16G16B16A16_FLOAT: 8,
                  R16G16B16A16_UNORM: 8, R32G32B32A32_FLOAT: 16}
    depth_bpp = {R32_FLOAT: 4, R16_UNORM: 2}
    ui_bpp = {R8G8B8A8_UNORM: 4, B8G8R8A8_UNORM: 4,
              R16G16B16A16_FLOAT: 8, R16G16B16A16_UNORM: 8,
              R32G32B32A32_FLOAT: 16}

    if meta.get("colour_written", 0):
        fmt = meta["colour_format"]
        if fmt not in colour_bpp:
            print(f"Unsupported colour DXGI_FORMAT {fmt}; raw file left untouched.")
        else:
            data = raw_file(folder, "framewarp-capture-colour.raw", w, h,
                            meta["colour_row_bytes"], colour_bpp[fmt])
            write_png(folder / "framewarp-capture-colour.png", w, h, 3, colour_rgb(data, w, h, fmt))
            print("Wrote framewarp-capture-colour.png")
    else:
        print("Colour data unavailable")

    if meta.get("depth_written", 0):
        fmt = meta["depth_format"]
        if fmt not in depth_bpp:
            print(f"Unsupported depth DXGI_FORMAT {fmt}; raw file left untouched.")
        else:
            data = raw_file(folder, "framewarp-capture-depth.raw", w, h,
                            meta["depth_row_bytes"], depth_bpp[fmt])
            pixels = depth_gray(data, w, h, fmt, bool(meta.get("depth_inverted", 0)))
            write_png(folder / "framewarp-capture-depth.png", w, h, 1, pixels)
            print("Wrote framewarp-capture-depth.png")
    else:
        print("Depth data unavailable")

    if meta.get("ngx_output_included", 0) and meta.get("output_written", 0):
        fmt = meta["output_format"]
        if fmt not in colour_bpp:
            print(f"Unsupported NGX output DXGI_FORMAT {fmt}; raw file left untouched.")
        else:
            data = raw_file(folder, "framewarp-capture-output.raw", w, h,
                            meta["output_row_bytes"], colour_bpp[fmt])
            write_png(folder / "framewarp-capture-output.png", w, h, 3, colour_rgb(data, w, h, fmt))
            print("Wrote framewarp-capture-output.png")
    else:
        print("No accepted NGX output in this dump")
    if meta.get("backbuffer_included", 0) and meta.get("backbuffer_written", 0):
        fmt = meta["backbuffer_format"]
        if fmt not in colour_bpp:
            print(f"Unsupported backbuffer DXGI_FORMAT {fmt}; raw file left untouched.")
        else:
            data = raw_file(folder, "framewarp-capture-backbuffer.raw", w, h,
                            meta["backbuffer_row_bytes"], colour_bpp[fmt])
            write_png(folder / "framewarp-capture-backbuffer.png", w, h, 3, colour_rgb(data, w, h, fmt))
            print("Wrote framewarp-capture-backbuffer.png (final composed image)")
    else:
        print("Final backbuffer capture unavailable")

    if meta.get("ui_layer_included", 0) and meta.get("ui_layer_written", 0):
        fmt = meta["ui_layer_format"]
        if fmt not in ui_bpp:
            print(f"Unsupported UI-layer DXGI_FORMAT {fmt}; raw file left untouched.")
        else:
            data = raw_file(folder, "framewarp-capture-ui.raw", w, h,
                            meta["ui_layer_row_bytes"], ui_bpp[fmt])
            write_png(folder / "framewarp-capture-ui.png", w, h, 4, colour_rgba(data, w, h, fmt))
            print("Wrote framewarp-capture-ui.png (alpha preserved)")
    else:
        print("No isolated UI-layer capture in this dump")

    print(f"{w}x{h}; NGX accepted={bool(meta.get('ngx_accepted', 0))}; predicted camera={bool(meta.get('camera_predicted', 0))}; scene fallback HUD-unverified={bool(meta.get('scene_fallback_unverified', 0))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default=".", help="folder containing framewarp-capture.txt")
    try:
        convert(pathlib.Path(parser.parse_args().directory).resolve())
    except (OSError, KeyError, ValueError, struct.error) as exc:
        print(f"capture dump conversion failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
