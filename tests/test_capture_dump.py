import importlib.util
import contextlib
import io
import pathlib
import struct
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("inspect_capture_dump", ROOT / "tools" / "inspect_capture_dump.py")
INSPECTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSPECTOR)


class CaptureDumpInspectorTests(unittest.TestCase):
    def test_channel_order_and_depth_orientation(self):
        rgba = bytes((255, 0, 0, 255))
        bgra = bytes((0, 0, 255, 255))
        self.assertEqual(INSPECTOR.colour_rgb(rgba, 1, 1, INSPECTOR.R8G8B8A8_UNORM), bytes((255, 0, 0)))
        self.assertEqual(INSPECTOR.colour_rgb(bgra, 1, 1, INSPECTOR.B8G8R8A8_UNORM), bytes((255, 0, 0)))
        depth = struct.pack("<2f", 0.0, 1.0)
        normal = INSPECTOR.depth_gray(depth, 2, 1, INSPECTOR.R32_FLOAT, False)
        inverted = INSPECTOR.depth_gray(depth, 2, 1, INSPECTOR.R32_FLOAT, True)
        self.assertGreater(normal[0], normal[1])
        self.assertLess(inverted[0], inverted[1])

    def test_additional_hdr_formats_and_unknown_format(self):
        rgba32 = struct.pack("<4f", 1.0, 0.5, 0.25, 1.0)
        unorm16 = struct.pack("<4H", 65535, 32768, 0, 65535)
        self.assertEqual(len(INSPECTOR.colour_rgb(rgba32, 1, 1, INSPECTOR.R32G32B32A32_FLOAT)), 3)
        self.assertEqual(len(INSPECTOR.colour_rgb(unorm16, 1, 1, INSPECTOR.R16G16B16A16_UNORM)), 3)
        self.assertEqual(INSPECTOR.colour_rgba(rgba32, 1, 1, INSPECTOR.R32G32B32A32_FLOAT)[3], 255)
        self.assertEqual(INSPECTOR.colour_rgba(unorm16, 1, 1, INSPECTOR.R16G16B16A16_UNORM)[3], 255)

    def test_full_dump_conversion(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = pathlib.Path(temp)
            folder.joinpath("framewarp-capture-colour.raw").write_bytes(bytes((
                255, 0, 0, 255, 0, 255, 0, 255,
                0, 0, 255, 255, 255, 255, 255, 255)))
            folder.joinpath("framewarp-capture-depth.raw").write_bytes(struct.pack("<4f", 0.0, 0.25, 0.75, 1.0))
            fp16 = b"".join(struct.pack("<4e", *pixel) for pixel in (
                (0.0, 0.0, 0.0, 1.0), (0.5, 0.5, 0.5, 1.0),
                (1.0, 1.0, 1.0, 1.0), (2.0, 1.5, 1.0, 1.0)))
            folder.joinpath("framewarp-capture-output.raw").write_bytes(fp16)
            folder.joinpath("framewarp-capture-ui.raw").write_bytes(bytes((255, 0, 0, 128)) * 4)
            folder.joinpath("framewarp-capture-backbuffer.raw").write_bytes(bytes((0, 255, 0, 255)) * 4)
            folder.joinpath("framewarp-capture.txt").write_text(
                "width=2\nheight=2\ncolour_format=28\ncolour_row_bytes=8\n"
                "depth_format=41\ndepth_row_bytes=8\noutput_format=10\noutput_row_bytes=16\n"
                "ngx_output_included=1\nngx_accepted=1\nui_layer_included=1\nui_layer_format=28\nui_layer_row_bytes=8\n"
                "ui_layer_written=1\nbackbuffer_included=1\nbackbuffer_format=28\nbackbuffer_row_bytes=8\n"
                "backbuffer_written=1\nscene_fallback_unverified=1\ndepth_inverted=0\n"
                "camera_predicted=0\ncapture_time_ms=1\ncolour_written=1\n"
                "depth_written=1\noutput_written=1\n", encoding="ascii")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                INSPECTOR.convert(folder)
            self.assertIn("scene fallback HUD-unverified=True", output.getvalue())
            for name in ("framewarp-capture-colour.png", "framewarp-capture-depth.png",
                         "framewarp-capture-output.png", "framewarp-capture-ui.png", "framewarp-capture-backbuffer.png"):
                image = folder / name
                self.assertTrue(image.is_file())
                data = image.read_bytes()
                self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(struct.unpack(">II", data[16:24]), (2, 2))


if __name__ == "__main__":
    unittest.main()
