#!/usr/bin/env python3
import array
import importlib.util
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import f15_costs  # noqa: E402
import f15_unlit_lights_check  # noqa: E402
import metalfx_denoise_fixture_check  # noqa: E402
import pfm  # noqa: E402
import temporal_light_metrics  # noqa: E402

# One column, two rows, stored bottom first: (1, 2, 3) is the bottom pixel and (4, 5, 6) the top one.
PIXELS = bytes.fromhex("0000803f 00000040 00004040 00008040 0000a040 0000c040")
CANONICAL = b"PF\n1 2\n-1.0\n" + PIXELS


class Module(unittest.TestCase):
    def test_rows_come_back_top_first(self):
        width, height, values = pfm.parse(CANONICAL, "a.pfm")
        self.assertEqual((width, height, list(values)), (1, 2, [4.0, 5.0, 6.0, 1.0, 2.0, 3.0]))

    def test_every_other_form_is_refused_by_name(self):
        for label, data in (("truncated", CANONICAL[:-4]), ("padded", CANONICAL + b"\0"), ("scale -2", CANONICAL.replace(b"-1.0", b"-2.0")),
                            ("big-endian", CANONICAL.replace(b"-1.0", b"1.0")), ("grey", CANONICAL.replace(b"PF", b"Pf")),
                            ("zero width", b"PF\n0 2\n-1.0\n")):
            with self.subTest(label), self.assertRaisesRegex(ValueError, "bad.pfm"):
                pfm.parse(data, "bad.pfm")

    def test_a_written_file_reads_back(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "a.pfm"
            pfm.write(path, 1, 2, array.array("f", [4, 5, 6, 1, 2, 3]))
            self.assertEqual(path.read_bytes(), CANONICAL)
            self.assertEqual(list(pfm.read(path)[2]), [4.0, 5.0, 6.0, 1.0, 2.0, 3.0])
            for wrong in (array.array("f", [0, 0, 0]), array.array("d", [0, 0, 0])):
                with self.assertRaises(ValueError):
                    pfm.write(path, 1, 2, wrong)


class Tools(unittest.TestCase):
    def test_the_temporal_metrics_refuse_a_scaled_capture(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "scaled.pfm"
            path.write_bytes(CANONICAL.replace(b"-1.0", b"-2.0"))
            with self.assertRaises(ValueError):
                temporal_light_metrics.read_pfm(path)

    def test_the_byte_comparisons_and_the_pixel_count_refuse_what_the_reader_refuses(self):
        compares = []
        for name, function in (("13b", "compare"), ("19", "byte_compare")):
            spec = importlib.util.spec_from_file_location("keys_" + name, pathlib.Path(__file__).with_name("f16_keys") / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            compares.append(getattr(module, function))
        with tempfile.TemporaryDirectory() as folder:
            good, bad = pathlib.Path(folder) / "good.pfm", pathlib.Path(folder) / "bad.pfm"
            good.write_bytes(CANONICAL)
            for data in (CANONICAL.replace(b"-1.0", b"-2.0"), CANONICAL[:-4]):
                bad.write_bytes(data)
                for call in [lambda: compare(bad, bad) for compare in compares] + [lambda: f15_costs.pfm_luminance_count(bad)]:
                    with self.assertRaisesRegex(ValueError, "bad.pfm"):
                        call()
            self.assertEqual([compare(good, good)["differing_pixels"] for compare in compares], [0, 0])

    def test_the_unlit_lights_patch_reads_the_top_row_first(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "a.pfm"
            path.write_bytes(CANONICAL)
            self.assertEqual(f15_unlit_lights_check.patch(pfm.read(path), 0, 0, radius=0), [(4.0, 5.0, 6.0)])

    def test_the_metalfx_analyzer_identity_covers_the_parser(self):
        self.assertIn("pfm.py", metalfx_denoise_fixture_check.analyzer_identity()["files_sha256"])


if __name__ == "__main__":
    unittest.main()
