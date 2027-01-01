"""Synthetic unit tests for Atlas Plate (zero customer assets)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

import atlas_plate as cli
from plate_nest import PlatePackingError, pack_parts
from stl_io import TRIANGLE_DTYPE, inspect_binary_stl, write_binary_stl, write_finite_binary_stl


class AtlasPlateTests(unittest.TestCase):
    def test_pack_six_synthetic_parts_and_emit_verified_stl(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parts = cli.build_demo_parts(root / 'parts')
            out = root / 'plates'
            res = pack_parts(parts, out_dir=out, emit_stl=True)
            self.assertEqual(res['status'], 'packed_and_verified')
            self.assertEqual(res['part_count'], 6)
            self.assertEqual(res['plate_count'], 1)
            plate = res['plates'][0]
            self.assertTrue(plate['validation']['verified'])
            self.assertGreaterEqual(plate['validation']['min_pairwise_clearance_mm'], 1.5 - 1e-3)
            stl_path = Path(plate['combined_stl']['path'])
            self.assertTrue(stl_path.is_file())
            stats = inspect_binary_stl(stl_path)
            self.assertEqual(stats.sha256, plate['combined_stl']['sha256'])

    def test_multi_plate_overflow_splits_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parts = []
            for i in range(5):
                p = root / f'big_{i}.stl'
                write_binary_stl(p, cli._box_triangles(55.0, 55.0, 20.0))
                parts.append(p)
            # 120x120 plate with 2 mm margin -> 116x116 usable -> at most 4x 55mm parts won't fit with 2mm clearance -> needs >= 2 plates
            res = pack_parts(parts, plate_width_mm=120.0, plate_depth_mm=120.0, margin_mm=2.0, clearance_mm=2.0)
            self.assertGreaterEqual(res['plate_count'], 2)
            self.assertEqual(sum(len(p['parts']) for p in res['plates']), 5)
            for plate in res['plates']:
                self.assertTrue(plate['validation']['verified'])

    def test_oversized_part_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'huge.stl'
            write_binary_stl(p, cli._box_triangles(300.0, 40.0, 20.0))
            with self.assertRaises(PlatePackingError):
                pack_parts([p], plate_width_mm=200.0, plate_depth_mm=120.0)

    def test_nan_sentinel_filter(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good = root / 'good.stl'
            write_binary_stl(good, cli._box_triangles(10.0, 10.0, 10.0))
            # Append 2 canonical all-NaN sentinel facets
            raw = bytearray(good.read_bytes())
            (n,) = struct.unpack_from('<I', raw, 80)
            struct.pack_into('<I', raw, 80, n + 2)
            sent = np.zeros(2, dtype=TRIANGLE_DTYPE)
            sent['normal'] = np.nan
            sent['vertices'] = np.nan
            sent['attribute'] = 0
            dirty = root / 'with_nan.stl'
            dirty.write_bytes(bytes(raw) + sent.tobytes())
            st = inspect_binary_stl(dirty)
            self.assertEqual(st.discarded_nan_sentinel_triangles, 2)
            clean = root / 'clean.stl'
            cleaned_st = write_finite_binary_stl(dirty, clean)
            self.assertEqual(cleaned_st.discarded_nan_sentinel_triangles, 0)
            self.assertEqual(cleaned_st.triangle_count, n)

    def test_cli_demo_json(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(['--demo', '--json'])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed['status'], 'packed_and_verified')
        self.assertEqual(parsed['part_count'], 6)


if __name__ == '__main__':
    unittest.main()
