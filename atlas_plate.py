#!/usr/bin/env python3
"""Atlas Plate — CLI for layered 3D-print build-plate nesting and exact clearance verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from plate_nest import (
    DEFAULT_CLEARANCE_MM,
    DEFAULT_LAYER_COUNT,
    DEFAULT_MARGIN_MM,
    DEFAULT_PLATE_DEPTH_MM,
    DEFAULT_PLATE_HEIGHT_MM,
    DEFAULT_PLATE_WIDTH_MM,
    DEFAULT_RESOLUTION_MM,
    pack_parts,
)
from stl_io import write_binary_stl


def _box_triangles(wx: float, wy: float, wz: float, ox: float = 0.0, oy: float = 0.0, oz: float = 0.0) -> np.ndarray:
    x0, x1 = ox - wx / 2, ox + wx / 2
    y0, y1 = oy - wy / 2, oy + wy / 2
    z0, z1 = oz, oz + wz
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return v[f]


def build_demo_parts(root: Path) -> list[Path]:
    """Generate 6 synthetic multi-size 3D-print parts (including overhanging T-parts)."""
    specs = [
        ('part_01_base.stl', _box_triangles(42.0, 28.0, 18.0)),
        ('part_02_tall_t.stl', np.concatenate([_box_triangles(14.0, 14.0, 30.0), _box_triangles(38.0, 16.0, 10.0, oz=30.0)])),
        ('part_03_tall_t.stl', np.concatenate([_box_triangles(14.0, 14.0, 30.0), _box_triangles(38.0, 16.0, 10.0, oz=30.0)])),
        ('part_04_block.stl', _box_triangles(32.0, 24.0, 22.0)),
        ('part_05_small.stl', _box_triangles(18.0, 18.0, 15.0)),
        ('part_06_bar.stl', _box_triangles(48.0, 12.0, 12.0)),
    ]
    paths: list[Path] = []
    for name, tris in specs:
        p = root / name
        write_binary_stl(p, tris)
        paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Atlas Plate — layered 3D-print build-plate nester')
    parser.add_argument('inputs', nargs='*', type=Path, help='Input binary STL files or directory')
    parser.add_argument('--width', type=float, default=DEFAULT_PLATE_WIDTH_MM)
    parser.add_argument('--depth', type=float, default=DEFAULT_PLATE_DEPTH_MM)
    parser.add_argument('--height', type=float, default=DEFAULT_PLATE_HEIGHT_MM)
    parser.add_argument('--margin', type=float, default=DEFAULT_MARGIN_MM)
    parser.add_argument('--clearance', type=float, default=DEFAULT_CLEARANCE_MM)
    parser.add_argument('--resolution', type=float, default=DEFAULT_RESOLUTION_MM)
    parser.add_argument('--layers', type=int, default=DEFAULT_LAYER_COUNT)
    parser.add_argument('--angle-step', type=float, default=30.0)
    parser.add_argument('--out', type=Path, help='Directory for combined plate STLs and manifest JSONs')
    parser.add_argument('--emit-stl', action='store_true', help='Also emit combined binary plate STL(s) into --out')
    parser.add_argument('--demo', action='store_true', help='Run on 6 synthetic parts')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix='atlas_plate_demo_') as td:
        if args.demo:
            stl_paths = build_demo_parts(Path(td) / 'parts')
            out_dir = args.out if args.out else Path(td) / 'out'
            emit = True if args.demo else args.emit_stl
        else:
            stl_paths = []
            for p in args.inputs:
                if p.is_dir():
                    stl_paths.extend(sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == '.stl'))
                elif p.is_file():
                    stl_paths.append(p)
            out_dir = args.out
            emit = args.emit_stl

        result = pack_parts(
            stl_paths,
            plate_width_mm=args.width,
            plate_depth_mm=args.depth,
            plate_height_mm=args.height,
            margin_mm=args.margin,
            clearance_mm=args.clearance,
            resolution_mm=args.resolution,
            layer_count=args.layers,
            angle_step_deg=args.angle_step,
            out_dir=out_dir,
            emit_stl=emit,
        )
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            for plate in result['plates']:
                (args.out / f"{plate['plate_id']}.manifest.json").write_text(
                    json.dumps(plate, indent=2, sort_keys=True) + '\n', encoding='utf-8'
                )
            (args.out / 'plate_set.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
