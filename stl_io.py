"""Strict, low-memory binary STL inspection, NaN-sentinel filtering, and plate combining."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path
import struct
from typing import Any

import numpy as np


class StlFormatError(RuntimeError):
    """Raised when a binary STL cannot be safely inspected or emitted."""


TRIANGLE_DTYPE = np.dtype(
    [
        ('normal', '<f4', (3,)),
        ('vertices', '<f4', (3, 3)),
        ('attribute', '<u2'),
    ]
)
assert TRIANGLE_DTYPE.itemsize == 50


@dataclass(frozen=True)
class StlStats:
    file_size: int
    triangle_count: int
    finite_triangle_count: int
    discarded_nan_sentinel_triangles: int
    trailing_bytes: int
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    dimensions: tuple[float, float, float]
    bbox_area_xy: float
    projected_triangle_area_sum_xy: float
    sha256: str

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inspect_binary_stl(path: Path, *, chunk_triangles: int = 250_000) -> StlStats:
    """Inspect one binary STL in bounded memory."""
    path = path.resolve()
    file_size = path.stat().st_size
    if file_size < 84:
        raise StlFormatError(f'binary STL is shorter than its 84-byte header: {path}')
    with path.open('rb') as handle:
        header = handle.read(84)
    triangle_count = struct.unpack_from('<I', header, 80)[0]
    if triangle_count <= 0:
        raise StlFormatError(f'binary STL declares no triangles: {path}')
    expected_size = 84 + triangle_count * TRIANGLE_DTYPE.itemsize
    if file_size < expected_size:
        raise StlFormatError(f'binary STL is truncated: expected {expected_size} bytes, found {file_size}: {path}')

    triangles = np.memmap(path, dtype=TRIANGLE_DTYPE, mode='r', offset=84, shape=(triangle_count,))
    minima = np.full(3, np.inf, dtype=np.float64)
    maxima = np.full(3, -np.inf, dtype=np.float64)
    projected_area_sum = 0.0
    discarded_nan_sentinels = 0
    try:
        for start in range(0, triangle_count, chunk_triangles):
            records = triangles[start : start + chunk_triangles]
            vertices = np.asarray(records['vertices'], dtype=np.float64)
            finite_triangles = np.isfinite(vertices).all(axis=(1, 2))
            if not finite_triangles.all():
                sentinel_triangles = (
                    np.isnan(vertices).all(axis=(1, 2))
                    & np.isnan(records['normal']).all(axis=1)
                    & (records['attribute'] == 0)
                )
                invalid = ~finite_triangles & ~sentinel_triangles
                if invalid.any():
                    raise StlFormatError(f'binary STL contains a non-finite non-sentinel facet: {path}')
                discarded_nan_sentinels += int(sentinel_triangles.sum())
                vertices = vertices[finite_triangles]
            if not len(vertices):
                continue
            minima = np.minimum(minima, vertices.min(axis=(0, 1)))
            maxima = np.maximum(maxima, vertices.max(axis=(0, 1)))
            edge_a = vertices[:, 1, :2] - vertices[:, 0, :2]
            edge_b = vertices[:, 2, :2] - vertices[:, 0, :2]
            projected_area_sum += float(np.abs(edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]).sum() * 0.5)
    finally:
        del triangles

    dimensions_array = maxima - minima
    if np.any(dimensions_array <= 0) or not np.isfinite(dimensions_array).all():
        raise StlFormatError(f'binary STL has degenerate bounds: {path}')
    bbox_area = float(dimensions_array[0] * dimensions_array[1])
    return StlStats(
        file_size=file_size,
        triangle_count=triangle_count,
        finite_triangle_count=triangle_count - discarded_nan_sentinels,
        discarded_nan_sentinel_triangles=discarded_nan_sentinels,
        trailing_bytes=file_size - expected_size,
        bounds_min=tuple(float(v) for v in minima),
        bounds_max=tuple(float(v) for v in maxima),
        dimensions=tuple(float(v) for v in dimensions_array),
        bbox_area_xy=bbox_area,
        projected_triangle_area_sum_xy=projected_area_sum,
        sha256=sha256_file(path),
    )


def write_finite_binary_stl(source: Path, destination: Path) -> StlStats:
    """Write a copy omitting only canonical all-NaN sentinel facets (never overwrites)."""
    stats = inspect_binary_stl(source)
    if stats.discarded_nan_sentinel_triangles == 0:
        raise StlFormatError('source STL has no NaN sentinel facets to filter')
    with source.open('rb') as handle:
        header = bytearray(handle.read(84))
    struct.pack_into('<I', header, 80, stats.finite_triangle_count)
    source_triangles = np.memmap(source.resolve(), dtype=TRIANGLE_DTYPE, mode='r', offset=84, shape=(stats.triangle_count,))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f'.{destination.name}.part-{os.getpid()}')
    if temporary.exists() or destination.exists():
        raise StlFormatError(f'refusing to overwrite sanitized STL target: {destination}')
    written = 0
    try:
        with temporary.open('wb') as output:
            output.write(header)
            for start in range(0, stats.triangle_count, 250_000):
                records = source_triangles[start : start + 250_000]
                vertices = records['vertices']
                sentinel = (
                    np.isnan(vertices).all(axis=(1, 2))
                    & np.isnan(records['normal']).all(axis=1)
                    & (records['attribute'] == 0)
                )
                finite_records = records[~sentinel]
                output.write(finite_records.tobytes())
                written += len(finite_records)
            output.flush()
            os.fsync(output.fileno())
        if written != stats.finite_triangle_count:
            raise StlFormatError('sanitized STL triangle count changed during write')
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        del source_triangles
    return inspect_binary_stl(destination)


def read_finite_triangles(path: Path) -> np.ndarray:
    """Return finite triangle coordinates (N, 3, 3) float64 centered in XY with Z_min = 0."""
    stats = inspect_binary_stl(path)
    records = np.memmap(path.resolve(), dtype=TRIANGLE_DTYPE, mode='r', offset=84, shape=(stats.triangle_count,))
    try:
        verts = np.asarray(records['vertices'], dtype=np.float64)
        if stats.discarded_nan_sentinel_triangles:
            finite = np.isfinite(verts).all(axis=(1, 2))
            verts = verts[finite]
    finally:
        del records
    lo = verts.min(axis=(0, 1))
    hi = verts.max(axis=(0, 1))
    center_xy = (lo[:2] + hi[:2]) * 0.5
    shifted = verts.copy()
    shifted[:, :, 0] -= center_xy[0]
    shifted[:, :, 1] -= center_xy[1]
    shifted[:, :, 2] -= lo[2]
    return shifted


def write_binary_stl(path: Path, triangles: np.ndarray, *, header_text: str = 'Atlas Plate') -> str:
    """Write a binary STL atomically (never overwriting an existing file) and return SHA-256."""
    if path.exists():
        raise StlFormatError(f'refusing to overwrite existing output STL: {path}')
    tris = np.asarray(triangles, dtype=np.float64)
    a = tris[:, 1] - tris[:, 0]
    b = tris[:, 2] - tris[:, 0]
    normals = np.cross(a, b)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.where(lens > 1e-12, lens, 1.0))
    records = np.zeros(len(tris), dtype=TRIANGLE_DTYPE)
    records['normal'] = normals.astype('<f4')
    records['vertices'] = tris.astype('<f4')
    header = header_text.encode('ascii', errors='ignore')[:80].ljust(80, b'\0')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.part-{os.getpid()}')
    try:
        with tmp.open('wb') as fh:
            fh.write(header)
            fh.write(struct.pack('<I', len(records)))
            records.tofile(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def write_combined_plate_stl(
    placements: list[dict[str, Any]],
    destination: Path,
) -> dict[str, Any]:
    """Emit one combined printable binary STL from validated plate placements."""
    chunks: list[np.ndarray] = []
    for entry in placements:
        src = Path(entry['_source_path'])
        tris = read_finite_triangles(src)
        rz = float(entry['transform']['rotation']['z'])
        c, s = math.cos(rz), math.sin(rz)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rotated = tris @ rot.T
        px = float(entry['transform']['position']['x'])
        py = float(entry['transform']['position']['y'])
        rotated[:, :, 0] += px
        rotated[:, :, 1] += py
        chunks.append(rotated)
    combined = np.concatenate(chunks, axis=0)
    digest = write_binary_stl(destination, combined, header_text='Atlas Plate combined build plate')
    return {
        'path': str(destination),
        'sha256': digest,
        'triangle_count': int(len(combined)),
        'bounds_min': [round(float(v), 4) for v in combined.min(axis=(0, 1))],
        'bounds_max': [round(float(v), 4) for v in combined.max(axis=(0, 1))],
    }
