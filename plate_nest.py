"""Layered 2.5D/3D FFT-correlation build-plate nesting and exact Shapely validation.

Packs arbitrary binary STL meshes onto one or more rectangular build plates with
strict clearance enforcement and Z-slab overhang interlocking. Emits deterministic
`atlas.plate-manifest.v1` manifests compatible with `Atlas3DSS/atlas-plate-triage`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import correlate
from scipy.spatial import ConvexHull, QhullError
import shapely
from shapely import affinity
from shapely.geometry import MultiPoint, Polygon
from shapely.geometry.base import BaseGeometry

from stl_io import StlStats, inspect_binary_stl, read_finite_triangles, write_combined_plate_stl


DEFAULT_PLATE_WIDTH_MM = 218.88
DEFAULT_PLATE_DEPTH_MM = 122.88
DEFAULT_PLATE_HEIGHT_MM = 220.0
DEFAULT_MARGIN_MM = 2.0
DEFAULT_CLEARANCE_MM = 1.5
DEFAULT_RESOLUTION_MM = 1.0
DEFAULT_LAYER_COUNT = 6


class PlatePackingError(RuntimeError):
    """Raised when a part cannot fit or a packed plate fails geometric validation."""


@dataclass(frozen=True)
class PartItem:
    part_id: str
    name: str
    source_path: Path
    stats: StlStats
    height_mm: float
    slab_polygons: tuple[BaseGeometry | None, ...]
    footprint_area_mm2: float


@dataclass(frozen=True)
class RasterOrientation:
    angle_degrees: float
    grid_min_x: float
    grid_min_y: float
    full_mask: np.ndarray
    hard_mask: np.ndarray
    full_bounds: tuple[int, int, int, int]

    @property
    def height(self) -> int:
        return int(self.full_mask.shape[-2])

    @property
    def width(self) -> int:
        return int(self.full_mask.shape[-1])


@dataclass(frozen=True)
class Placement:
    item: PartItem
    orientation: RasterOrientation
    origin_y: int
    origin_x: int
    position_x: float
    position_y: float


@dataclass
class RasterPlate:
    plate_index: int
    layer_count: int
    inner_height: int
    inner_width: int
    padding: int
    full: np.ndarray = field(init=False)
    hard: np.ndarray = field(init=False)
    placements: list[Placement] = field(default_factory=list)
    min_x: int | None = None
    min_y: int | None = None
    max_x: int | None = None
    max_y: int | None = None

    def __post_init__(self) -> None:
        shape = (
            self.layer_count,
            self.inner_height + 2 * self.padding,
            self.inner_width + 2 * self.padding,
        )
        self.full = np.zeros(shape, dtype=np.bool_)
        self.hard = np.zeros(shape, dtype=np.bool_)

    def add(self, placement: Placement) -> None:
        ori = placement.orientation
        ys = slice(placement.origin_y, placement.origin_y + ori.height)
        xs = slice(placement.origin_x, placement.origin_x + ori.width)
        self.full[:, ys, xs] |= ori.full_mask
        self.hard[:, ys, xs] |= ori.hard_mask
        fminx, fminy, fmaxx, fmaxy = ori.full_bounds
        left = placement.origin_x + fminx
        bottom = placement.origin_y + fminy
        right = placement.origin_x + fmaxx
        top = placement.origin_y + fmaxy
        self.min_x = left if self.min_x is None else min(self.min_x, left)
        self.min_y = bottom if self.min_y is None else min(self.min_y, bottom)
        self.max_x = right if self.max_x is None else max(self.max_x, right)
        self.max_y = top if self.max_y is None else max(self.max_y, top)
        self.placements.append(placement)


def _hull_polygon_xy(pts_xy: np.ndarray) -> BaseGeometry | None:
    if len(pts_xy) < 3:
        return None
    try:
        hull = ConvexHull(pts_xy)
        poly = Polygon(pts_xy[hull.vertices])
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly if not poly.is_empty else None
    except QhullError:
        geom = MultiPoint(pts_xy).convex_hull
        return geom if isinstance(geom, Polygon) and not geom.is_empty else None


def build_slab_polygons(
    path: Path,
    *,
    plate_height_mm: float = DEFAULT_PLATE_HEIGHT_MM,
    layer_count: int = DEFAULT_LAYER_COUNT,
) -> tuple[float, tuple[BaseGeometry | None, ...]]:
    """Compute conservative XY convex-hull polygons per Z slab from exact STL triangles."""
    tris = read_finite_triangles(path)
    z_max = float(tris[:, :, 2].max())
    if z_max > plate_height_mm + 1e-6:
        raise PlatePackingError(f'{path.name} height {z_max:.2f} mm exceeds build height {plate_height_mm:.2f} mm')
    tri_zmin = tris[:, :, 2].min(axis=1)
    tri_zmax = tris[:, :, 2].max(axis=1)
    slab_h = plate_height_mm / layer_count
    layers: list[BaseGeometry | None] = []
    for k in range(layer_count):
        z0 = k * slab_h
        z1 = (k + 1) * slab_h
        hit = (tri_zmax >= z0 - 1e-6) & (tri_zmin <= z1 + 1e-6)
        if not np.any(hit):
            layers.append(None)
            continue
        pts = tris[hit][:, :, :2].reshape(-1, 2)
        layers.append(_hull_polygon_xy(pts))
    return z_max, tuple(layers)


def load_part_item(
    path: Path,
    *,
    part_id: str | None = None,
    plate_height_mm: float = DEFAULT_PLATE_HEIGHT_MM,
    layer_count: int = DEFAULT_LAYER_COUNT,
) -> PartItem:
    p = path.resolve()
    stats = inspect_binary_stl(p)
    z_max, slabs = build_slab_polygons(p, plate_height_mm=plate_height_mm, layer_count=layer_count)
    non_empty = [g for g in slabs if g is not None and not g.is_empty]
    if not non_empty:
        raise PlatePackingError(f'Part {p.name} produced empty slab footprints')
    union_area = float(shapely.unary_union(non_empty).area)
    return PartItem(
        part_id=part_id or p.stem,
        name=p.name,
        source_path=p,
        stats=stats,
        height_mm=z_max,
        slab_polygons=slabs,
        footprint_area_mm2=union_area,
    )


class OrientationCache:
    def __init__(self, *, resolution_mm: float, clearance_mm: float, layer_count: int) -> None:
        self.resolution = resolution_mm
        self.clearance = clearance_mm
        self.layer_count = layer_count
        self._cache: dict[tuple[str, float], RasterOrientation] = {}

    def get(self, item: PartItem, angle_degrees: float) -> RasterOrientation:
        angle = round(angle_degrees % 360.0, 6)
        key = (item.stats.sha256, angle)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        rot_full = [None if g is None else affinity.rotate(g, angle, origin=(0.0, 0.0)) for g in item.slab_polygons]
        # Buffer by half clearance + raster safety radius on hard channel so pairwise separation >= clearance
        hard_buf = self.clearance + math.sqrt(2.0) * self.resolution * 0.5 + 1e-6
        full_buf = math.sqrt(2.0) * self.resolution * 0.5 + 1e-6
        rot_hard = [None if g is None else g.buffer(hard_buf, quad_segs=8) for g in rot_full]
        geoms = [g for g in (*rot_full, *rot_hard) if g is not None and not g.is_empty]
        min_x = math.floor(min(g.bounds[0] for g in geoms) / self.resolution) * self.resolution
        min_y = math.floor(min(g.bounds[1] for g in geoms) / self.resolution) * self.resolution
        max_x = math.ceil(max(g.bounds[2] for g in geoms) / self.resolution) * self.resolution
        max_y = math.ceil(max(g.bounds[3] for g in geoms) / self.resolution) * self.resolution
        width = max(1, int(round((max_x - min_x) / self.resolution)))
        height = max(1, int(round((max_y - min_y) / self.resolution)))
        x0 = min_x + (np.arange(width, dtype=np.float64) + 0.5) * self.resolution
        y0 = min_y + (np.arange(height, dtype=np.float64) + 0.5) * self.resolution
        xx, yy = np.meshgrid(x0, y0)
        full_mask = np.zeros((self.layer_count, height, width), dtype=np.bool_)
        hard_mask = np.zeros_like(full_mask)
        for k, g in enumerate(rot_full):
            if g is not None:
                full_mask[k] = shapely.intersects_xy(g.buffer(full_buf, quad_segs=4), xx, yy)
        for k, g in enumerate(rot_hard):
            if g is not None:
                hard_mask[k] = shapely.intersects_xy(g, xx, yy)
        _, rows, cols = np.nonzero(full_mask)
        ori = RasterOrientation(
            angle_degrees=angle,
            grid_min_x=min_x,
            grid_min_y=min_y,
            full_mask=full_mask,
            hard_mask=hard_mask,
            full_bounds=(int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())),
        )
        self._cache[key] = ori
        return ori


def _valid_origin_window(plate: RasterPlate, ori: RasterOrientation, shape: tuple[int, int]) -> tuple[slice, slice] | None:
    rows, cols = shape
    fminx, fminy, fmaxx, fmaxy = ori.full_bounds
    x_start = max(0, plate.padding - fminx)
    y_start = max(0, plate.padding - fminy)
    x_stop = min(cols, plate.padding + plate.inner_width - fmaxx)
    y_stop = min(rows, plate.padding + plate.inner_height - fmaxy)
    if x_start >= x_stop or y_start >= y_stop:
        return None
    return slice(y_start, y_stop), slice(x_start, x_stop)


def _best_placement(
    *,
    plate: RasterPlate,
    item: PartItem,
    orientations: list[RasterOrientation],
    resolution_mm: float,
    usable_width_mm: float,
    usable_depth_mm: float,
) -> Placement | None:
    best: tuple[float, Placement] | None = None
    for ori in orientations:
        if ori.height > plate.full.shape[1] or ori.width > plate.full.shape[2]:
            continue
        shape = (plate.full.shape[1] - ori.height + 1, plate.full.shape[2] - ori.width + 1)
        window = _valid_origin_window(plate, ori, shape)
        if window is None:
            continue
        ys, xs = window
        if not plate.placements:
            oy, ox = ys.start, xs.start
            score = float(ori.full_bounds[2] - ori.full_bounds[0]) + 0.5 * float(ori.full_bounds[3] - ori.full_bounds[1])
        else:
            # Forbidden: new hard mask intersecting existing full mask, OR existing hard mask intersecting new full mask
            c1 = correlate(plate.full.astype(np.float32), ori.hard_mask.astype(np.float32), mode='valid', method='fft')[0]
            c2 = correlate(plate.hard.astype(np.float32), ori.full_mask.astype(np.float32), mode='valid', method='fft')[0]
            blocked = (c1[ys, xs] > 0.5) | (c2[ys, xs] > 0.5)
            free_y, free_x = np.nonzero(~blocked)
            if not len(free_y):
                continue
            cand_y = free_y + ys.start
            cand_x = free_x + xs.start
            fminx, fminy, fmaxx, fmaxy = ori.full_bounds
            new_min_x = np.minimum(plate.min_x, cand_x + fminx)
            new_max_x = np.maximum(plate.max_x, cand_x + fmaxx)
            new_min_y = np.minimum(plate.min_y, cand_y + fminy)
            new_max_y = np.maximum(plate.max_y, cand_y + fmaxy)
            span_x = (new_max_x - new_min_x + 1).astype(np.float64)
            span_y = (new_max_y - new_min_y + 1).astype(np.float64)
            # Minimize bounding-box area + gentle bottom-left tie-break
            scores = span_x * span_y + 0.05 * cand_x + 0.05 * cand_y
            idx = int(np.argmin(scores))
            oy = int(cand_y[idx])
            ox = int(cand_x[idx])
            score = float(scores[idx])

        pos_x = -usable_width_mm * 0.5 + (ox - plate.padding) * resolution_mm - ori.grid_min_x
        pos_y = -usable_depth_mm * 0.5 + (oy - plate.padding) * resolution_mm - ori.grid_min_y
        cand = Placement(item=item, orientation=ori, origin_y=oy, origin_x=ox, position_x=pos_x, position_y=pos_y)
        if best is None or score < best[0]:
            best = (score, cand)
    return best[1] if best is not None else None


def validate_plate_layout(
    placements: list[Placement],
    *,
    plate_width_mm: float,
    plate_depth_mm: float,
    plate_height_mm: float,
    margin_mm: float,
    clearance_mm: float,
) -> dict[str, Any]:
    """Exact Shapely verification of per-slab pairwise clearance and build-plate bounds."""
    half_x = plate_width_mm * 0.5 - margin_mm + 1e-4
    half_y = plate_depth_mm * 0.5 - margin_mm + 1e-4
    placed_slabs: list[list[BaseGeometry | None]] = []
    min_margin_x = float('inf')
    min_margin_y = float('inf')

    for pl in placements:
        if pl.item.height_mm > plate_height_mm + 1e-6:
            raise PlatePackingError(f'Height overflow on {pl.item.name}')
        slabs: list[BaseGeometry | None] = []
        for g in pl.item.slab_polygons:
            if g is None:
                slabs.append(None)
                continue
            rg = affinity.rotate(g, pl.orientation.angle_degrees, origin=(0.0, 0.0))
            tg = affinity.translate(rg, xoff=pl.position_x, yoff=pl.position_y)
            bx0, by0, bx1, by1 = tg.bounds
            if bx0 < -half_x or bx1 > half_x or by0 < -half_y or by1 > half_y:
                raise PlatePackingError(
                    f'Part {pl.item.name} exceeds plate bounds ({bx0:.2f}..{bx1:.2f}, {by0:.2f}..{by1:.2f})'
                )
            min_margin_x = min(min_margin_x, plate_width_mm * 0.5 - max(abs(bx0), abs(bx1)))
            min_margin_y = min(min_margin_y, plate_depth_mm * 0.5 - max(abs(by0), abs(by1)))
            slabs.append(tg)
        placed_slabs.append(slabs)

    min_pair_dist = float('inf')
    n = len(placements)
    for i in range(n):
        for j in range(i + 1, n):
            for ga, gb in zip(placed_slabs[i], placed_slabs[j]):
                if ga is None or gb is None:
                    continue
                d = float(ga.distance(gb))
                min_pair_dist = min(min_pair_dist, d)
                if d < clearance_mm - 1e-4:
                    raise PlatePackingError(
                        f'Clearance violation between {placements[i].item.name} and {placements[j].item.name}: '
                        f'{d:.4f} mm < {clearance_mm:.4f} mm'
                    )

    return {
        'verified': True,
        'part_count': n,
        'min_edge_margin_x_mm': round(min_margin_x, 4) if math.isfinite(min_margin_x) else None,
        'min_edge_margin_y_mm': round(min_margin_y, 4) if math.isfinite(min_margin_y) else None,
        'min_pairwise_clearance_mm': round(min_pair_dist, 4) if math.isfinite(min_pair_dist) else None,
    }


def pack_parts(
    stl_paths: list[Path],
    *,
    plate_width_mm: float = DEFAULT_PLATE_WIDTH_MM,
    plate_depth_mm: float = DEFAULT_PLATE_DEPTH_MM,
    plate_height_mm: float = DEFAULT_PLATE_HEIGHT_MM,
    margin_mm: float = DEFAULT_MARGIN_MM,
    clearance_mm: float = DEFAULT_CLEARANCE_MM,
    resolution_mm: float = DEFAULT_RESOLUTION_MM,
    layer_count: int = DEFAULT_LAYER_COUNT,
    angle_step_deg: float = 30.0,
    out_dir: Path | None = None,
    emit_stl: bool = False,
) -> dict[str, Any]:
    """Pack binary STL parts onto verified build plates and emit atlas.plate-manifest.v1 records."""
    if not stl_paths:
        raise PlatePackingError('Provide at least one binary STL file to pack.')
    usable_w = plate_width_mm - 2.0 * margin_mm
    usable_d = plate_depth_mm - 2.0 * margin_mm
    if usable_w <= 0 or usable_d <= 0:
        raise PlatePackingError('Plate margin exceeds plate dimensions.')

    items = [
        load_part_item(p, part_id=f'part-{idx + 1:03d}', plate_height_mm=plate_height_mm, layer_count=layer_count)
        for idx, p in enumerate(stl_paths)
    ]
    # Largest footprint first, tie-break tallest then filename
    items.sort(key=lambda it: (-it.footprint_area_mm2, -it.height_mm, it.name.lower()))

    angles = [float(a) for a in np.arange(0.0, 360.0, angle_step_deg)]
    cache = OrientationCache(resolution_mm=resolution_mm, clearance_mm=clearance_mm, layer_count=layer_count)

    inner_w = int(math.floor(usable_w / resolution_mm))
    inner_h = int(math.floor(usable_d / resolution_mm))
    padding = int(math.ceil((clearance_mm + 4.0) / resolution_mm)) + 2

    plates: list[RasterPlate] = []
    for item in items:
        oris = [cache.get(item, a) for a in angles]
        placed: tuple[RasterPlate, Placement] | None = None
        for plate in plates:
            cand = _best_placement(
                plate=plate,
                item=item,
                orientations=oris,
                resolution_mm=resolution_mm,
                usable_width_mm=usable_w,
                usable_depth_mm=usable_d,
            )
            if cand is not None:
                placed = (plate, cand)
                break
        if placed is None:
            new_plate = RasterPlate(len(plates) + 1, layer_count, inner_h, inner_w, padding)
            cand = _best_placement(
                plate=new_plate,
                item=item,
                orientations=oris,
                resolution_mm=resolution_mm,
                usable_width_mm=usable_w,
                usable_depth_mm=usable_d,
            )
            if cand is None:
                raise PlatePackingError(
                    f'Part {item.name} ({item.stats.dimensions[0]:.1f}x{item.stats.dimensions[1]:.1f}x{item.height_mm:.1f} mm) '
                    f'does not fit on a {plate_width_mm}x{plate_depth_mm}x{plate_height_mm} mm plate with {margin_mm} mm margin.'
                )
            plates.append(new_plate)
            placed = (new_plate, cand)
        placed[0].add(placed[1])

    plate_reports: list[dict[str, Any]] = []
    for plate in plates:
        val = validate_plate_layout(
            plate.placements,
            plate_width_mm=plate_width_mm,
            plate_depth_mm=plate_depth_mm,
            plate_height_mm=plate_height_mm,
            margin_mm=margin_mm,
            clearance_mm=clearance_mm,
        )
        plate_id = f'plate-{plate.plate_index:03d}'
        parts_json = []
        for idx, pl in enumerate(plate.placements, 1):
            parts_json.append(
                {
                    'instance_id': f'{plate_id}-inst-{idx:03d}',
                    'part_id': pl.item.part_id,
                    'name': pl.item.name,
                    'transform': {
                        'position': {
                            'x': round(pl.position_x, 4),
                            'y': round(pl.position_y, 4),
                            'z': round(pl.item.height_mm * 0.5, 4),
                        },
                        'rotation': {
                            'x': 0.0,
                            'y': 0.0,
                            'z': round(math.radians(pl.orientation.angle_degrees), 6),
                        },
                        'scale': {'x': 1.0, 'y': 1.0, 'z': 1.0},
                    },
                    'rotation_degrees': pl.orientation.angle_degrees,
                    'height_mm': round(pl.item.height_mm, 4),
                    'mesh': {
                        'filename': pl.item.name,
                        'sha256': pl.item.stats.sha256,
                    },
                    '_source_path': str(pl.item.source_path),
                }
            )
        combined_stl = None
        if emit_stl and out_dir is not None:
            combined_stl = write_combined_plate_stl(parts_json, out_dir / f'{plate_id}.stl')
        clean_parts = [{k: v for k, v in p.items() if not k.startswith('_')} for p in parts_json]
        manifest = {
            'schema': 'atlas.plate-manifest.v1',
            'plate_id': plate_id,
            'plate_sha256': combined_stl['sha256'] if combined_stl else None,
            'plate_width_mm': plate_width_mm,
            'plate_depth_mm': plate_depth_mm,
            'plate_height_mm': plate_height_mm,
            'margin_mm': margin_mm,
            'clearance_mm': clearance_mm,
            'validation': val,
            'combined_stl': combined_stl,
            'parts': clean_parts,
        }
        plate_reports.append(manifest)

    return {
        'tool': 'atlas-plate',
        'schema': 1,
        'status': 'packed_and_verified',
        'part_count': len(items),
        'plate_count': len(plate_reports),
        'plate_width_mm': plate_width_mm,
        'plate_depth_mm': plate_depth_mm,
        'plate_height_mm': plate_height_mm,
        'margin_mm': margin_mm,
        'clearance_mm': clearance_mm,
        'layer_count': layer_count,
        'plates': plate_reports,
    }
