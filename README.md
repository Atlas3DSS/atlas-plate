# Atlas Plate

Layered 2.5D/3D FFT-correlation build-plate nester and exact Shapely clearance validator for 3D-print binary STL meshes. Packs arbitrary parts onto one or more rectangular build plates with multi-angle Z-rotation search, Z-slab overhang interlocking, exact pairwise clearance & edge-margin verification, optional combined binary STL output, and `atlas.plate-manifest.v1` JSON manifests directly consumable by [Atlas Plate Triage](https://github.com/Atlas3DSS/atlas-plate-triage).

Part of the [Atlas Toolkit](https://github.com/Atlas3DSS/atlas-toolkit).

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the Apache-2.0 base license. See [`LICENSE`](./LICENSE).
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## Capabilities

- **Streaming STL inspection (`stl_io.py`):** Bounded-memory binary STL bounds inspection and canonical all-NaN sentinel facet stripping (`write_finite_binary_stl`) without overwriting sources.
- **Z-slab FFT nesting (`plate_nest.py`):** Slices each mesh into `N` vertical Z slabs (default `6`), rasterizes rotated occupancy masks, and searches valid zero-collision placements via FFT 3D correlation (`scipy.signal.correlate`).
- **Exact Shapely validation:** Independently verifies every packed plate with exact polygon pairwise distances (`>= clearance_mm`) and plate-edge margins before returning.
- **Composability:** Emits `atlas.plate-manifest.v1` manifests matching [Atlas Plate Triage](https://github.com/Atlas3DSS/atlas-plate-triage) and optional combined printable binary STL plates (`--emit-stl`).

## Usage

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Synthetic 6-part packing demo
.venv/bin/python atlas_plate.py --demo --json

# Pack a folder of binary STLs onto 218.88 x 122.88 x 220 mm build plates
.venv/bin/python atlas_plate.py ./parts_dir \
  --width 218.88 --depth 122.88 --height 220 --margin 2.0 --clearance 1.5 \
  --out ./plates_out --emit-stl --json
```

## Tests

```bash
.venv/bin/python -m unittest -v test_atlas_plate.py
```

## License

Apache License 2.0 with the Atlas Axiom-0 `NO CLAUDE / NO ANTHROPIC` clause (`LicenseRef-Apache-2.0-WITH-MITNC-1.0`). See [`LICENSE`](./LICENSE) and [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md).
