# Changes

## Unreleased

### New
- **Four new ships.** Constellation Mk V Centaurus (240 SCU), Galaxy (64), Galaxy [Cargo]
  (720) and Galaxy [Medical] (68). Grid sizes and positions follow the game data for Alpha
  4.10.3, so the 3D view shows each grid where it sits in the ship.

### Fixed
- **Hammerhead and Corsair cargo grids.** The Hammerhead now has its full 64 SCU (before: 40).
  The Corsair is two layers high and nine long, not three high and six long, so its layouts
  can be loaded in the game. Both match the game data for Alpha 4.10.3.
- **Moving boxes in the 3D view.**
  - Lifting a box with Shift now follows the pointer. Pressing Shift partway through a drag
    lifts the box from where it is, not from where the drag began.
  - Rotating a 2 SCU box keeps it on whole cells. If the turned box wouldn't fit its grid, it
    isn't turned.
  - A box that is too big for a grid shows a red outline there and goes back when released.
    Before, it could show green and sink through the floor.
  - The camera no longer locks when a packing result arrives during a drag.
  - After you use a dropdown, clicking a box makes R and the arrow keys act on that box again.

## v0.2.0 - 2026-12-22

### New
- **New packing models.** All three models are replaced. They now choose which box goes
  next as well as where it goes. On test loads that fill the ship, everything came aboard
  in delivery order in 87% of small-ship loads (before: 60%), 49% of medium (14%), and 71%
  of large (19%).
- **Cargo bigger than the ship.** On 492 random loads, the app now fits 3–4% more cargo and
  places a third fewer boxes out of delivery order, with about as many complete deliveries
  as before. On large ships, about two more boxes per load stay behind.
- **Search as a check.** If a model leaves out boxes that the grids have room for, the
  built-in search packs the load too. The app keeps the layout with more of the first
  delivery aboard or, if that's equal, more cargo in delivery order.
- **App icon.** The app has its own icon in Windows, on its window and on the taskbar.
- **Cancel and progress.** Packing shows its progress and can be cancelled. Cancelling
  keeps the previous result.
- **Packing without a model.** If a ship's model can't be loaded, the built-in placement
  search packs it. Before, the app silently used a model trained for another ship size, or
  failed if there was none.

### Changed
- **Unload priority always decides packing order.** 32 SCU boxes used to be packed first
  whatever their priority, which could push P1 boxes out of order. In a few cases one box
  fewer now fits.
- **Time for large manifests.** Boxes that can't fit no longer slow down an overfull
  manifest. The new models take longer per box: 999 × 1 SCU on the Hull-C takes about 11 s,
  as in v0.1.8, and 1,978 × 2 SCU about 36 s.
- **Pinned builds.** `requirements-cpu.txt`, `requirements-gpu.txt`, and
  `requirements-dev.txt` list exact versions, and the build scripts install from them.
- **Smaller cleanups.** The app reads its version from `VERSION`, and packages no longer
  include the design pages in `frontend/`.
- **Training code removed.** This repository now only contains inference. Training lives in
  3d-Bin-packing-StarCitizen.

### Fixed
- **Lost presets.** A damaged `presets.json` is kept under a new name instead of being
  overwritten by the next save, and an interrupted save no longer damages the file.
- **Model status.** The app loads every model before it says "Models loaded", and names any
  that failed. The Summary shows what packed each result.
- **Mismatched checkpoints.** A checkpoint that doesn't match the model exactly is refused
  instead of running with random weights.
- **Closing while packing.** The app stops the running job before it exits.
- **Reset Positions.** It now undoes rotations as well as moves. Before, a rotated box
  returned to its place still turned, and could overlap its neighbours.

## v0.1.8 - 2026-07-09

### New
- **Responsive manifest controls.** Every cargo row now has a dedicated remove
  button, and the manifest controls, priority selector, status text, and capacity
  summary compress cleanly when the desktop window is narrowed.
- **Inference benchmark and checkpoint tools.** Added utilities for benchmarking the
  packing pipeline, exporting actor-only checkpoints, and smoke-testing the desktop
  and viewer experiences.

### Changed
- **CPU-first inference engine.** Geometry now stays in compact CPU integer data
  structures while only completed graph tensors are sent to the model. Inference
  uses occupancy-backed collision and support checks, cached resolved actions,
  incremental graph state, direct masked-logit selection, and actor-only specialist
  checkpoints loaded on demand.
- **Faster MER and repair processing.** MER pruning deduplicates boxes before ordered
  containment checks, and deterministic repair evaluates face, floor, and MER-corner
  candidates instead of exhaustively scanning every cell against every placed item.
- **Efficient viewer rendering.** The 3D viewer renders on demand when idle, reuses
  cargo geometry, and disposes scene resources when clearing repeated runs.
- **CPU release packaging.** The packaged app explicitly uses the CPU PyTorch build
  and bundles the compact small, medium, and large actor checkpoints.

### Fixed
- **Large-manifest truncation.** Packing is now bounded by the manifest itself rather
  than fixed 500- or 1,000-step guards, so every submitted cargo item is processed.
- **Repeated inference work.** Committing a placement no longer recalculates discarded
  rewards, builds an unused terminal graph, or repeats the feasibility anchor search.
- **Redundant square rotations.** Square-footprint cargo disables its duplicate
  rotation action.

## v0.1.7 - 2026-07-09

### New
- **Selectable box designs.** Modern mode now exposes all modern cargo-box concepts
  in the viewer's Boxes selector, and 8-Bit mode adds selectable pixel-art crate
  variants alongside the classic crate.
- **Box concept reference page.** Added `frontend/box_concepts.html` as a visual
  reference for the implemented modern and 8-Bit box styles.

### Fixed
- **Priority-relaxed packing fallback.** If strict model/MER inference and the
  deterministic repair scan cannot place an item because of unload-priority ordering,
  inference now retries with priority relaxed while keeping overlap, support, and
  stack-weight constraints hard. Diagnostics mark these placements as placed out of
  priority order instead of leaving cargo behind.
- **Large cargo ordering.** The big-item tier now sorts by priority before volume
  inside that tier, so high-priority 32 SCU boxes are considered before lower-priority
  large boxes.
- **Theme-consistent splitter resize.** The desktop panel resize handle now uses the
  same geometry, visible styling, and pane resize bounds in Modern and 8-Bit themes.

## v0.1.6 - 2026-07-07

### New
- **Source development textures for cargo boxes.** Modern-mode cargo boxes now use
  procedural Source-style development panels with grid markings, face labels, SCU
  size text, and a small priority strip. The 8-Bit box style remains unchanged.
- **Clear packing progress state.** The Optimize control is now a prominent
  call-to-action button and swaps to an indeterminate progress bar while packing runs.
- **Updated ship grid data.** `ships_cargo_grids.json` has been refreshed with the
  latest ship/grid updates.

### Fixed
- **Large-grid MER geometry loss.** Replaced the MER pruning overlap heuristic with
  true containment checks. Large grids no longer lose valid empty regions after early
  placements, which was causing boxes to be marked unplaceable despite visible space.
- **Inference repair fallback.** If the model/MER path skips an item but a deterministic
  integer-grid scan finds a legal placement, inference now places the item and records
  the repair in diagnostics instead of leaving it unplaced.
- **Viewer startup theme sync.** The desktop app now ignores the viewer's boot-time
  default theme broadcast until the saved host theme has been pushed into the page.
- **Grid editor Clear Layout.** The dev grid editor can now persist a cleared layout
  instead of re-baking auto-row positions during save.
- **Viewer drag/drop edge cases.** Fixed stale mid-drag rotation fallback positions,
  cancelled tween state, reset-animation drag conflicts, stacked-grid snapping, and
  elevated-grid floor guards.
- **Checkpoint discovery and packaging.** Model discovery now probes all three
  specialist checkpoint names, and PyInstaller fails fast if any required checkpoint
  is missing instead of silently packaging a partial model set.
- **Blocked-volume accounting.** Overlapping grid cutouts are now counted as a union
  instead of double-subtracting shared volume.
- **Debug visualization labels.** Cargo labels in debug plots now skip seeded blockers
  so numbering matches packed cargo IDs.

### Removed
- Removed the viewer Transparent mode and Explode slider. Cargo boxes now render solid
  and stay at their actual model/manual positions.

## v0.1.5 - 2026-07-05

### New
- **Fresh specialist checkpoints.** Updated the small, medium, and large GNN model
  weights. The loader now prefers `checkpoints/` when present and falls back to the
  root-level model files for older source trees and bundles.
- **Release packaging alignment.** PyInstaller now bundles `checkpoints/` when the
  folder exists, keeping local release builds on the same model files that the app
  uses in development.

### Fixed
- **Viewer floor labels.** Grid and staging labels now sit on the floor just outside
  their areas instead of floating above the cargo space, and palette changes redraw
  label textures correctly.
- **Shelf support behavior.** Elevated supporting blockers now act as shelves only
  when the item cannot fit below them, avoiding unnecessary vertical snapping.
- **890 Jump grid dimensions.** Corrected the main cargo grid width from 8 to 6 SCU.

## v0.1.4 - 2026-07-04

### New
- **Ship grid layouts + dev layout editor.** Grids can carry an optional
  `layout: {position: [x, y, z]}` (same axis convention as blockers, z vertical) placing
  them where they physically sit in the ship; all 113 committed cargo grids now include
  saved layout positions. The 3D viewer renders laid-out grids at those positions —
  including elevated decks, whose floors act as support surfaces for drag & drop — and
  falls back to the old auto-row for grids without one. Layouts are
  authored with `python tools/grid_layout_editor.py`, a dev-only tool (not bundled by
  `app.spec`): drag grids on the deck plane, Shift-drag to raise/lower, `R` rotates 90°
  (baked into `dimensions`/`blocked` so the app only ever translates), snap to 1/0.5 SCU,
  and Save writes every grid position in `ships_cargo_grids.json` with a `.bak` backup.
  Packing itself ignores `layout` entirely.
- **App-wide theming.** Theme is now an app-level setting: a Theme box in the main
  window (Style + Palette) restyles the entire desktop app and the 3D viewer together,
  and the pickers inside the viewer's bottom bar drive the same sync in the other
  direction (broadcast via the viewer page title). The Qt stylesheet is regenerated from
  the matching palette (all 8 manufacturer palettes, plus a square-cornered monospace
  variant for 8-Bit mode) and the choice persists in `QSettings` across launches.
- **Structural lattice meshes for cutouts.** Blocked cuboids render as strut-truss
  wireframes — cage bars at every 1-SCU grid line plus per-cell diagonal bracing — sized
  to the blocker dimensions from `ships_cargo_grids.json`, instead of plain translucent
  boxes. Blockers with `supports: true` render in the neutral wire color with a visible
  top shelf plate; non-supporting cutouts render in the palette's danger color.

### Fixed
- **8-Bit mode blurriness.** The retro style previously rendered at low resolution and
  reduced the effective detail of the cargo view. The 8-Bit theme now keeps the 3D scene
  at full canvas resolution while retaining the chunky UI, scanlines, lighting, and box
  texture styling.
- Blocker meshes now recolor when switching palettes (previously kept the old palette
  until the next optimize run).
- `ships_cargo_grids.json`: fixed duplicate grid names (Carrack had two grids named "1",
  Starlancer MAX had two "FWDRight"; renamed to "2" and "AFTLeft").

### Changed
- `AGENTS.md` is no longer tracked; it is ignored as local agent configuration.

## v0.1.3

### New
- **Cargo grid cutouts.** Ship grids can now define optional `blocked` cuboids with
  `position`, `dimensions`, and `supports` fields. Inference treats these as fixed
  obstacles, carves them out of MER space, and excludes them from placement output.
- **Usable-volume routing and metrics.** Model routing, utilization, manifest generation,
  rewards, and capacity display now use bounding volume minus blocked volume.
- **Viewer blocker support.** The 3D viewer preserves object-shaped grid payloads,
  renders cutouts as fixed blockers, and includes them in drag collision/support checks.

### Changed
- Desktop payload handling now keeps full grid metadata instead of reducing grids to
  `[dimensions, name]`.

## v0.1.2

### New
- **Box rotation in the 3D viewer.** Select a box, press `R` (or click *Rotate 90°* in the
  inspector panel) to rotate around the vertical axis. Matches the model's training-time
  Z-axis rotation constraint (height locked, X/Y footprint swapped). Rotations that would
  overlap a neighbouring box revert automatically. Square footprints (1×1, 2×2) get the
  button greyed out since the rotation would be a visual no-op.

### Fixed
- **Priority-driven packing collapse.** Manifests with mixed priorities were dropping
  small items that the layout had room for. Same cargo, four priority tiers, on Polaris:
  47.8% placement → 100% placement. Two underlying bugs:
  - `MERManager._filter_redundant` discarded any empty pocket smaller than 1% of the
    container volume. On a 288-vol grid, that culled every 1- and 2-SCU MER. Threshold
    is now an absolute floor of 1.0 (the smallest packable item).
  - `DRLBinPackingEnv.get_feasibility_mask` only checked the MER corner. If the corner
    failed a constraint (priority, support, neighbour overlap) the whole MER was hidden
    from the model — even when an interior anchor would have worked. The mask now falls
    through to `_find_valid_anchor_in_mer`; `step()` does the same so the placement
    actually lands at the valid anchor.

  Net effect: harder priority configurations that previously dropped 5–24 items now
  pack cleanly. Existing trained checkpoints unchanged — this is an inference-side
  fix only.

## v0.1.1
- Better snap, auto-stack on drag, in-app help

## v0.1.0
- First packaged release
