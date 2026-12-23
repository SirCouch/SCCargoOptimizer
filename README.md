# Star Citizen Cargo Optimizer

Windows desktop app for optimizing 3D cargo packing across Star Citizen ship
grids with trained Graph Attention Network (GAT) models.

## Features

- **47 ships** loaded from `ships_cargo_grids.json`, including multi-grid layouts
  and blocked cargo-grid volumes
- **Cargo manifest editor** for 1, 2, 4, 8, 16, 24, and 32 SCU containers, with
  quantities, unload priorities P1–P5, bulk editing, and live capacity totals
- **Named presets** that save both the selected ship and its cargo manifest
- **Packing results** in an interactive Three.js view and a text summary with
  placement, utilization, per-grid, unplaced-item, and fallback diagnostics
- **Manual 3D adjustment** with drag, auto-stack, vertical lift, rotation,
  keyboard nudging, collision checks, snap-to-grid, and an unplaced-item staging
  area
- **Customizable presentation** with Modern and 8-Bit themes, manufacturer
  palettes, selectable box designs, priority colors, and grid-line overlays
- **Size-specialized inference** that automatically routes each ship to the
  small, medium, or large actor model by usable cargo volume

## Install

### Windows release (recommended)

1. Open [Releases](https://github.com/SirCouch/SCCargoOptimizer/releases).
2. Under the newest release's **Assets**, download
   `SCCargoOptimizer-vX.Y.Z-windows-cpu.zip`. Do not download GitHub's
   auto-generated **Source code** archive unless you intend to run from source.
3. Extract the entire archive to a normal folder, such as
   `C:\Tools\SCCargoOptimizer\`.
4. Run `SCCargoOptimizer.exe` from the extracted folder.

The release is a self-contained, CPU-only Windows package; Python and a discrete
GPU are not required. Keep `SCCargoOptimizer.exe` beside its `_internal` folder
and do not try to run the executable from inside the zip. The first launch can
take a few seconds while Qt and the model checkpoints load.

The package is currently unsigned, so Windows SmartScreen may show an
unrecognized-publisher warning. If you downloaded the archive from this
repository's Releases page, choose **More info → Run anyway**.

For an upgrade, close the app and extract the new release into a new or empty
folder. Presets are stored separately at
`%APPDATA%\StarCitizen\CargoOptimizer\presets.json`. Window geometry, panel
sizes, theme, priority colors, and viewer preferences are also kept per user by
Qt. These settings survive replacing the application folder.

### From source

Python 3.11 is the current known-good development version. From the repository
root, create an isolated environment and install the exact CPU-only versions
used by the packaged build:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe src\desktop_app.py
```

The repository already contains `ships_cargo_grids.json`, the vendored Three.js
viewer, and all three inference actor checkpoints. No separate model download
is needed.

### Optional CUDA inference

Inference defaults to CPU, including when using a CUDA-capable PyTorch build,
because the current sequential workloads have generally benchmarked faster
there. To test CUDA, install CUDA PyTorch in a separate environment (the current
GPU build uses the `cu121` wheel index), then select the device before launching:

```powershell
python -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
$env:SC_CARGO_MODEL_DEVICE = "cuda"
.\.venv-gpu\Scripts\python.exe src\desktop_app.py
```

The same environment can be reused by `build_gpu.bat`.

Use `auto` instead of `cuda` to select CUDA only when PyTorch reports it as
available. If CUDA is explicitly requested but unavailable, the app falls back
to CPU. Geometry and packing checks remain on CPU in every mode.

## Usage

### Create and optimize a manifest

1. Start the app and wait for the status bar to show
   **Models loaded · Ready to optimize**. If a model can't be loaded, the status
   bar says which one, and the built-in search packs those ships instead.
2. Select a ship. The ship panel lists its grids, dimensions, usable SCU, and
   blocked volume.
3. Add one cargo row for each container type and priority group. Set **Qty** to
   the number of physical containers in that row.
4. Assign priorities from **P1** (unload first) through **P5** (unload last).
   Select one or more rows to duplicate, reorder, remove, or apply a priority
   with the **Set P** buttons.
5. Check the total below the manifest. This compares cargo volume with usable
   ship capacity, but matching the capacity does not guarantee a complete pack:
   individual container dimensions, blockers, support, stack weight, and unload
   order still constrain placement.
6. Optionally save the ship and manifest as a named preset.
7. Select **OPTIMIZE PACKING**. Most manifests take a second or two, but 1,000 boxes
   or more can take 10 seconds and longer. **Cancel** stops the run and keeps the previous result. Then review both the
   **3D View** and **Summary** tabs. Any boxes the optimizer could not place
   appear in the amber staging area and in the Summary's **Unplaced** section.

Running the optimizer again replaces the current result. A preset stores the
ship and manifest, not manual box positions from the 3D viewer. If the presets
file is ever damaged, the app keeps it as `presets.damaged-<date>.json` and starts
a new one.

### 3D viewer controls

- **Orbit:** left-drag empty space
- **Pan:** right-drag
- **Zoom:** scroll toward the cursor
- **Inspect or focus:** click a box for details; double-click it to focus the
  camera
- **Move and auto-stack:** left-drag a box
- **Free vertical lift:** hold **Shift** while dragging
- **Rotate:** select or drag a non-square box and press **R**, or use
  **Rotate 90°** in the inspector
- **Nudge:** use the arrow keys; use **Page Up** and **Page Down** for vertical
  movement
- **Reset:** **Reset View** reframes the camera; **Reset Positions** restores the
  optimizer's most recent layout

The **Snap**, **Drag**, and **Grid lines** controls can be toggled independently.
An invalid drop is moved to a nearby free cell when possible; otherwise the box
returns to its previous position. Use the **Style**, **Boxes**, and **Palette**
selectors for the viewer appearance, and the Priority legend to assign distinct
colors to P1–P5. The **?** button inside the viewer opens the complete control
reference.

Manual moves are viewer-only adjustments: they do not recalculate the Summary,
change the manifest, or update a saved preset.

## Runtime settings

The following environment variables are optional:

| Variable | Values | Behavior |
| --- | --- | --- |
| `SC_CARGO_MODEL_DEVICE` | `cpu`, `cuda`, or `auto` | Selects inference device; defaults to `cpu` |
| `SC_CARGO_CPU_THREADS` | Positive integer | Overrides the default of up to four Torch CPU worker threads |

Set them in the same PowerShell session used to start either the source app or a
packaged executable.

## Build Windows packages

The build scripts need Python 3.11. They create isolated environments on their
first run, install the exact versions in `requirements-cpu.txt` or
`requirements-gpu.txt`, and produce PyInstaller one-folder packages:

```powershell
.\build_cpu.bat
.\build_gpu.bat
```

- `build_cpu.bat` installs CPU-only PyTorch into `.venv-cpu` and writes
  `dist\SCCargoOptimizer-cpu\SCCargoOptimizer.exe`.
- `build_gpu.bat` installs CUDA 12.1 PyTorch into `.venv-gpu` and writes
  `dist\SCCargoOptimizer-gpu\SCCargoOptimizer.exe`.

Distribute the complete output folder, not the executable by itself. The GPU
package still defaults to CPU inference; launch it from PowerShell with
`SC_CARGO_MODEL_DEVICE=cuda` set when CUDA inference is wanted.

To package with an already prepared environment, install PyInstaller, set
`BUILD_VARIANT` to `cpu` or `gpu`, and run the spec directly:

```powershell
$env:BUILD_VARIANT = "cpu"
pyinstaller --noconfirm app.spec
```

## Models

The compact runtime checkpoints are:

- `small_actor_model.pt` for ships with up to 64 usable SCU
- `medium_actor_model.pt` for ships with 65–256 usable SCU
- `large_actor_model.pt` for ships with more than 256 usable SCU

Each manifest is packed in up to three steps:

1. The model picks the next box and its position, from legal placements only. If the
   cargo is bigger than the ship, it first sees only the boxes there is room for,
   earliest deliveries first.
2. If the model leaves out boxes the grids have room for, the built-in search packs the
   manifest too.
3. Boxes that are still left are placed out of delivery order where they fit, and marked
   in the Summary. The rest are listed as unplaced.

If both packed the manifest, the app keeps the layout with more of the first delivery
aboard. If that's equal, it keeps the one with more cargo in delivery order.

The models are trained in the separate
[3d-Bin-packing-StarCitizen](https://github.com/SirCouch/3d-Bin-packing-StarCitizen)
repository: small is run v9 seed 2, medium is v10 seed 1, and large is v10 seed 1. Each
file records the SHA-256 of the training checkpoint it was made from. To replace one:

```powershell
python tools\export_actor_checkpoints.py --medium path\to\training_checkpoint.pt
```

The `*_gnn_model.pt` files are the training checkpoints of the previous models. The app can
still run those: export them with the same tool to go back.

## Development and validation

Install the pinned test dependencies, then run the automated tests and syntax
check:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m py_compile src\desktop_app.py src\ensemble_inference.py
.\.venv\Scripts\python.exe -m pytest -q
```

Additional developer utilities include:

```powershell
.\.venv\Scripts\python.exe tools\grid_layout_editor.py
.\.venv\Scripts\python.exe tools\benchmark_inference.py --help
.\.venv\Scripts\python.exe tools\smoke_desktop.py
.\.venv\Scripts\python.exe tools\smoke_viewer.py
```

The grid layout editor opens a local browser tool for moving each ship's cargo
grids and saving optional `layout: {position: [x, y, z]}` metadata into
`ships_cargo_grids.json`. Rotation is baked into grid `dimensions` and blocked
cuboids, so the app only translates laid-out grids at runtime. Saving first
writes `ships_cargo_grids.json.bak`. Nothing under `tools/` is bundled by
`app.spec`.

See [CHANGES.md](CHANGES.md) for release history.

## Project structure

```text
sc-cargo-optimizer/
├── VERSION                        # app version, read by the app at startup
├── app.spec                       # PyInstaller package definition
├── build_cpu.bat                  # isolated CPU package build
├── build_gpu.bat                  # isolated CUDA package build
├── requirements-*.txt             # exact versions for CPU, CUDA, and test environments
├── ships_cargo_grids.json         # ship, grid, blocker, and layout definitions
├── small_actor_model.pt           # runtime actor: ≤64 usable SCU
├── medium_actor_model.pt          # runtime actor: 65–256 usable SCU
├── large_actor_model.pt           # runtime actor: >256 usable SCU
├── assets/app_icon.ico            # icon for the app, its window, and the taskbar
├── frontend/
│   ├── viewer.html                # Three.js scene and interaction controls
│   └── vendor/three/              # vendored Three.js modules
├── src/
│   ├── desktop_app.py             # PySide6 GUI entry point
│   ├── ensemble_inference.py      # routes ships to specialized actors
│   ├── scu_manifest_generator.py  # SCU definitions and manifest conversion
│   └── packing_core/              # packing environment, geometry, and models
├── tests/                         # pytest coverage for UI and packing fast paths
└── tools/                         # editor, benchmark, export, and smoke utilities
```
