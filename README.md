# SculptLite

[Install](#install) · [Controls](#controls) · [Brushes](#brushes) · [Voxel remeshing](#voxel-remeshing) ·
[Development](#development)

A native desktop app for Windows, macOS, and Linux for importing, sculpting, voxel-remeshing, and exporting STL meshes.
Everything runs locally with fixed-topology brushes, symmetry, masking, undo/redo, and a wireframe overlay.

## Install

The installers are not signed with a paid certificate, so Windows and macOS warn about files downloaded with a browser.
Downloading them with the commands below avoids that warning.

**Windows** (PowerShell):

```powershell
curl.exe -fLO https://github.com/kaufmann-dev/sculpt-lite/releases/latest/download/sculpt-lite-windows-x64-setup.exe
.\sculpt-lite-windows-x64-setup.exe
```

**macOS** 11 or newer, Apple Silicon and Intel (then drag SculptLite into Applications):

```sh
curl -fLO https://github.com/kaufmann-dev/sculpt-lite/releases/latest/download/sculpt-lite-macos-universal.dmg
open sculpt-lite-macos-universal.dmg
```

**Fedora:**

```sh
sudo dnf install https://github.com/kaufmann-dev/sculpt-lite/releases/latest/download/sculpt-lite-linux-x86_64.rpm
```

**Debian and Ubuntu:**

```sh
curl -fLO https://github.com/kaufmann-dev/sculpt-lite/releases/latest/download/sculpt-lite-linux-amd64.deb
sudo apt install ./sculpt-lite-linux-amd64.deb
```

**Other Linux:** download [`sculpt-lite-linux-x86_64.AppImage`][appimage], run `chmod +x` on it, and start it.

If you used a browser and see the warning:

- **Windows:** choose **More info**, then **Run anyway**.
- **macOS:** open **System Settings**, **Privacy & Security**, and choose **Open Anyway**.

Open SculptLite from your launcher, drop an STL onto the window, or pass a file on the command line:

```sh
sculpt-lite /path/to/model.stl
```

## Controls

| Mode  | How to move                                                                                                                                                     |
| ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Orbit | Middle-drag to orbit, right-drag to pan, wheel to zoom, `Ctrl/Cmd` + middle-drag to roll in Free rotation                                                       |
| Fly   | Hold right-drag to capture pointer and look, `W/A/S/D` to move, Space/Shift for up/down, `Ctrl` for 4× boost, wheel for speed, release RMB or Escape to release |

Orbit defaults to **Upright** rotation, which keeps Z up; switch to **Free** beside the Fly button to turn past the poles in any
direction. Going back to Upright keeps the view direction and removes the roll.

Fly defaults to **Level** movement (`W/S` and `A/D` stay horizontal); switch to **Free flight** beside the Fly button to follow view pitch.

| Action                     | Keys                                             |
| -------------------------- | ------------------------------------------------ |
| Open, export STL           | `Ctrl/Cmd+O`, `Ctrl/Cmd+Shift+S`                 |
| Undo, redo                 | `Ctrl/Cmd+Z`, `Ctrl/Cmd+Shift+Z` or `Ctrl/Cmd+Y` |
| Frame mesh, Orbit/Fly mode | `F`, `V`                                         |
| Wireframe overlay          | `W`                                              |
| Sculpt, smooth, invert     | Left-click/drag, hold `Shift`, hold `Ctrl`       |
| Radius, strength, hardness | `[` / `]`, `-` / `=`, `,` / `.`                  |
| Cycle stroke mode, invert  | `A`, `I`                                         |
| Symmetry (X, Y, Z, off)    | `X`, `Y`, `Z`, `\`                               |
| Invert mask, clear mask    | `Ctrl/Cmd+I`, `Ctrl/Cmd+Backspace`               |

## Brushes

| Key | Brush   | Behavior                                                |
| --- | ------- | ------------------------------------------------------- |
| `1` | Draw    | Raise or recess along the brush footprint normal        |
| `2` | Clay    | Build onto a stabilized surface plane                   |
| `3` | Crease  | Carve and pinch sharp grooves                           |
| `4` | Inflate | Expand or deflate along local surface normals           |
| `5` | Smooth  | Low-shrink two-pass surface smoothing                   |
| `6` | Pinch   | Pull nearby vertices toward the stroke center           |
| `7` | Flatten | Level geometry toward a stabilized surface plane        |
| `8` | Grab    | Drag an anchored region continuously with the cursor    |
| `9` | Mask    | Paint protected regions excluded from sculpting         |
| `0` | Shrink  | Single-pass smoothing that intentionally reduces volume |

Press `A` to cycle stroke buildup per tool: **Capped** (apply up to brush peak per stroke), **Accumulate** (build with each distance-spaced dab), or **Airbrush** (add timed buildup while held still).

## Voxel remeshing

Open **Mesh** in the tool panel to replace the object with a uniform voxel-derived surface when local triangles become too coarse for fine detail.

- Requires a closed two-manifold mesh (open or non-manifold STLs can still be sculpted and exported).
- Resolution spans `32` to `192` cells across the longest axis (default `96`), showing the resulting voxel size.
- Existing masks are reprojected onto the remeshed surface and the camera position is preserved.

## Development

SculptLite is written entirely in Rust. [rustup](https://rustup.rs) installs Rust 1.96.0 from `rust-toolchain.toml` automatically.

```sh
cargo run -- /path/to/model.stl
cargo test
```

Checks, large-mesh performance probes, architecture, and releases are in [AGENTS.md](AGENTS.md).

[appimage]: https://github.com/kaufmann-dev/sculpt-lite/releases/latest/download/sculpt-lite-linux-x86_64.AppImage
