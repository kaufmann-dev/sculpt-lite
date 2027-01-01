# SculptLite

[Install](#install) · [Controls](#controls) · [Looks](#looks) · [Brushes](#brushes) · [Voxel remeshing](#voxel-remeshing) ·
[Development](#development)

A native desktop app for Windows, macOS, and Linux that shows STL files and edits them when you want to. A file opens in a plain
viewer; the **Edit** button brings up ten sculpting brushes, symmetry, masks, voxel remeshing, and undo/redo. Everything runs
locally.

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
| Orbit | Left-drag (while viewing) or middle-drag to orbit, right-drag to pan, wheel or pinch to zoom, `Ctrl/Cmd` + the same drag to roll in Free rotation               |
| Fly   | Hold right-drag to capture pointer and look, `W/A/S/D` to move, Space/Shift for up/down, `Ctrl` for 4× boost, wheel for speed, release RMB or Escape to release |

Orbit defaults to **Upright** rotation, which keeps Z up; switch to **Free** beside the Fly button to turn past the poles in any
direction. Going back to Upright keeps the view direction and removes the roll.

Press `O` or **Orthographic** at the bottom right to show the model without perspective, so that parallel edges stay parallel and
equal lengths look equal. Fly always has perspective.

Fly defaults to **Level** movement (`W/S` and `A/D` stay horizontal); switch to **Free flight** beside the Fly button to follow view pitch.

| Action                     | Keys                                             |
| -------------------------- | ------------------------------------------------ |
| Open, export STL           | `Ctrl/Cmd+O`, `Ctrl/Cmd+Shift+S`                 |
| Edit, back to viewing      | `E`                                              |
| Undo, redo                 | `Ctrl/Cmd+Z`, `Ctrl/Cmd+Shift+Z` or `Ctrl/Cmd+Y` |
| Frame mesh, Orbit/Fly mode | `F`, `V`                                         |
| Next look, wireframe       | `L`, `W`                                         |
| Orthographic view          | `O`                                              |
| Show all controls          | `?`                                              |
| Sculpt, smooth, invert     | Left-click/drag, hold `Shift`, hold `Ctrl`       |
| Radius, strength, hardness | `[` / `]`, `-` / `=`, `,` / `.`                  |
| Cycle stroke mode, invert  | `A`, `I`                                         |
| Symmetry (X, Y, Z, off)    | `X`, `Y`, `Z`, `\`                               |
| Invert mask, clear mask    | `Ctrl/Cmd+I`, `Ctrl/Cmd+Backspace`               |

The shortcuts for sculpting, masks, and undo only work while editing.

## Looks

The bar at the bottom right of the viewport switches how the model is colored and lit. This never changes the file.

| Look    | Good for                                           |
| ------- | -------------------------------------------------- |
| Studio  | Most models; neutral grey on a dark background     |
| Clay    | Organic shapes; warm and matte, with masks in blue |
| Light   | Bright rooms and screenshots; light background     |
| Relief  | Scratches and shallow detail; light from the side  |
| Normals | Shapes that are hard to read; colored by direction |

## Brushes

| Key | Brush   | Behavior, and what it does inverted                          |
| --- | ------- | ------------------------------------------------------------ |
| `1` | Draw    | Raise the surface, or lower it                               |
| `2` | Clay    | Fill up low areas in broad layers, or trim high ones         |
| `3` | Crease  | Cut a sharp groove along the stroke, or raise a ridge        |
| `4` | Inflate | Expand the surface along its normals, or deflate it          |
| `5` | Smooth  | Remove bumps and keep the volume                             |
| `6` | Pinch   | Pull the surface toward the line of the stroke, or spread it |
| `7` | Flatten | Level the surface, or exaggerate its bumps                   |
| `8` | Grab    | Pull a region along with the pointer                         |
| `9` | Mask    | Protect areas from the other brushes, or unprotect them      |
| `0` | Shrink  | Smooth the surface and let it lose volume                    |

Every brush keeps its own strength, hardness, and stroke mode. Radius, invert, and symmetry apply to all of them.

**Add detail under the brush** splits triangles that are too coarse for the brush, so that small brushes work on large flat
triangles as well. It also merges needle-thin triangles, which would ripple. Neither visibly changes the shape by itself, and
the rest of the mesh stays as it is.

Press `A` to cycle the stroke mode: **Capped** (stop at the peak of the brush, only for Draw, Clay, Crease, Inflate, and Mask),
**Accumulate** (build up with every pass), or **Airbrush** (also build up while held still).

## Voxel remeshing

Open **Mesh** in the tool panel to rebuild the whole object with evenly sized triangles, for example when its triangles have become uneven.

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
