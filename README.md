# SculptLite

SculptLite is a native desktop application for Windows, macOS, and Linux for importing, sculpting, remeshing, and exporting STL meshes. It provides responsive fixed-topology sculpting brushes with area-weighted surface frames, stabilized plane brushes, low-shrink and intentionally shrinking smoothing, configurable capped, accumulating, and Airbrush strokes, symmetry, undo and redo, an explicit whole-object voxel remesh, a wireframe overlay, and STL export.

## Install

The installers are not signed with a paid certificate, so Windows and macOS warn about files downloaded with a browser. Downloading them with the commands below avoids that warning.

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

## Start SculptLite

Open SculptLite from your application launcher, drop an STL onto the window, or pass an STL file on the command line:

```sh
sculpt-lite
sculpt-lite /path/to/model.stl
```

## Viewport controls

Choose **Orbit** or **Fly** beside the Frame button, or press `V` to toggle modes. In Orbit, right-drag pans, middle-drag orbits, and the wheel zooms. Fly defaults to **Level** movement, where `W`/`S` and `A`/`D` stay horizontal regardless of look pitch; choose **Free flight** beside the Fly button to make `W`/`S` follow the look direction instead. In either Fly style, hold RMB to capture the pointer, look with the mouse, move down with Shift, move up with Space, hold Ctrl for a temporary 4× speed boost, and use the wheel to adjust the base flight speed. Release RMB or press Escape to release the pointer. Press `F` to frame the mesh and return to Orbit.

With the pointer released, a left click applies one dab and left-drag sculpts from either viewpoint. Choose **Capped** to apply only newly increased brush influence until the button is released, **Accumulate** to build up with every distance-spaced dab while moving, or **Airbrush** to add the same spatial buildup plus timed dabs while held still. Press `A` to cycle these choices. The choice is remembered separately for each sculpt tool and captured when a stroke begins. Grab remains movement-driven: it anchors the affected region on press and keeps moving that region even when the pointer leaves the surface. The usual Shift-to-Smooth and Ctrl-to-Invert modifiers work throughout a stroke.

Draw, Crease, and Pinch derive their working direction from the brush footprint instead of a single triangle. Clay and Flatten additionally stabilize their surface plane over the stroke. Smooth uses a two-pass correction that loses substantially less volume than basic Laplacian smoothing, while Shrink intentionally uses a one-pass Laplacian step to smooth and reduce volume without changing polygon count. Geometry dabs are reduced to a safe partial step when the requested displacement would collapse or reverse a face. When a brush is too small for the local triangle spacing, the status bar warns that the result is undersampled; increase the radius or voxel-remesh a closed mesh at finer resolution for more detail.

## Voxel remeshing

Open **Mesh** in the tool panel to replace the complete object with a uniform voxel-derived surface. Resolution is measured across the longest object axis, ranges from 32 to 192 cells, and defaults to 96; the panel shows the resulting world-space voxel size. Features smaller than a voxel can disappear, and nearby components can merge.

Voxel remeshing requires a closed two-manifold source. Open or non-manifold STL files remain importable, sculptable, and exportable, but the panel explains why remeshing is unavailable. The operation runs on the mesh worker while the original remains intact. A validated manifold replacement and its GPU upload are installed together; failures leave the original mesh unchanged. Masks are reprojected from the nearest source triangles, the camera is preserved, and the status bar reports elapsed time plus old and new face counts. Replacement undo and redo are also prepared on the worker. If the required whole-mesh snapshot exceeds the 512 MiB history budget, remeshing still completes and incompatible history is cleared.

## Development

SculptLite is written entirely in Rust. [rustup](https://rustup.rs) installs Rust 1.96.0 from `rust-toolchain.toml` automatically.

```sh
cargo run -- /path/to/model.stl
cargo test
```

Large-mesh performance probes are ignored by the normal test suite. Run them individually in release mode so parallel tests do not distort their timings:

```sh
cargo test --release --bin sculpt-lite million_face_fixed_sculpt_sample -- --ignored --nocapture --test-threads=1
cargo test --release --bin sculpt-lite million_face_mesh_build_pick_and_deform_refresh -- --ignored --nocapture --test-threads=1
cargo test --release --bin sculpt-lite half_million_vertex_deformation_pack -- --ignored --nocapture --test-threads=1
cargo test --release --bin sculpt-lite resolution_96_remesh_probe -- --ignored --nocapture --test-threads=1
```

To release, set the version in `Cargo.toml`, commit on `master`, and push a matching tag such as `v0.2.0`. The CI workflow then builds and publishes all installers.

[appimage]: https://github.com/kaufmann-dev/sculpt-lite/releases/latest/download/sculpt-lite-linux-x86_64.AppImage
