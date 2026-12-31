# Repository Instructions

## Platform and toolchain

SculptLite targets Windows (x64), macOS (Apple Silicon and Intel, macOS 11+), and Linux (Wayland and X11) through `eframe`/`wgpu` (Vulkan/GLES on Linux, DirectX 12/Vulkan on Windows, Metal on macOS). Use Rust 1.96.0 from `rust-toolchain.toml`, keep `Cargo.lock` committed, and use `--locked` for reproducible commands. The crate forbids unsafe Rust.

## Build and verification

Run the smallest relevant check after each change, then the CI-equivalent checks before finishing:

```sh
cargo fmt --check
cargo check --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

Run the ignored large-mesh performance probes individually in release mode after performance-sensitive sculpt, mesh, or renderer changes (do not run them concurrently; CPU and allocator contention distorts timings):

```sh
cargo test --release --bin sculpt-lite million_face_dabs -- --ignored --nocapture --test-threads=1
cargo test --release --bin sculpt-lite million_face_mesh_build_pick_and_deform_refresh -- --ignored --nocapture --test-threads=1
cargo test --release --bin sculpt-lite half_million_vertex_deformation_pack -- --ignored --nocapture --test-threads=1
cargo test --release --bin sculpt-lite resolution_96_remesh_probe -- --ignored --nocapture --test-threads=1
```

## Project structure

- `src/app.rs` owns the egui UI, input handling, async native file dialogs (`rfd::AsyncFileDialog` created on the UI thread), the switch between viewing and editing, exact cached document bounds, per-frame render batching, background mesh jobs, and document lifecycle.
- `src/theme.rs` owns the design tokens, fonts, and egui style; `src/ui.rs` owns the shared widgets, vector icons, and dialogs. Both follow the design of the sibling app `trislice`. `src/app/ui_tests.rs` renders the UI headlessly without the 3D viewport; `SCULPT_LITE_PICTURES=<folder>` saves the pictures.
- Size widgets that share a row in an egui side panel with `two_column_item_width` and the row's actual item spacing. A row even slightly wider than the panel widens the panel on every frame until it covers the viewport.
- `src/mesh.rs` owns validated mesh data, adjacency, normals, and spatial queries; `src/voxel_remesh.rs` builds explicit whole-object manifold replacements; `src/sculpt.rs` owns the brushes; `src/stroke.rs` retains captured input state while scheduling distance- and time-based brush dabs.
- Strokes change the topology only by splitting edges at their midpoint (`Mesh::refine_region`), by turning the edge between two bad triangles on a nearly flat spot (`Mesh::turn_bad_edges`), and by merging vertices that are far too close for the brush where triangles are needle-thin (`Mesh::merge_thin_faces`). Without the merges, the strips of rounded CAD edges ripple. None of the three may visibly change the shape, and undo reverts all in order. Never merge well-shaped triangles, because they can hold details, and do not add whole-dab rollbacks: they caused spikes and stalls.
- Merged vertices stay in `Mesh::positions` without faces. Use `Mesh::used_position` and `Mesh::vertex_count` when measuring or counting.
- The movement of a brush must change gradually along the surface: measure its reach along the surface at sharp edges, and never hold back single vertices or stop at a fixed angle. Abrupt differences shred sharp edges and thin walls. `SculptEngine::unfold` relaxes the folds that remain at the end of a stroke, but not those of the original file.
- The engine takes one brush step per call. `apply_waiting_dab` takes the remaining steps to a far sample, so the caller can check the time between them. Do not loop over steps inside the engine: it froze the window.
- Work per dab must depend on the brush and not on the mesh: use `Marks` instead of hash maps, and keep the triangles added per brush sample limited.
- `src/look.rs` owns the colors and lights of the looks. `src/pictures.rs` draws every brush and look offscreen with the real renderer; look at its pictures after changing a brush, the shader, or a look: `SCULPT_LITE_PICTURES=<folder> SCULPT_LITE_MODELS=<a.stl:b.stl> cargo test draw_brushes -- --ignored`. After changing a brush, also run `try_every_tool_on_every_model` in release mode with the same variables (`ONLY=<model>` and `TOOLS=<tool>` limit it): it reports torn surfaces, holes, failed undo, and slow steps, and draws every result.
- `src/renderer.rs` and `src/shader.wgsl` own the wgpu viewport; keep CPU/GPU updates revisioned and local, preserve growth headroom within device limits, and avoid blocking the UI thread.
- `src/history.rs`, `src/camera.rs`, and `src/stl.rs` respectively own local and whole-mesh undo/redo, orbit-camera math, and cross-platform atomic STL I/O.
- `build.rs` embeds `assets/sculpt-lite.ico` and Windows version resources via `winresource`.

## Packaging and releases

Installers are built in `.github/workflows/ci.yml` via `cargo-packager` (Windows NSIS `.exe`, macOS universal `.dmg`, Linux `.deb` and `.AppImage`) and `cargo-generate-rpm` (Fedora/RHEL `.rpm`) from metadata in `Cargo.toml`. Keep the application ID `sculpt-lite` consistent across `src/main.rs` and `packaging/sculpt-lite.desktop`. Regenerate `packaging/third-party-licenses.txt` with `cargo about generate -c packaging/about.toml packaging/about.hbs -o packaging/third-party-licenses.txt` whenever dependencies change.

To release, update `version` in `Cargo.toml`, commit on `master`, and push a matching `v<version>` tag only when the user asks to release. If GitHub has no free Mac runner, the release goes out without the `.dmg`; rerun the failed jobs of that run later to add it.
