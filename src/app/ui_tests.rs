//! Headless UI tests. The test renderer has no depth buffer, so they run without the 3D viewport.
//! `SCULPT_LITE_PICTURES=<folder>` saves what the app looks like.

use std::{path::Path, time::Duration};

use eframe::egui::{Key, Vec2, vec2};
use egui_kittest::{
    Harness,
    kittest::{NodeT, Queryable},
};

use super::{PendingAction, SculptLiteApp};
use crate::camera::CameraMode;

const TETRAHEDRON: &str = "solid t
facet normal 0 0 0\nouter loop\nvertex 0 0 0\nvertex 0 1 0\nvertex 1 0 0\nendloop\nendfacet
facet normal 0 0 0\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 0 1\nendloop\nendfacet
facet normal 0 0 0\nouter loop\nvertex 0 0 0\nvertex 0 0 1\nvertex 0 1 0\nendloop\nendfacet
facet normal 0 0 0\nouter loop\nvertex 1 0 0\nvertex 0 1 0\nvertex 0 0 1\nendloop\nendfacet
endsolid t\n";

fn harness(size: Vec2) -> Harness<'static, SculptLiteApp> {
    let mut harness = Harness::builder()
        .with_size(size)
        .build_eframe(|creation_context| {
            let mut app = SculptLiteApp::new(creation_context, None);
            app.renderer_error = None;
            app
        });
    harness.run_steps(3);
    harness
}

fn load(harness: &mut Harness<'_, SculptLiteApp>) {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("tetrahedron.stl");
    std::fs::write(&path, TETRAHEDRON).unwrap();
    let context = harness.ctx.clone();
    harness
        .state_mut()
        .request_action(PendingAction::Import(path), &context);
    for _ in 0..500 {
        harness.step();
        if harness.state().document.is_some() && harness.state().background_task.is_none() {
            harness.run_steps(3);
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("the mesh did not load: {}", harness.state().status);
}

fn picture(harness: &mut Harness<'_, SculptLiteApp>, name: &str) {
    if let Some(folder) = std::env::var_os("SCULPT_LITE_PICTURES") {
        harness
            .render()
            .unwrap()
            .save(Path::new(&folder).join(format!("{name}.png")))
            .unwrap();
    }
}

#[test]
fn empty_window_offers_import_and_disables_mesh_actions() {
    let mut harness = harness(vec2(1280.0, 800.0));
    picture(&mut harness, "empty");
    harness.get_by_label("Import an STL mesh");
    assert!(
        !harness
            .get_by_label("Choose STL…")
            .accesskit_node()
            .is_disabled()
    );
    for label in ["Export As…", "Undo", "Redo", "Frame", "Orbit", "Fly"] {
        let node = harness.get_by_label(label);
        assert!(node.accesskit_node().is_disabled(), "{label}");
    }
}

#[test]
fn loaded_window_switches_cameras_and_asks_before_discarding() {
    let mut harness = harness(vec2(1280.0, 800.0));
    load(&mut harness);
    picture(&mut harness, "loaded");
    harness.get_by_label("Fly").click();
    harness.run_steps(3);
    assert_eq!(harness.state().camera.mode(), CameraMode::Fly);
    harness.set_size(vec2(900.0, 600.0));
    harness.run_steps(3);
    picture(&mut harness, "minimum");

    harness.get_by_label("Hide controls").click();
    harness.run_steps(3);
    assert!(!harness.state().show_quick_controls);

    harness.state_mut().pending_action = Some(PendingAction::Close);
    harness.run_steps(3);
    picture(&mut harness, "dialog");
    harness.get_by_label("Discard changes");
    harness.key_press(Key::Escape);
    harness.run_steps(3);
    assert!(harness.state().pending_action.is_none());
    assert!(harness.state().document.is_some());
}
