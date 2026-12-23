//! Headless UI tests. The test renderer has no depth buffer, so they run without the 3D viewport.
//! `SCULPT_LITE_PICTURES=<folder>` saves what the app looks like.

use std::{path::Path, time::Duration};

use eframe::{
    App as _,
    egui::{self, Key, Vec2, vec2},
};
use egui_kittest::{
    Harness,
    kittest::{NodeT, Queryable},
};

use super::{FileDialogTask, PendingAction, SculptLiteApp};
use crate::{
    camera::{CameraMode, FlyMovementMode, RotationMode},
    history::{HistoryEntry, LocalEdit, PositionChange},
};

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
    harness.get_by_label("Drop an STL mesh here");
    let imports: Vec<_> = harness.get_all_by_label("Import STL…").collect();
    assert_eq!(imports.len(), 2, "in the toolbar and on the start card");
    assert!(
        imports
            .iter()
            .all(|node| !node.accesskit_node().is_disabled())
    );
    for label in [
        "Export as…",
        "Undo",
        "Redo",
        "Frame",
        "Orbit",
        "Fly",
        "Upright",
        "Free",
    ] {
        let node = harness.get_by_label(label);
        assert!(node.accesskit_node().is_disabled(), "{label}");
    }
}

#[test]
fn loaded_window_switches_cameras_and_asks_before_discarding() {
    let mut harness = harness(vec2(1280.0, 800.0));
    load(&mut harness);
    picture(&mut harness, "loaded");
    harness.get_by_label("Free").click();
    harness.run_steps(3);
    assert_eq!(harness.state().camera.rotation_mode(), RotationMode::Free);
    picture(&mut harness, "free-rotation");
    harness.get_by_label("Fly").click();
    harness.run_steps(3);
    assert_eq!(harness.state().camera.mode(), CameraMode::Fly);
    harness.get_by_label("Free flight").click();
    harness.run_steps(3);
    assert_eq!(
        harness.state().camera.fly_movement_mode(),
        FlyMovementMode::Free
    );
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

#[test]
fn only_changes_that_an_stl_can_store_count_as_unsaved() {
    let mut harness = harness(vec2(1280.0, 800.0));
    load(&mut harness);
    let context = harness.ctx.clone();
    let app = harness.state_mut();
    let dirty = |app: &SculptLiteApp| app.document.as_ref().unwrap().dirty;
    app.edit_mask(true);
    assert!(app.history.can_undo());
    assert!(!dirty(app));
    app.undo(&context);
    app.redo(&context);
    assert!(!dirty(app));
    app.consume_sculpt_step(true, true);
    assert!(!dirty(app), "a rejected step changes nothing");

    let mesh = app.document.as_mut().unwrap().mesh.as_mut().unwrap();
    let before = mesh.positions[0];
    let after = before - glam::Vec3::splat(0.1);
    mesh.positions[0] = after;
    let change = PositionChange {
        vertex: 0,
        before,
        after,
    };
    app.history.record(HistoryEntry::Local(LocalEdit::new(
        vec![change],
        Vec::new(),
    )));
    app.undo(&context);
    assert!(dirty(app));
}

#[test]
fn export_does_not_replace_a_file_the_dialog_did_not_ask_about() {
    let mut harness = harness(vec2(1280.0, 800.0));
    load(&mut harness);
    let folder = tempfile::tempdir().unwrap();
    let existing = folder.path().join("model.stl");
    std::fs::write(&existing, "keep me").unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    sender.send(Some(folder.path().join("model"))).unwrap();
    harness.state_mut().file_dialog = Some(FileDialogTask::Export {
        receiver,
        after: None,
    });
    harness.run_steps(3);
    assert!(harness.state().background_task.is_none());
    assert!(harness.state().error.is_some());
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep me");
}

/// Presses the window's close button while the desktop does not draw the window, so only
/// `App::logic` runs. Returns whether the window closes.
fn closes_while_not_drawn(harness: &mut Harness<'_, SculptLiteApp>) -> bool {
    let mut input = egui::RawInput::default();
    input
        .viewports
        .entry(egui::ViewportId::ROOT)
        .or_default()
        .events
        .push(egui::ViewportEvent::Close);
    let ctx = harness.ctx.clone();
    let output = ctx.run_logic(&input, |ctx| {
        harness
            .state_mut()
            .logic(ctx, &mut eframe::Frame::_new_kittest());
    });
    !output
        .viewport_commands
        .get(&egui::ViewportId::ROOT)
        .is_some_and(|commands| commands.contains(&egui::ViewportCommand::CancelClose))
}

#[test]
fn closing_a_window_that_is_not_drawn_asks_about_unsaved_changes() {
    let mut harness = harness(vec2(1280.0, 800.0));
    load(&mut harness);
    assert!(closes_while_not_drawn(&mut harness));

    harness.state_mut().document.as_mut().unwrap().dirty = true;
    assert!(!closes_while_not_drawn(&mut harness));
    harness.run_steps(3);
    harness.get_by_label("Discard changes");
}
