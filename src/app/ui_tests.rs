//! Headless UI tests. The test renderer has no depth buffer, so they run without the 3D viewport.
//! `SCULPT_LITE_PICTURES=<folder>` saves what the app looks like.

use std::{path::Path, time::Duration};

use eframe::{
    App as _,
    egui::{self, Key, Vec2, pos2, vec2},
};
use egui_kittest::{
    Harness,
    kittest::{NodeT, Queryable},
};

use super::{
    BackgroundTask, FileDialogTask, MeshBounds, PendingAction, Preview, SculptLiteApp, WorkMode,
};
use crate::{
    camera::{CameraMode, FlyMovementMode, RotationMode},
    history::{HistoryEntry, LocalEdit, PositionChange},
    look::Look,
    sculpt::SculptTool,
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

fn edit(harness: &mut Harness<'_, SculptLiteApp>) {
    harness.get_by_label("Edit").click();
    harness.run_steps(3);
    assert_eq!(harness.state().work_mode, WorkMode::Edit);
}

/// Positions and triangles, to compare meshes.
fn geometry(app: &SculptLiteApp) -> (Vec<glam::Vec3>, Vec<[u32; 3]>) {
    let mesh = app.document.as_ref().unwrap().mesh.as_ref().unwrap();
    (mesh.positions.clone(), mesh.triangles.clone())
}

/// Drags with the left button across the middle of the viewport.
fn drag(harness: &mut Harness<'_, SculptLiteApp>) {
    let start = pos2(770.0, 420.0);
    harness.hover_at(start);
    harness.drag_at(start);
    harness.run_steps(2);
    for step in 1..=6 {
        harness.hover_at(start + vec2(step as f32 * 8.0, 0.0));
        harness.run_steps(1);
    }
    harness.drop_at(start + vec2(48.0, 0.0));
    harness.run_steps(4);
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
fn empty_window_offers_open_and_disables_mesh_actions() {
    let mut harness = harness(vec2(1280.0, 800.0));
    picture(&mut harness, "empty");
    harness.get_by_label("Drop an STL mesh here");
    let imports: Vec<_> = harness.get_all_by_label("Open STL…").collect();
    assert_eq!(imports.len(), 2, "in the toolbar and on the start card");
    assert!(
        imports
            .iter()
            .all(|node| !node.accesskit_node().is_disabled())
    );
    for label in ["Edit", "Frame", "Orbit", "Fly", "Upright", "Free"] {
        let node = harness.get_by_label(label);
        assert!(node.accesskit_node().is_disabled(), "{label}");
    }
}

#[test]
fn a_file_opens_as_a_viewer_and_is_edited_only_on_request() {
    let mut harness = harness(vec2(1280.0, 800.0));
    load(&mut harness);
    picture(&mut harness, "view");
    for label in ["Invert brush (I)", "Undo", "Redo", "Export as…", "Done"] {
        assert!(harness.query_by_label(label).is_none(), "{label}");
    }
    harness.get_by_label("4 faces · 1.00 × 1.00 × 1.00");

    // Left-drag turns the view and tool shortcuts do nothing.
    let original = geometry(harness.state());
    let eye = |app: &SculptLiteApp| {
        let area = egui::Rect::from_min_size(egui::Pos2::ZERO, vec2(800.0, 600.0));
        app.camera.frame(area).unwrap().eye()
    };
    let before = eye(harness.state());
    drag(&mut harness);
    assert_ne!(eye(harness.state()), before);
    harness.key_press(Key::Num2);
    harness.run_steps(2);
    assert_eq!(harness.state().tool, SculptTool::Draw);
    assert_eq!(geometry(harness.state()), original);

    harness.key_press(Key::E);
    harness.run_steps(3);
    picture(&mut harness, "edit");
    harness.get_by_label("Invert brush (I)");
    let before = eye(harness.state());
    drag(&mut harness);
    assert_eq!(eye(harness.state()), before);
    let edited = geometry(harness.state());
    assert_ne!(edited, original);

    harness.get_by_label("Done").click();
    harness.run_steps(3);
    assert!(harness.query_by_label("Invert brush (I)").is_none());
    assert_eq!(geometry(harness.state()), edited);
    harness.get_by_label("Export as…");

    // The history is still there.
    edit(&mut harness);
    harness.get_by_label("Undo").click();
    harness.run_steps(3);
    assert_eq!(geometry(harness.state()), original);

    // Another file starts as a viewer again.
    harness.state_mut().document.as_mut().unwrap().dirty = false;
    load(&mut harness);
    assert_eq!(harness.state().work_mode, WorkMode::View);
}

#[test]
fn the_wheel_and_touchpad_pinches_zoom() {
    let mut harness = harness(vec2(1280.0, 800.0));
    load(&mut harness);
    harness.hover_at(pos2(770.0, 420.0));
    harness.run_steps(2);

    let wheel = |notches: f32, modifiers| egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: vec2(0.0, notches),
        phase: egui::TouchPhase::Move,
        modifiers,
        source: egui::MouseWheelSource::Unknown,
    };
    // Windows reports a pinch as a wheel with Ctrl.
    for (name, closer, farther) in [
        (
            "wheel",
            wheel(1.0, egui::Modifiers::NONE),
            wheel(-1.0, egui::Modifiers::NONE),
        ),
        (
            "Ctrl + wheel",
            wheel(1.0, egui::Modifiers::COMMAND),
            wheel(-1.0, egui::Modifiers::COMMAND),
        ),
        ("pinch", egui::Event::Zoom(1.25), egui::Event::Zoom(0.8)),
    ] {
        // The model is framed, so the view turns around its middle.
        let distance = |harness: &Harness<'_, SculptLiteApp>| {
            let area = egui::Rect::from_min_size(egui::Pos2::ZERO, vec2(800.0, 600.0));
            let eye = harness.state().camera.frame(area).unwrap().eye();
            eye.distance(glam::Vec3::splat(0.5))
        };
        let start = distance(&harness);
        harness.event(closer);
        harness.run_steps(30);
        let near = distance(&harness);
        assert!(near < start, "{name} zooms in: {start} to {near}");
        harness.event(farther);
        harness.run_steps(30);
        let back = distance(&harness);
        assert!((back / start - 1.0).abs() < 1.0e-3, "{name} zooms back out");
    }
}

#[test]
fn a_file_can_be_looked_at_while_it_is_still_loading() {
    let mut harness = harness(vec2(1280.0, 800.0));
    let task = |previewed| BackgroundTask::Import {
        path: "large.stl".into(),
        started: std::time::Instant::now(),
        previewed,
    };
    let bounds = MeshBounds::from_positions(&[glam::Vec3::ZERO, glam::Vec3::splat(20.0)]);
    let app = harness.state_mut();
    app.background_task = Some(task(true));
    let preview = Preview {
        bounds,
        face_count: 1_234_567,
        upload: None,
    };
    app.install_preview("large.stl".into(), preview);
    harness.run_steps(3);
    picture(&mut harness, "loading");
    harness.get_by_label("1,234,567 faces · 20.0 × 20.0 × 20.0");
    assert!(harness.get_by_label("Edit").accesskit_node().is_disabled());
    assert!(!harness.get_by_label("Frame").accesskit_node().is_disabled());
}

#[test]
fn every_look_can_be_chosen_with_the_mouse_and_the_keyboard() {
    let mut harness = harness(vec2(900.0, 600.0));
    load(&mut harness);
    for look in Look::ALL {
        harness.get_by_label(look.label()).click();
        harness.run_steps(3);
        assert_eq!(harness.state().look, look);
    }
    picture(&mut harness, "looks");
    for look in Look::ALL {
        harness.key_press(Key::L);
        harness.run_steps(3);
        assert_eq!(harness.state().look, look);
    }
    harness.get_by_label("Wireframe").click();
    harness.run_steps(3);
    assert!(harness.state().wireframe);
}

#[test]
fn the_top_bar_fits_the_smallest_window() {
    let mut harness = harness(vec2(900.0, 600.0));
    load(&mut harness);
    edit(&mut harness);
    harness.state_mut().camera.set_mode(CameraMode::Fly);
    harness.run_steps(3);
    let done = harness.get_by_label("Done").rect();
    assert!(done.right() <= 900.0, "{done}");
    let help = harness.get_by_label("Controls").rect();
    assert!(help.right() < done.left(), "{help} {done}");
    let last = harness.get_by_label("Free flight").rect();
    assert!(last.right() < help.left(), "{last} {help}");
}

#[test]
fn the_controls_only_open_on_request() {
    let mut harness = harness(vec2(900.0, 600.0));
    load(&mut harness);
    let title = "Controls & shortcuts";
    assert!(harness.query_by_label(title).is_none());

    harness.get_by_label("Controls").click();
    harness.run_steps(3);
    picture(&mut harness, "controls");
    let last = harness.get_by_label("Show these controls").rect();
    assert!(last.bottom() < 590.0, "{last}");
    // Shortcuts wait until the dialog is closed.
    harness.key_press(Key::O);
    harness.run_steps(3);
    assert!(!harness.state().camera.orthographic());
    harness.key_press(Key::Escape);
    harness.run_steps(3);
    assert!(harness.query_by_label(title).is_none());

    for open in [true, false] {
        harness.event(egui::Event::Text("?".to_owned()));
        harness.run_steps(3);
        assert_eq!(harness.query_by_label(title).is_some(), open);
    }
}

#[test]
fn orthographic_view_has_a_button_and_a_key_but_not_in_fly() {
    let mut harness = harness(vec2(900.0, 600.0));
    load(&mut harness);
    edit(&mut harness);
    harness.get_by_label("Orthographic").click();
    harness.run_steps(3);
    assert!(harness.state().camera.orthographic());
    picture(&mut harness, "orthographic");
    harness.key_press(Key::O);
    harness.run_steps(3);
    assert!(!harness.state().camera.orthographic());

    harness.state_mut().camera.set_mode(CameraMode::Fly);
    harness.run_steps(3);
    let button = harness.get_by_label("Orthographic");
    assert!(button.accesskit_node().is_disabled());
}

#[test]
fn loaded_window_switches_cameras_and_asks_before_discarding() {
    let mut harness = harness(vec2(1280.0, 800.0));
    load(&mut harness);
    edit(&mut harness);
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
