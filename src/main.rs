#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod camera;
mod history;
mod look;
mod mesh;
#[cfg(test)]
mod pictures;
mod renderer;
mod sculpt;
mod stl;
mod stroke;
mod theme;
mod ui;
mod voxel_remesh;

const ICON_BYTES: &[u8] = include_bytes!("../assets/sculpt-lite.png");

fn main() -> std::process::ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let initial_path = std::env::args_os().nth(1).map(std::path::PathBuf::from);
    match run(initial_path) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("SculptLite could not start: {error}");
            rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Error)
                .set_title("SculptLite could not start")
                .set_description(format!(
                    "{error}\n\nSculptLite needs a graphics driver with Vulkan, Metal, DirectX 12 \
                     or OpenGL ES 3."
                ))
                .show();
            std::process::ExitCode::FAILURE
        }
    }
}

fn run(initial_path: Option<std::path::PathBuf>) -> eframe::Result<()> {
    let icon = eframe::icon_data::from_png_bytes(ICON_BYTES)
        .expect("the bundled SculptLite icon must be a valid PNG");
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    let mut options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_app_id("sculpt-lite")
            .with_title("SculptLite")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([900.0, 600.0])
            .with_icon(icon),
        centered: true,
        renderer: eframe::Renderer::Wgpu,
        depth_buffer: renderer::REQUIRED_DEPTH_BITS,
        ..Default::default()
    };
    options.wgpu_options.wgpu_setup = setup.into();

    eframe::run_native(
        "SculptLite",
        options,
        Box::new(move |creation_context| {
            Ok(Box::new(app::SculptLiteApp::new(
                creation_context,
                initial_path,
            )))
        }),
    )
}
