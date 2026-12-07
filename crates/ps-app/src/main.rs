#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod datetime;
mod help;
mod history;
mod animation_ui;
mod annotate;
mod batch;
mod best_ui;
mod brush;
mod crash;
mod choose_ui;
mod derotation_ui;
mod dialog;
mod export_info;
mod identify_ui;
mod instrument;
mod mono_rgb_ui;
mod mosaic_ui;
mod naming;
mod panels;
mod prefs;
mod preprocess;
mod resize_ui;
mod smart_compare;
mod theme;
mod viewer;
mod widgets;
mod worker;

fn main() -> eframe::Result {
    crash::install();
    // The log the user can send when something goes wrong (see ps_core::log for where it is).
    if let Some(path) = ps_core::log::default_path()
        && ps_core::log::init(&path).is_ok()
    {
        ps_core::log::info("avvio", &format!("Planetary Studio {} su {} {}, {} core", env!("CARGO_PKG_VERSION"), std::env::consts::OS, std::env::consts::ARCH, std::thread::available_parallelism().map_or(0, |n| n.get())));
    }
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Planetary Studio")
            .with_inner_size([1400.0, 900.0])
            .with_min_inner_size([900.0, 600.0])
            .with_drag_and_drop(true)
            // Without this eframe swaps in its own default icon once the window opens.
            .with_icon(eframe::icon_data::from_png_bytes(include_bytes!("../../../packaging/icon_256.png")).expect("valid icon")),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native(
        "Planetary Studio",
        options,
        Box::new(|cc| {
            // A file passed on the command line (or via "Open with…") is opened at start-up.
            let initial_file = std::env::args_os().nth(1).map(Into::into);
            Ok(Box::new(app::PlanetaryStudio::new(cc, initial_file)))
        }),
    )
}
