mod commands;
mod state;

use std::path::PathBuf;

use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Manager, WindowEvent};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

use crate::state::DesktopController;

fn discover_seed_dirs(app: &tauri::App) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    // 1. Bundled resources dir (for offline installers shipping core assets)
    if let Ok(res_dir) = app.path().resource_dir() {
        let candidate = res_dir.join("models");
        if candidate.is_dir() {
            dirs.push(candidate);
        }
    }
    // 2. Local development checkout `./models` or workspace root `../../../models`
    for rel in ["models", "../../../models", "../../models"] {
        let p = PathBuf::from(rel);
        if p.is_dir() {
            if let Ok(canon) = p.canonicalize() {
                if !dirs.contains(&canon) {
                    dirs.push(canon);
                }
            }
        }
    }
    dirs
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, _shortcut, event| {
                    let ctrl = app.state::<DesktopController>();
                    let prefs = ctrl.get_settings();
                    if prefs.trigger_mode == "push_to_talk" {
                        match event.state() {
                            ShortcutState::Pressed => {
                                let _ = ctrl.start_dictation(app, false);
                            }
                            ShortcutState::Released => {
                                let _ = ctrl.stop_dictation(app);
                            }
                        }
                    } else if event.state() == ShortcutState::Pressed {
                        let _ = ctrl.toggle_dictation(app, false);
                    }
                })
                .build(),
        )
        .setup(|app| {
            let data_dir = app
                .path()
                .app_data_dir()
                .unwrap_or_else(|_| PathBuf::from(".murmur"));
            let seed_dirs = discover_seed_dirs(app);
            let ctrl = DesktopController::init(data_dir, seed_dirs)?;
            let initial_shortcut = ctrl.get_settings().shortcut.clone();

            ctrl.start_ipc_server(app.handle().clone());
            app.manage(ctrl);

            // Register global hotkey (best-effort — Wayland users can also bind `murmur toggle`).
            if !initial_shortcut.trim().is_empty() {
                if let Err(e) = app.global_shortcut().register(initial_shortcut.as_str()) {
                    eprintln!(
                        "murmur-desktop: global shortcut `{initial_shortcut}` unavailable ({e}); use tray or `murmur toggle`"
                    );
                }
            }

            // Build system tray icon + menu.
            let toggle_item = MenuItem::with_id(app, "toggle", "Start / Stop Dictation", true, None::<&str>)?;
            let open_item = MenuItem::with_id(app, "open", "Open Murmur", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "Quit Murmur", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&toggle_item, &open_item, &quit_item])?;

            let mut tray_builder = TrayIconBuilder::new()
                .menu(&menu)
                .tooltip("Murmur — Offline Voice Dictation")
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "toggle" => {
                        let ctrl = app.state::<DesktopController>();
                        let _ = ctrl.toggle_dictation(app, false);
                    }
                    "open" => {
                        if let Some(w) = app.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                    }
                    "quit" => {
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app = tray.app_handle();
                        if let Some(w) = app.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            let _ = tray_builder.build(app);

            // Keep Murmur running quietly in the tray when the main Studio window is closed.
            if let Some(main_win) = app.get_webview_window("main") {
                let win_clone = main_win.clone();
                main_win.on_window_event(move |event| {
                    if let WindowEvent::CloseRequested { api, .. } = event {
                        api.prevent_close();
                        let _ = win_clone.hide();
                    }
                });
            }

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_dictation_state,
            commands::start_dictation,
            commands::stop_dictation,
            commands::cancel_dictation,
            commands::toggle_dictation,
            commands::transcribe_audio_file,
            commands::list_microphones,
            commands::get_permissions,
            commands::open_os_permission,
            commands::get_ipc_endpoint,
            commands::list_models,
            commands::prepare_model,
            commands::delete_model,
            commands::get_settings,
            commands::update_settings,
            commands::list_dictionary,
            commands::upsert_dictionary,
            commands::delete_dictionary,
            commands::list_snippets,
            commands::upsert_snippet,
            commands::delete_snippet,
            commands::list_history,
            commands::search_history,
            commands::delete_history,
            commands::clear_history,
            commands::get_stats,
            commands::copy_text,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Murmur Desktop");
}
