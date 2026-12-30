use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use murmur_desktop_os::audio::MicCapture;
use murmur_desktop_os::context::{ActiveWindowInfo, capture_active_window};
use murmur_desktop_os::ipc::{ControlCommand, ControlResponse, ControlServer, default_ipc_endpoint};
use murmur_desktop_os::paste::{PasteOptions, copy_to_clipboard, inject_text};
use murmur_engine::{
    DictationContext, DictationEvent, DictationOutput, LanguageMode, LiveDictationHandle, MurmurConfig, MurmurEngine,
};
use murmur_postprocess::CleanupConfig;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition};

const SETTING_DESKTOP_PREFS: &str = "desktop_settings_v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopSettings {
    /// Global shortcut string parsed by `tauri-plugin-global-shortcut` (e.g. `Alt+Space`, `CommandOrControl+Shift+Space`).
    pub shortcut: String,
    /// `toggle` (hands-free press once to start/stop) or `push_to_talk` (hold to speak, release to paste).
    pub trigger_mode: String,
    /// Automatically paste transcript into the previously focused app when dictation stops.
    pub auto_paste: bool,
    /// Restore the user's previous clipboard contents after pasting.
    pub restore_clipboard: bool,
    /// Show the floating HUD capsule while dictating.
    pub show_hud: bool,
    /// Selected microphone device ID (`"default"` uses OS default).
    pub microphone_id: String,
    /// Theme preference (`"system"`, `"light"`, `"dark"`).
    pub theme: String,
    /// Language mode (`Auto` with optional candidates, or `Fixed`).
    pub language_mode: LanguageMode,
    /// Tier 1 offline cleanup preferences.
    pub remove_fillers: bool,
    pub collapse_stutters: bool,
    pub enable_voice_commands: bool,
    pub chat_drop_trailing_period: bool,
    /// Strict offline mode (disables network model downloads).
    pub offline_only: bool,
}

impl Default for DesktopSettings {
    fn default() -> Self {
        Self {
            shortcut: default_shortcut().to_string(),
            trigger_mode: "toggle".to_string(),
            auto_paste: true,
            restore_clipboard: true,
            show_hud: true,
            microphone_id: "default".to_string(),
            theme: "system".to_string(),
            language_mode: LanguageMode::Auto {
                candidates: Vec::new(),
            },
            remove_fillers: true,
            collapse_stutters: true,
            enable_voice_commands: true,
            chat_drop_trailing_period: true,
            offline_only: false,
        }
    }
}

fn default_shortcut() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "Alt+Space"
    }
    #[cfg(target_os = "windows")]
    {
        "Alt+Space"
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        "Super+Shift+Space"
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DictationStatusPayload {
    pub state: String,
    pub language: Option<String>,
    pub pack_id: Option<String>,
    pub active_app: Option<String>,
    pub window_title: Option<String>,
}

struct LiveSessionBox {
    mic: MicCapture,
    handle: Arc<Mutex<Option<LiveDictationHandle>>>,
    active_window: ActiveWindowInfo,
    auto_paste: bool,
    restore_clipboard: bool,
    started_from_main_window: bool,
}

pub struct DesktopController {
    pub engine: Arc<MurmurEngine>,
    pub settings: Mutex<DesktopSettings>,
    active: Mutex<Option<LiveSessionBox>>,
    ipc_server: Mutex<Option<ControlServer>>,
    pub ipc_endpoint: PathBuf,
}

impl DesktopController {
    pub fn init(data_dir: PathBuf, seed_dirs: Vec<PathBuf>) -> Result<Self, String> {
        let mut cfg = MurmurConfig::new(data_dir.join("models"));
        cfg.db_path = Some(data_dir.join("murmur.db"));
        cfg.seed_dirs = seed_dirs;

        let engine = Arc::new(MurmurEngine::new(cfg).map_err(|e| e.to_string())?);
        let settings: DesktopSettings = engine
            .store()
            .get_setting(SETTING_DESKTOP_PREFS)
            .ok()
            .flatten()
            .unwrap_or_default();

        apply_settings_to_engine(&engine, &settings);

        Ok(Self {
            engine,
            settings: Mutex::new(settings),
            active: Mutex::new(None),
            ipc_server: Mutex::new(None),
            ipc_endpoint: default_ipc_endpoint(),
        })
    }

    pub fn is_listening(&self) -> bool {
        self.active.lock().unwrap().is_some()
    }

    pub fn status_payload(&self) -> DictationStatusPayload {
        let guard = self.active.lock().unwrap();
        match guard.as_ref() {
            Some(s) => DictationStatusPayload {
                state: "listening".into(),
                language: None,
                pack_id: None,
                active_app: s.active_window.app_id.clone(),
                window_title: s.active_window.window_title.clone(),
            },
            None => DictationStatusPayload {
                state: "idle".into(),
                language: None,
                pack_id: None,
                active_app: None,
                window_title: None,
            },
        }
    }

    pub fn get_settings(&self) -> DesktopSettings {
        self.settings.lock().unwrap().clone()
    }

    pub fn save_settings(&self, next: DesktopSettings) -> Result<DesktopSettings, String> {
        apply_settings_to_engine(&self.engine, &next);
        self.engine
            .store()
            .set_setting(SETTING_DESKTOP_PREFS, &next)
            .map_err(|e| e.to_string())?;
        *self.settings.lock().unwrap() = next.clone();
        Ok(next)
    }

    pub fn start_ipc_server(&self, app: AppHandle) {
        let ep = self.ipc_endpoint.clone();
        let app_c = app.clone();
        match ControlServer::start(ep, move |cmd| handle_ipc_command(&app_c, cmd)) {
            Ok(server) => {
                *self.ipc_server.lock().unwrap() = Some(server);
            }
            Err(e) => {
                eprintln!("murmur-desktop: failed to start local IPC server: {e}");
            }
        }
    }

    pub fn start_dictation(&self, app: &AppHandle, from_main_window: bool) -> Result<DictationStatusPayload, String> {
        if self.is_listening() {
            return Ok(self.status_payload());
        }

        let prefs = self.get_settings();
        let active_window = if from_main_window {
            ActiveWindowInfo::default()
        } else {
            capture_active_window()
        };
        let context: DictationContext = active_window.clone().into_dictation_context();

        let shared_handle: Arc<Mutex<Option<LiveDictationHandle>>> = Arc::new(Mutex::new(None));
        let cb_handle = Arc::clone(&shared_handle);

        let mic_id = if prefs.microphone_id == "default" {
            None
        } else {
            Some(prefs.microphone_id.as_str())
        };

        let mic = MicCapture::start(mic_id, move |samples| {
            if let Ok(guard) = cb_handle.try_lock() {
                if let Some(ref h) = *guard {
                    let _ = h.push_f32(samples);
                }
            }
        })
        .map_err(|e| e.to_string())?;

        let app_ev = app.clone();
        let win_app = active_window.app_id.clone();
        let win_title = active_window.window_title.clone();
        let event_cb = Arc::new(move |ev: DictationEvent| match ev {
            DictationEvent::Listening { language, pack_id } => {
                let _ = app_ev.emit(
                    "murmur://state",
                    DictationStatusPayload {
                        state: "listening".into(),
                        language: Some(language),
                        pack_id: Some(pack_id),
                        active_app: win_app.clone(),
                        window_title: win_title.clone(),
                    },
                );
            }
            DictationEvent::AudioLevel { rms, dbfs, normalized } => {
                let _ = app_ev.emit(
                    "murmur://audio-level",
                    serde_json::json!({ "rms": rms, "dbfs": dbfs, "normalized": normalized }),
                );
            }
            DictationEvent::LanguageSwitched {
                from,
                to,
                pack_id,
                confidence,
            } => {
                let _ = app_ev.emit(
                    "murmur://language-switched",
                    serde_json::json!({
                        "from": from,
                        "to": to,
                        "packId": pack_id,
                        "confidence": confidence,
                    }),
                );
            }
            DictationEvent::Partial { committed, open, tail } => {
                let _ = app_ev.emit(
                    "murmur://partial",
                    serde_json::json!({ "committed": committed, "open": open, "tail": tail }),
                );
            }
            DictationEvent::Error { message } => {
                let _ = app_ev.emit("murmur://error", serde_json::json!({ "message": message }));
            }
            _ => {}
        });

        let session = self
            .engine
            .start_session(context, mic.sample_rate, mic.channels, Some(event_cb))
            .map_err(|e| e.to_string())?;

        *shared_handle.lock().unwrap() = Some(session);

        *self.active.lock().unwrap() = Some(LiveSessionBox {
            mic,
            handle: shared_handle,
            active_window: active_window.clone(),
            auto_paste: prefs.auto_paste,
            restore_clipboard: prefs.restore_clipboard,
            started_from_main_window: from_main_window,
        });

        if prefs.show_hud {
            show_hud_window(app);
        }

        Ok(self.status_payload())
    }

    pub fn stop_dictation(&self, app: &AppHandle) -> Result<Option<DictationOutput>, String> {
        let Some(live) = self.active.lock().unwrap().take() else {
            return Ok(None);
        };

        // Stop mic capture first so no more callbacks race on `handle`.
        live.mic.stop();
        drop(live.mic);

        let _ = app.emit(
            "murmur://state",
            DictationStatusPayload {
                state: "finalizing".into(),
                language: None,
                pack_id: None,
                active_app: live.active_window.app_id.clone(),
                window_title: live.active_window.window_title.clone(),
            },
        );

        let handle = live.handle.lock().unwrap().take();
        let output = match handle {
            Some(h) => h.finish().map_err(|e| e.to_string())?,
            None => {
                hide_hud_window(app);
                return Ok(None);
            }
        };

        hide_hud_window(app);

        // Auto-paste into external active app if triggered globally (outside Murmur main window).
        if live.auto_paste && !live.started_from_main_window && !output.clean_text.is_empty() {
            let paste_opts = PasteOptions {
                restore_clipboard: live.restore_clipboard,
                ..Default::default()
            };
            if let Err(e) = inject_text(&output.clean_text, &live.active_window, paste_opts) {
                // Always keep transcript safe on clipboard if paste helper is missing.
                let _ = copy_to_clipboard(&output.clean_text);
                let _ = app.emit(
                    "murmur://error",
                    serde_json::json!({ "message": format!("Copied to clipboard (auto-paste fallback): {e}") }),
                );
            }
        }

        let _ = app.emit("murmur://completed", &output);
        let _ = app.emit("murmur://state", self.status_payload());
        Ok(Some(output))
    }

    pub fn cancel_dictation(&self, app: &AppHandle) {
        if let Some(live) = self.active.lock().unwrap().take() {
            live.mic.stop();
            drop(live.mic);
            if let Some(h) = live.handle.lock().unwrap().take() {
                h.cancel();
            }
        }
        hide_hud_window(app);
        let _ = app.emit("murmur://state", self.status_payload());
    }

    pub fn toggle_dictation(&self, app: &AppHandle, from_main_window: bool) -> Result<String, String> {
        if self.is_listening() {
            self.stop_dictation(app)?;
            Ok("idle".into())
        } else {
            self.start_dictation(app, from_main_window)?;
            Ok("listening".into())
        }
    }
}

fn apply_settings_to_engine(engine: &MurmurEngine, prefs: &DesktopSettings) {
    engine.update_config(|cfg| {
        cfg.language_mode = prefs.language_mode.clone();
        cfg.allow_model_download = !prefs.offline_only;
        cfg.cleanup = CleanupConfig {
            remove_fillers: prefs.remove_fillers,
            collapse_stutters: prefs.collapse_stutters,
            enable_voice_commands: prefs.enable_voice_commands,
            chat_drop_trailing_period: prefs.chat_drop_trailing_period,
            ..cfg.cleanup.clone()
        };
    });
}

fn handle_ipc_command(app: &AppHandle, cmd: ControlCommand) -> ControlResponse {
    let ctrl = app.state::<DesktopController>();
    match cmd {
        ControlCommand::Toggle => match ctrl.toggle_dictation(app, false) {
            Ok(state) => ControlResponse {
                ok: true,
                state,
                message: "toggled dictation".into(),
            },
            Err(e) => ControlResponse {
                ok: false,
                state: "error".into(),
                message: e,
            },
        },
        ControlCommand::Start => match ctrl.start_dictation(app, false) {
            Ok(p) => ControlResponse {
                ok: true,
                state: p.state,
                message: "listening".into(),
            },
            Err(e) => ControlResponse {
                ok: false,
                state: "error".into(),
                message: e,
            },
        },
        ControlCommand::Stop => match ctrl.stop_dictation(app) {
            Ok(Some(out)) => ControlResponse {
                ok: true,
                state: "idle".into(),
                message: out.clean_text,
            },
            Ok(None) => ControlResponse {
                ok: true,
                state: "idle".into(),
                message: "not listening".into(),
            },
            Err(e) => ControlResponse {
                ok: false,
                state: "error".into(),
                message: e,
            },
        },
        ControlCommand::Cancel => {
            ctrl.cancel_dictation(app);
            ControlResponse {
                ok: true,
                state: "idle".into(),
                message: "cancelled".into(),
            }
        }
        ControlCommand::Status => {
            let p = ctrl.status_payload();
            ControlResponse {
                ok: true,
                state: p.state,
                message: "Murmur Desktop running".into(),
            }
        }
        ControlCommand::ShowMain => {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.show();
                let _ = win.set_focus();
            }
            ControlResponse {
                ok: true,
                state: ctrl.status_payload().state,
                message: "main window shown".into(),
            }
        }
    }
}

pub fn show_hud_window(app: &AppHandle) {
    if let Some(hud) = app.get_webview_window("hud") {
        // Position bottom-center above the dock/taskbar on the primary monitor.
        if let Ok(Some(monitor)) = hud.primary_monitor() {
            let m_size = monitor.size();
            let m_pos = monitor.position();
            let hud_w = 360i32;
            let hud_h = 76i32;
            let x = m_pos.x + (m_size.width as i32 - hud_w) / 2;
            let y = m_pos.y + m_size.height as i32 - hud_h - 68;
            let _ = hud.set_position(PhysicalPosition::new(x, y));
        }
        let _ = hud.show();
    }
}

pub fn hide_hud_window(app: &AppHandle) {
    if let Some(hud) = app.get_webview_window("hud") {
        let _ = hud.hide();
    }
}
