use std::path::PathBuf;

use murmur_desktop_os::audio::{AudioInputDevice, list_input_devices};
use murmur_desktop_os::paste::copy_to_clipboard;
use murmur_desktop_os::permissions::{PlatformReadiness, check_platform_readiness, open_permission_settings};
use murmur_engine::{DictationContext, DictationOutput, LanguageMode};
use murmur_models::{PackInstallStatus, TransferProgress};
use murmur_postprocess::{DictionaryEntry, VoiceSnippet};
use murmur_store::{HistoryRecord, UsageStats};
use serde::Serialize;
use tauri::{AppHandle, Emitter, State};
use tauri_plugin_global_shortcut::GlobalShortcutExt;

use crate::state::{DesktopController, DesktopSettings, DictationStatusPayload};

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelPackView {
    pub id: String,
    pub name: String,
    pub format: String,
    pub languages: Vec<String>,
    pub language_labels: Vec<String>,
    pub gz_bytes: u64,
    pub raw_bytes: u64,
    pub approx_ram_mib: u32,
    pub status: PackInstallStatus,
    pub loaded_in_ram: bool,
}

#[tauri::command]
pub fn get_dictation_state(ctrl: State<'_, DesktopController>) -> DictationStatusPayload {
    ctrl.status_payload()
}

#[tauri::command]
pub fn start_dictation(
    app: AppHandle,
    ctrl: State<'_, DesktopController>,
    from_main_window: Option<bool>,
) -> Result<DictationStatusPayload, String> {
    ctrl.start_dictation(&app, from_main_window.unwrap_or(true))
}

#[tauri::command]
pub fn stop_dictation(
    app: AppHandle,
    ctrl: State<'_, DesktopController>,
) -> Result<Option<DictationOutput>, String> {
    ctrl.stop_dictation(&app)
}

#[tauri::command]
pub fn cancel_dictation(app: AppHandle, ctrl: State<'_, DesktopController>) {
    ctrl.cancel_dictation(&app);
}

#[tauri::command]
pub fn toggle_dictation(
    app: AppHandle,
    ctrl: State<'_, DesktopController>,
    from_main_window: Option<bool>,
) -> Result<String, String> {
    ctrl.toggle_dictation(&app, from_main_window.unwrap_or(true))
}

#[tauri::command]
pub fn transcribe_audio_file(
    ctrl: State<'_, DesktopController>,
    path: String,
    language: Option<String>,
) -> Result<DictationOutput, String> {
    let mut ctx = DictationContext::default();
    if let Some(lang) = language.filter(|l| !l.trim().is_empty() && !l.eq_ignore_ascii_case("auto")) {
        ctx.language_override = Some(LanguageMode::Fixed { language: lang });
    }
    ctrl.engine
        .transcribe_wav_file(PathBuf::from(path), ctx)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn list_microphones() -> Vec<AudioInputDevice> {
    list_input_devices()
}

#[tauri::command]
pub fn get_permissions() -> PlatformReadiness {
    check_platform_readiness()
}

#[tauri::command]
pub fn open_os_permission(permission_id: String) -> bool {
    open_permission_settings(&permission_id)
}

#[tauri::command]
pub fn get_ipc_endpoint(ctrl: State<'_, DesktopController>) -> String {
    ctrl.ipc_endpoint.display().to_string()
}

#[tauri::command]
pub fn list_models(ctrl: State<'_, DesktopController>) -> Vec<ModelPackView> {
    let manifest = ctrl.engine.manifest();
    let store = ctrl.engine.models().store();
    let loaded = ctrl.engine.models().loaded_pack_ids();

    manifest
        .packs
        .iter()
        .map(|p| {
            let status = store.pack_status(&p.id).unwrap_or(PackInstallStatus::NotInstalled);
            let language_labels = p
                .languages
                .iter()
                .map(|c| manifest.language_display_name(c).to_string())
                .collect();
            ModelPackView {
                id: p.id.clone(),
                name: p.name.clone(),
                format: p.format.clone(),
                languages: p.languages.clone(),
                language_labels,
                gz_bytes: p.gz_bytes,
                raw_bytes: p.raw_bytes,
                approx_ram_mib: p.approx_ram_mib,
                status,
                loaded_in_ram: loaded.iter().any(|id| id == &p.id),
            }
        })
        .collect()
}

#[tauri::command]
pub async fn prepare_model(
    app: AppHandle,
    ctrl: State<'_, DesktopController>,
    pack_id: String,
) -> Result<ModelPackView, String> {
    let models = ctrl.engine.models().clone();
    let pid = pack_id.clone();
    let app_ev = app.clone();

    tauri::async_runtime::spawn_blocking(move || -> Result<(), String> {
        let on_progress = |p: TransferProgress| {
            let _ = app_ev.emit(
                "murmur://model-progress",
                serde_json::json!({
                    "packId": pid,
                    "assetId": p.asset_id,
                    "stage": format!("{:?}", p.stage).to_lowercase(),
                    "bytesDone": p.bytes_done,
                    "bytesTotal": p.bytes_total,
                }),
            );
        };
        models
            .store()
            .ensure_core_assets(Some(&on_progress))
            .map_err(|e| e.to_string())?;
        models
            .store()
            .ensure_pack(&pid, Some(&on_progress))
            .map_err(|e| e.to_string())?;
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())??;

    list_models(ctrl)
        .into_iter()
        .find(|m| m.id == pack_id)
        .ok_or_else(|| format!("pack not found: {pack_id}"))
}

#[tauri::command]
pub fn delete_model(ctrl: State<'_, DesktopController>, pack_id: String) -> Result<bool, String> {
    ctrl.engine.models().unload_all();
    ctrl.engine
        .models()
        .store()
        .delete_pack(&pack_id)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn get_settings(ctrl: State<'_, DesktopController>) -> DesktopSettings {
    ctrl.get_settings()
}

#[tauri::command]
pub fn update_settings(
    app: AppHandle,
    ctrl: State<'_, DesktopController>,
    settings: DesktopSettings,
) -> Result<DesktopSettings, String> {
    let prev = ctrl.get_settings();
    let saved = ctrl.save_settings(settings)?;
    if prev.shortcut != saved.shortcut && !saved.shortcut.trim().is_empty() {
        let gs = app.global_shortcut();
        let _ = gs.unregister_all();
        let _ = gs.register(saved.shortcut.as_str());
    }
    Ok(saved)
}

#[tauri::command]
pub fn list_dictionary(ctrl: State<'_, DesktopController>) -> Result<Vec<DictionaryEntry>, String> {
    ctrl.engine.store().list_dictionary().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn upsert_dictionary(ctrl: State<'_, DesktopController>, entry: DictionaryEntry) -> Result<(), String> {
    ctrl.engine
        .store()
        .upsert_dictionary_entry(&entry)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn delete_dictionary(ctrl: State<'_, DesktopController>, canonical: String) -> Result<bool, String> {
    ctrl.engine
        .store()
        .delete_dictionary_entry(&canonical)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn list_snippets(ctrl: State<'_, DesktopController>) -> Result<Vec<VoiceSnippet>, String> {
    ctrl.engine.store().list_snippets().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn upsert_snippet(ctrl: State<'_, DesktopController>, snippet: VoiceSnippet) -> Result<(), String> {
    ctrl.engine
        .store()
        .upsert_snippet(&snippet)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn delete_snippet(ctrl: State<'_, DesktopController>, trigger: String) -> Result<bool, String> {
    ctrl.engine
        .store()
        .delete_snippet(&trigger)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn list_history(
    ctrl: State<'_, DesktopController>,
    limit: Option<usize>,
    offset: Option<usize>,
) -> Result<Vec<HistoryRecord>, String> {
    ctrl.engine
        .store()
        .list_history(limit.unwrap_or(50), offset.unwrap_or(0))
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn search_history(
    ctrl: State<'_, DesktopController>,
    query: String,
    limit: Option<usize>,
) -> Result<Vec<HistoryRecord>, String> {
    ctrl.engine
        .store()
        .search_history(&query, limit.unwrap_or(50))
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn delete_history(ctrl: State<'_, DesktopController>, id: i64) -> Result<bool, String> {
    ctrl.engine.store().delete_history(id).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn clear_history(ctrl: State<'_, DesktopController>) -> Result<usize, String> {
    ctrl.engine.store().clear_history().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn get_stats(ctrl: State<'_, DesktopController>) -> Result<UsageStats, String> {
    ctrl.engine.store().stats().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn copy_text(text: String) -> Result<(), String> {
    copy_to_clipboard(&text).map_err(|e| e.to_string())
}
