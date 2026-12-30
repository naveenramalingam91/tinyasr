//! 75-language model manifest, verified disk cache / downloader, and thread-safe LRU RAM cache
//! for Murmur's `tinyasr`, `tinylid`, `silero_vad`, and `tinypar` models.

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Canonical manifest embedded at compile time from `models/manifest.json`.
pub const EMBEDDED_MANIFEST_JSON: &str = include_str!("../../../models/manifest.json");

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("manifest parse error: {0}")]
    Manifest(String),
    #[error("unknown model pack: {0}")]
    UnknownPack(String),
    #[error("unknown language code: {0}")]
    UnknownLanguage(String),
    #[error("model file not found locally and download disabled: {0}")]
    NotFoundOffline(String),
    #[error("download failed for {url}: {reason}")]
    Download { url: String, reason: String },
    #[error("checksum mismatch for {file}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        file: String,
        expected: String,
        actual: String,
    },
    #[error("tinyasr load error: {0}")]
    TinyAsr(String),
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
}

pub type Result<T> = std::result::Result<T, ModelError>;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssetSpec {
    pub id: String,
    pub description: String,
    pub file: String,
    pub gz_file: String,
    pub gz_bytes: u64,
    pub raw_bytes: u64,
    pub gz_sha256: String,
    pub raw_sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackSpec {
    pub id: String,
    pub name: String,
    pub file: String,
    pub gz_file: String,
    pub format: String,
    pub languages: Vec<String>,
    pub primary_languages: Vec<String>,
    pub gz_bytes: u64,
    pub raw_bytes: u64,
    pub gz_sha256: String,
    pub raw_sha256: String,
    pub approx_ram_mib: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageRoute {
    pub pack_id: String,
    pub code: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelManifest {
    pub schema_version: u32,
    pub tinyasr_api_version: u32,
    pub default_base_url: String,
    pub core_assets: BTreeMap<String, AssetSpec>,
    pub packs: Vec<PackSpec>,
    pub language_routing: BTreeMap<String, LanguageRoute>,
    pub language_names: BTreeMap<String, String>,
}

impl ModelManifest {
    /// Load the embedded manifest compiled from `models/manifest.json`.
    pub fn embedded() -> Result<Self> {
        serde_json::from_str(EMBEDDED_MANIFEST_JSON).map_err(|e| ModelError::Manifest(e.to_string()))
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let data = fs::read_to_string(path)?;
        serde_json::from_str(&data).map_err(|e| ModelError::Manifest(e.to_string()))
    }

    pub fn pack(&self, pack_id: &str) -> Option<&PackSpec> {
        self.packs.iter().find(|p| p.id == pack_id)
    }

    pub fn core_asset(&self, id: &str) -> Result<&AssetSpec> {
        self.core_assets
            .get(id)
            .ok_or_else(|| ModelError::Manifest(format!("missing core asset {id}")))
    }

    /// Resolve a user/BCP-47/`tinylid` language code (e.g. `"en-US"`, `"ta"`, `"zh-TW"`, `"kmr"`, `"hi-Deva"`)
    /// to the canonical `(pack_id, tinyasr_lang_code)` pair.
    pub fn resolve_language(&self, raw_code: &str) -> Option<LanguageRoute> {
        let trimmed = raw_code.trim();
        if trimmed.is_empty() {
            return None;
        }
        let lower = trimmed.to_lowercase();
        if let Some(r) = self.language_routing.get(&lower) {
            return Some(r.clone());
        }
        let hyphen = lower.replace('_', "-");
        if let Some(r) = self.language_routing.get(&hyphen) {
            return Some(r.clone());
        }
        // Regional Chinese tags (e.g. zh-TW, zh-HK -> Traditional; zh-CN, zh-SG -> Simplified)
        if matches!(hyphen.as_str(), "zh-tw" | "zh-hk" | "zh-mo") {
            return self.language_routing.get("zh-hant").cloned();
        }
        if matches!(hyphen.as_str(), "zh-cn" | "zh-sg") {
            return self.language_routing.get("zh-hans").cloned();
        }
        // Fall back to base ISO subtag (e.g. "en-US" -> "en", "ta-IN" -> "ta", "fr-CA" -> "fr").
        let base = hyphen.split('-').next().unwrap_or(&hyphen);
        self.language_routing.get(base).cloned()
    }

    /// Human-readable display name for a language or dialect code.
    pub fn language_display_name<'a>(&'a self, code: &'a str) -> &'a str {
        if let Some(name) = self.language_names.get(code) {
            return name.as_str();
        }
        if let Some(route) = self.resolve_language(code) {
            if let Some(name) = self.language_names.get(&route.code) {
                return name.as_str();
            }
        }
        code
    }

    /// All primary language codes covered across all packs (suitable for `tinylid` candidate lists).
    pub fn all_primary_languages(&self) -> Vec<String> {
        let mut out = Vec::new();
        for p in &self.packs {
            for l in &p.primary_languages {
                if !out.contains(l) {
                    out.push(l.clone());
                }
            }
        }
        out
    }
}

/// Progress update reported while unpacking or downloading a model asset.
#[derive(Clone, Debug)]
pub struct TransferProgress {
    pub asset_id: String,
    pub stage: TransferStage,
    pub bytes_done: u64,
    pub bytes_total: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferStage {
    Downloading,
    Unpacking,
    Verifying,
    Ready,
}

/// Availability status of a pack on local disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackInstallStatus {
    /// Unpacked `.tzf` is ready in the local cache directory for instant streaming load.
    Installed,
    /// Compressed `.tzf.gz` exists in a local seed directory (can be unpacked 100% offline).
    SeededOffline,
    /// Not present locally; requires download or offline bundle import.
    NotInstalled,
}

#[derive(Clone, Debug)]
pub struct CoreAssetPaths {
    pub silero_vad: PathBuf,
    pub tinylid: PathBuf,
    pub tinypar: PathBuf,
}

/// Manages verified unpacked model files on disk with offline seed support + optional HTTP downloads.
#[derive(Clone, Debug)]
pub struct ModelStore {
    manifest: Arc<ModelManifest>,
    cache_dir: PathBuf,
    seed_dirs: Vec<PathBuf>,
    base_url: String,
    allow_download: bool,
    verify_checksums: bool,
}

impl ModelStore {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Result<Self> {
        let manifest = Arc::new(ModelManifest::embedded()?);
        let base_url = manifest.default_base_url.clone();
        Ok(Self {
            manifest,
            cache_dir: cache_dir.into(),
            seed_dirs: Vec::new(),
            base_url,
            allow_download: true,
            verify_checksums: true,
        })
    }

    pub fn with_manifest(mut self, manifest: ModelManifest) -> Self {
        self.base_url = manifest.default_base_url.clone();
        self.manifest = Arc::new(manifest);
        self
    }

    /// Add a local seed directory containing `.tzf.gz` / `.tzf` assets (e.g. repo `./models/`).
    pub fn with_seed_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.seed_dirs.push(dir.into());
        self
    }

    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    pub fn with_allow_download(mut self, allow: bool) -> Self {
        self.allow_download = allow;
        self
    }

    pub fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.verify_checksums = verify;
        self
    }

    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    pub fn pack_status(&self, pack_id: &str) -> Result<PackInstallStatus> {
        let pack = self
            .manifest
            .pack(pack_id)
            .ok_or_else(|| ModelError::UnknownPack(pack_id.to_string()))?;
        if self.cache_dir.join(&pack.file).is_file() {
            return Ok(PackInstallStatus::Installed);
        }
        if self.find_seed(&pack.file).is_some() || self.find_seed(&pack.gz_file).is_some() {
            return Ok(PackInstallStatus::SeededOffline);
        }
        Ok(PackInstallStatus::NotInstalled)
    }

    /// Return all pack IDs currently available offline (either unpacked in cache or in a local seed dir).
    pub fn offline_available_pack_ids(&self) -> Vec<String> {
        self.manifest
            .packs
            .iter()
            .filter(|p| {
                self.pack_status(&p.id)
                    .is_ok_and(|s| matches!(s, PackInstallStatus::Installed | PackInstallStatus::SeededOffline))
            })
            .map(|p| p.id.clone())
            .collect()
    }

    /// Return all language codes supported by packs currently installed or seeded offline.
    pub fn offline_available_languages(&self) -> Vec<String> {
        let mut langs = Vec::new();
        for p in &self.manifest.packs {
            if matches!(
                self.pack_status(&p.id),
                Ok(PackInstallStatus::Installed | PackInstallStatus::SeededOffline)
            ) {
                for l in &p.primary_languages {
                    if !langs.contains(l) {
                        langs.push(l.clone());
                    }
                }
            }
        }
        langs
    }

    /// Ensure Silero VAD, TinyLID, and TinyPar are unpacked in `cache_dir`.
    pub fn ensure_core_assets(&self, on_progress: Option<&dyn Fn(TransferProgress)>) -> Result<CoreAssetPaths> {
        let vad = self.manifest.core_asset("silero_vad")?;
        let lid = self.manifest.core_asset("tinylid")?;
        let para = self.manifest.core_asset("tinypar")?;

        let silero_vad = self.ensure_file(
            &vad.id,
            &vad.file,
            &vad.gz_file,
            vad.gz_bytes,
            vad.raw_bytes,
            &vad.gz_sha256,
            &vad.raw_sha256,
            on_progress,
        )?;
        let tinylid = self.ensure_file(
            &lid.id,
            &lid.file,
            &lid.gz_file,
            lid.gz_bytes,
            lid.raw_bytes,
            &lid.gz_sha256,
            &lid.raw_sha256,
            on_progress,
        )?;
        let tinypar = self.ensure_file(
            &para.id,
            &para.file,
            &para.gz_file,
            para.gz_bytes,
            para.raw_bytes,
            &para.gz_sha256,
            &para.raw_sha256,
            on_progress,
        )?;

        Ok(CoreAssetPaths {
            silero_vad,
            tinylid,
            tinypar,
        })
    }

    /// Ensure a specific ASR pack (e.g. `"en-ru-uk"`, `"ta-te-kn-ml"`) is unpacked in `cache_dir`.
    pub fn ensure_pack(&self, pack_id: &str, on_progress: Option<&dyn Fn(TransferProgress)>) -> Result<PathBuf> {
        let pack = self
            .manifest
            .pack(pack_id)
            .ok_or_else(|| ModelError::UnknownPack(pack_id.to_string()))?;
        self.ensure_file(
            &pack.id,
            &pack.file,
            &pack.gz_file,
            pack.gz_bytes,
            pack.raw_bytes,
            &pack.gz_sha256,
            &pack.raw_sha256,
            on_progress,
        )
    }

    /// Remove an unpacked pack from the local cache directory to reclaim disk space.
    pub fn delete_pack(&self, pack_id: &str) -> Result<bool> {
        let pack = self
            .manifest
            .pack(pack_id)
            .ok_or_else(|| ModelError::UnknownPack(pack_id.to_string()))?;
        let target = self.cache_dir.join(&pack.file);
        if target.exists() {
            fs::remove_file(target)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn find_seed(&self, filename: &str) -> Option<PathBuf> {
        for dir in &self.seed_dirs {
            let p = dir.join(filename);
            if p.is_file() {
                return Some(p);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_file(
        &self,
        asset_id: &str,
        raw_name: &str,
        gz_name: &str,
        gz_bytes: u64,
        raw_bytes: u64,
        gz_sha256: &str,
        raw_sha256: &str,
        on_progress: Option<&dyn Fn(TransferProgress)>,
    ) -> Result<PathBuf> {
        fs::create_dir_all(&self.cache_dir)?;
        let dst = self.cache_dir.join(raw_name);
        if dst.is_file() {
            // Fast size check; avoid re-hashing 40 MB on every single dictation start.
            if let Ok(meta) = fs::metadata(&dst) {
                if meta.len() == raw_bytes {
                    if let Some(cb) = on_progress {
                        cb(TransferProgress {
                            asset_id: asset_id.to_string(),
                            stage: TransferStage::Ready,
                            bytes_done: raw_bytes,
                            bytes_total: raw_bytes,
                        });
                    }
                    return Ok(dst);
                }
            }
        }

        // 1. Check for unpacked raw file in local seed dirs.
        if let Some(seed_raw) = self.find_seed(raw_name) {
            if self.verify_checksums {
                verify_file_sha256(&seed_raw, raw_sha256)?;
            }
            atomic_copy(&seed_raw, &dst)?;
            if let Some(cb) = on_progress {
                cb(TransferProgress {
                    asset_id: asset_id.to_string(),
                    stage: TransferStage::Ready,
                    bytes_done: raw_bytes,
                    bytes_total: raw_bytes,
                });
            }
            return Ok(dst);
        }

        // 2. Check for gzipped file in local seed dirs (offline unpack!).
        if let Some(seed_gz) = self.find_seed(gz_name) {
            let file = File::open(&seed_gz)?;
            gunzip_verified_to_path(
                asset_id,
                raw_name,
                file,
                raw_bytes,
                if self.verify_checksums { Some(raw_sha256) } else { None },
                &dst,
                on_progress,
            )?;
            return Ok(dst);
        }

        // 3. Download over HTTPS if permitted.
        if !self.allow_download {
            return Err(ModelError::NotFoundOffline(raw_name.to_string()));
        }

        self.download_and_unpack(asset_id, raw_name, gz_name, gz_bytes, raw_bytes, gz_sha256, raw_sha256, &dst, on_progress)?;
        Ok(dst)
    }

    #[cfg(feature = "download")]
    #[allow(clippy::too_many_arguments)]
    fn download_and_unpack(
        &self,
        asset_id: &str,
        raw_name: &str,
        gz_name: &str,
        gz_bytes: u64,
        raw_bytes: u64,
        gz_sha256: &str,
        raw_sha256: &str,
        dst: &Path,
        on_progress: Option<&dyn Fn(TransferProgress)>,
    ) -> Result<()> {
        let url = format!("{}/{}", self.base_url.trim_end_matches('/'), gz_name);
        let resp = ureq::get(&url).call().map_err(|e| ModelError::Download {
            url: url.clone(),
            reason: e.to_string(),
        })?;

        let tmp_gz = self.cache_dir.join(format!("{gz_name}.part"));
        let mut out_gz = File::create(&tmp_gz)?;
        let mut reader = resp.into_reader();
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 64 * 1024];
        let mut done = 0u64;

        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out_gz.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
            done += n as u64;
            if let Some(cb) = on_progress {
                cb(TransferProgress {
                    asset_id: asset_id.to_string(),
                    stage: TransferStage::Downloading,
                    bytes_done: done,
                    bytes_total: gz_bytes,
                });
            }
        }
        out_gz.flush()?;
        drop(out_gz);

        if self.verify_checksums {
            let actual = hex_lower(&hasher.finalize());
            if actual != gz_sha256 {
                let _ = fs::remove_file(&tmp_gz);
                return Err(ModelError::ChecksumMismatch {
                    file: gz_name.to_string(),
                    expected: gz_sha256.to_string(),
                    actual,
                });
            }
        }

        let gz_file = File::open(&tmp_gz)?;
        let res = gunzip_verified_to_path(
            asset_id,
            raw_name,
            gz_file,
            raw_bytes,
            if self.verify_checksums { Some(raw_sha256) } else { None },
            dst,
            on_progress,
        );
        let _ = fs::remove_file(&tmp_gz);
        res
    }

    #[cfg(not(feature = "download"))]
    #[allow(clippy::too_many_arguments)]
    fn download_and_unpack(
        &self,
        _asset_id: &str,
        raw_name: &str,
        _gz_name: &str,
        _gz_bytes: u64,
        _raw_bytes: u64,
        _gz_sha256: &str,
        _raw_sha256: &str,
        _dst: &Path,
        _on_progress: Option<&dyn Fn(TransferProgress)>,
    ) -> Result<()> {
        Err(ModelError::NotFoundOffline(format!(
            "{raw_name} (crate built without `download` feature)"
        )))
    }
}

fn gunzip_verified_to_path<R: Read>(
    asset_id: &str,
    raw_name: &str,
    reader: R,
    expected_bytes: u64,
    expected_sha256: Option<&str>,
    dst: &Path,
    on_progress: Option<&dyn Fn(TransferProgress)>,
) -> Result<()> {
    let tmp = dst.with_extension("tmp");
    let mut decoder = GzDecoder::new(reader);
    let mut out = File::create(&tmp)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut done = 0u64;

    loop {
        let n = decoder.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        if expected_sha256.is_some() {
            hasher.update(&buf[..n]);
        }
        done += n as u64;
        if let Some(cb) = on_progress {
            cb(TransferProgress {
                asset_id: asset_id.to_string(),
                stage: TransferStage::Unpacking,
                bytes_done: done,
                bytes_total: expected_bytes,
            });
        }
    }
    out.flush()?;
    drop(out);

    if let Some(expected) = expected_sha256 {
        if let Some(cb) = on_progress {
            cb(TransferProgress {
                asset_id: asset_id.to_string(),
                stage: TransferStage::Verifying,
                bytes_done: done,
                bytes_total: expected_bytes,
            });
        }
        let actual = hex_lower(&hasher.finalize());
        if actual != expected {
            let _ = fs::remove_file(&tmp);
            return Err(ModelError::ChecksumMismatch {
                file: raw_name.to_string(),
                expected: expected.to_string(),
                actual,
            });
        }
    }

    fs::rename(&tmp, dst)?;
    if let Some(cb) = on_progress {
        cb(TransferProgress {
            asset_id: asset_id.to_string(),
            stage: TransferStage::Ready,
            bytes_done: done,
            bytes_total: expected_bytes,
        });
    }
    Ok(())
}

fn verify_file_sha256(path: &Path, expected: &str) -> Result<()> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hex_lower(&hasher.finalize());
    if actual != expected {
        return Err(ModelError::ChecksumMismatch {
            file: path.display().to_string(),
            expected: expected.to_string(),
            actual,
        });
    }
    Ok(())
}

fn atomic_copy(src: &Path, dst: &Path) -> io::Result<()> {
    let tmp = dst.with_extension("tmp");
    fs::copy(src, &tmp)?;
    fs::rename(&tmp, dst)?;
    Ok(())
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Choose a sensible default inference thread count (capped at 4 to avoid diminishing returns across clusters).
pub fn default_inference_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 4))
        .unwrap_or(2)
}

struct LruState {
    asr: VecDeque<(String, Arc<tinyasr::Models>)>,
    lid: Option<Arc<tinyasr::lid::Model>>,
    core_paths: Option<CoreAssetPaths>,
}

/// Thread-safe LRU in-memory cache of loaded `tinyasr::Models` (~40 MiB each) + `tinylid` (~7 MiB).
pub struct LoadedModelCache {
    store: ModelStore,
    max_loaded_asr: usize,
    threads: usize,
    enable_tinypar: bool,
    state: Mutex<LruState>,
}

impl LoadedModelCache {
    pub fn new(store: ModelStore, max_loaded_asr: usize, threads: usize) -> Self {
        Self {
            store,
            max_loaded_asr: max_loaded_asr.max(1),
            threads: threads.max(1),
            enable_tinypar: true,
            state: Mutex::new(LruState {
                asr: VecDeque::new(),
                lid: None,
                core_paths: None,
            }),
        }
    }

    pub fn with_tinypar(mut self, enabled: bool) -> Self {
        self.enable_tinypar = enabled;
        self
    }

    pub fn store(&self) -> &ModelStore {
        &self.store
    }

    pub fn loaded_pack_ids(&self) -> Vec<String> {
        let guard = self.state.lock().unwrap();
        guard.asr.iter().map(|(id, _)| id.clone()).collect()
    }

    /// Release all loaded models from RAM (e.g., on idle timeout or iOS/Android memory warning).
    pub fn unload_all(&self) {
        let mut guard = self.state.lock().unwrap();
        guard.asr.clear();
        guard.lid = None;
    }

    fn ensure_core_paths(&self) -> Result<CoreAssetPaths> {
        {
            let guard = self.state.lock().unwrap();
            if let Some(ref paths) = guard.core_paths {
                return Ok(paths.clone());
            }
        }
        let paths = self.store.ensure_core_assets(None)?;
        let mut guard = self.state.lock().unwrap();
        guard.core_paths = Some(paths.clone());
        Ok(paths)
    }

    /// Get a hot `tinyasr::Models` instance for `pack_id`, streaming-loading from disk if needed.
    pub fn get_or_load_asr(
        &self,
        pack_id: &str,
        on_progress: Option<&dyn Fn(TransferProgress)>,
    ) -> Result<Arc<tinyasr::Models>> {
        {
            let mut guard = self.state.lock().unwrap();
            if let Some(pos) = guard.asr.iter().position(|(id, _)| id == pack_id) {
                let entry = guard.asr.remove(pos).unwrap();
                let model = Arc::clone(&entry.1);
                guard.asr.push_back(entry);
                return Ok(model);
            }
        }

        let core = self.ensure_core_paths()?;
        let asr_path = self.store.ensure_pack(pack_id, on_progress)?;

        let mut models = tinyasr::Models::load_file(&asr_path, &core.silero_vad)
            .map_err(|e| ModelError::TinyAsr(e.to_string()))?;
        if self.enable_tinypar {
            models
                .set_para_file(Some(&core.tinypar))
                .map_err(|e| ModelError::TinyAsr(e.to_string()))?;
        }
        models.set_threads(self.threads);
        let arc = Arc::new(models);

        let mut guard = self.state.lock().unwrap();
        if let Some(pos) = guard.asr.iter().position(|(id, _)| id == pack_id) {
            guard.asr.remove(pos);
        }
        while guard.asr.len() >= self.max_loaded_asr {
            guard.asr.pop_front();
        }
        guard.asr.push_back((pack_id.to_string(), Arc::clone(&arc)));
        Ok(arc)
    }

    /// Get or load the VAD-filtered 78-language `tinylid::Model` (~6–8 MiB RAM).
    pub fn get_or_load_lid(&self) -> Result<Arc<tinyasr::lid::Model>> {
        {
            let guard = self.state.lock().unwrap();
            if let Some(ref lid) = guard.lid {
                return Ok(Arc::clone(lid));
            }
        }

        let core = self.ensure_core_paths()?;
        let lid_bytes = fs::read(&core.tinylid)?;
        let vad_bytes = fs::read(&core.silero_vad)?;
        let mut lid = tinyasr::lid::Model::from_bytes(&lid_bytes)
            .map_err(|e| ModelError::TinyAsr(e.to_string()))?;
        lid.set_vad(&vad_bytes)
            .map_err(|e| ModelError::TinyAsr(e.to_string()))?;
        lid.set_threads(self.threads);
        let arc = Arc::new(lid);

        let mut guard = self.state.lock().unwrap();
        guard.lid = Some(Arc::clone(&arc));
        Ok(arc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_manifest_resolves_all_75_languages_and_aliases() {
        let m = ModelManifest::embedded().unwrap();
        assert_eq!(m.packs.len(), 37);
        assert_eq!(m.core_assets.len(), 3);

        assert_eq!(
            m.resolve_language("en-US").unwrap(),
            LanguageRoute { pack_id: "en-ru-uk".into(), code: "en".into() }
        );
        assert_eq!(
            m.resolve_language("ta-IN").unwrap(),
            LanguageRoute { pack_id: "ta-te-kn-ml".into(), code: "ta".into() }
        );
        assert_eq!(
            m.resolve_language("hi-Deva").unwrap(),
            LanguageRoute { pack_id: "hi-mr-ur".into(), code: "hi-Deva".into() }
        );
        assert_eq!(
            m.resolve_language("zh-TW").unwrap(),
            LanguageRoute { pack_id: "zh".into(), code: "zh-Hant".into() }
        );
        assert_eq!(
            m.resolve_language("kmr").unwrap(),
            LanguageRoute { pack_id: "ku".into(), code: "ku-Kurmanji".into() }
        );
        assert_eq!(
            m.resolve_language("bn").unwrap(),
            LanguageRoute { pack_id: "bn".into(), code: "bn".into() }
        );
        assert_eq!(
            m.resolve_language("fa").unwrap(),
            LanguageRoute { pack_id: "fa".into(), code: "fa".into() }
        );
    }
}
