//! Core offline dictation orchestrator for Murmur.
//!
//! Designed to be linked directly by Desktop (Tauri v2 / CLI) and bridged via UniFFI
//! for Android (Kotlin) and iOS (Swift). Uses `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use murmur_audio::{AudioLevel, AudioMeter, AudioResampler, ReplayBuffer, TARGET_SAMPLE_RATE, i16_to_f32, read_wav_file};
use murmur_models::{
    LanguageRoute, LoadedModelCache, ModelError, ModelManifest, ModelStore, TransferProgress,
    default_inference_threads,
};
use murmur_postprocess::{AppTone, CleanupConfig, PostProcessResult, PostProcessor};
use murmur_store::{MurmurStore, NewHistoryRecord, StoreError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default beam width for full-context recognition passes (4).
pub const DEFAULT_BEAM: usize = tinyasr::DEFAULT_BEAM;

/// Progressive spoken-LID milestones `(min_voiced_seconds, min_probability)` matching `tinyasr`'s web demo.
const LID_MILESTONES: &[(f32, f32)] = &[
    (1.0, 0.85),
    (2.0, 0.75),
    (5.0, 0.60),
    (10.0, 0.60),
    (20.0, 0.60),
];
/// Minimum confidence to switch language at Stop when no live milestone was sure.
const LID_STOP_MIN_PROB: f32 = 0.40;
/// Maximum seconds of 16 kHz audio retained in memory for live language-switch replay.
const MAX_REPLAY_SECONDS: u32 = 30;
/// Setting key storing the last confidently detected language.
const SETTING_LAST_LANG: &str = "last_confident_language";

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("model error: {0}")]
    Model(#[from] ModelError),
    #[error("store error: {0}")]
    Store(#[from] StoreError),
    #[error("audio error: {0}")]
    Audio(#[from] std::io::Error),
    #[error("asr session error: {0}")]
    Asr(String),
    #[error("session cancelled")]
    Cancelled,
    #[error("session worker terminated unexpectedly")]
    WorkerClosed,
}

pub type Result<T> = std::result::Result<T, EngineError>;

/// How Murmur selects the recognition language.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum LanguageMode {
    /// Automatically detect spoken language with `tinylid` and replay PCM seamlessly on switch.
    /// If `candidates` is empty, all offline-available languages are considered.
    Auto {
        #[serde(default)]
        candidates: Vec<String>,
    },
    /// Lock recognition to a single language/script/dialect code (e.g. `"en"`, `"ta"`, `"hi-Deva"`, `"ar-EG"`).
    Fixed { language: String },
}

impl Default for LanguageMode {
    fn default() -> Self {
        Self::Auto {
            candidates: Vec::new(),
        }
    }
}

/// Top-level configuration for [`MurmurEngine`].
#[derive(Clone, Debug)]
pub struct MurmurConfig {
    pub cache_dir: PathBuf,
    pub seed_dirs: Vec<PathBuf>,
    pub db_path: Option<PathBuf>,
    pub language_mode: LanguageMode,
    pub fallback_language: String,
    pub beam: usize,
    pub low_cpu: bool,
    pub threads: usize,
    pub max_loaded_models: usize,
    pub allow_model_download: bool,
    pub enable_tinypar: bool,
    pub persist_history: bool,
    pub cleanup: CleanupConfig,
}

impl MurmurConfig {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            seed_dirs: Vec::new(),
            db_path: None,
            language_mode: LanguageMode::default(),
            fallback_language: "en".to_string(),
            beam: tinyasr::DEFAULT_BEAM,
            low_cpu: false,
            threads: default_inference_threads(),
            max_loaded_models: 2,
            allow_model_download: true,
            enable_tinypar: true,
            persist_history: true,
            cleanup: CleanupConfig::default(),
        }
    }
}

/// Active application & screen context supplied by the platform shell for acoustic biasing & tone.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DictationContext {
    pub app_id: Option<String>,
    pub window_title: Option<String>,
    pub surrounding_text: Option<String>,
    pub selected_text: Option<String>,
    pub tone_override: Option<AppTone>,
    /// Extra one-off hotwords/phrases to bias during this dictation.
    #[serde(default)]
    pub extra_bias_phrases: Vec<String>,
    /// Override language mode just for this dictation call.
    pub language_override: Option<LanguageMode>,
    /// Skip Tier 1 cleanup and return raw ASR text.
    #[serde(default)]
    pub raw_mode: bool,
}

/// Serializable word with timestamps (seconds from utterance start).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimedWord {
    pub text: String,
    pub start: f32,
    pub end: f32,
    pub join: bool,
}

impl From<&tinyasr::Word> for TimedWord {
    fn from(w: &tinyasr::Word) -> Self {
        Self {
            text: w.text.clone(),
            start: w.start,
            end: w.end,
            join: w.join,
        }
    }
}

impl From<tinyasr::Word> for TimedWord {
    fn from(w: tinyasr::Word) -> Self {
        Self {
            text: w.text,
            start: w.start,
            end: w.end,
            join: w.join,
        }
    }
}

/// Final dictation payload returned on completion.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DictationOutput {
    pub raw_text: String,
    pub clean_text: String,
    pub language: String,
    pub pack_id: String,
    pub tone: AppTone,
    pub words: Vec<TimedWord>,
    pub duration_ms: u64,
    pub asr_ms: u64,
    pub postprocess_ms: u64,
    pub rtf: f64,
    pub language_switched: bool,
    pub lid_confidence: Option<f32>,
    pub history_id: Option<i64>,
    pub postprocess: PostProcessResult,
}

/// Live events emitted to the UI HUD / keyboard extension during an active dictation session.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DictationEvent {
    Listening {
        language: String,
        pack_id: String,
    },
    AudioLevel {
        rms: f32,
        dbfs: f32,
        normalized: f32,
    },
    LanguageSwitched {
        from: String,
        to: String,
        pack_id: String,
        confidence: f32,
    },
    Partial {
        committed: String,
        open: String,
        tail: String,
    },
    Eou {
        at_sec: f32,
        probability: f32,
    },
    Completed(DictationOutput),
    Error {
        message: String,
    },
}

pub type EventCallback = Arc<dyn Fn(DictationEvent) + Send + Sync>;

/// Shared thread-safe Murmur engine instance.
pub struct MurmurEngine {
    config: Mutex<MurmurConfig>,
    models: Arc<LoadedModelCache>,
    store: Arc<MurmurStore>,
}

impl MurmurEngine {
    pub fn new(config: MurmurConfig) -> Result<Self> {
        let mut model_store = ModelStore::new(&config.cache_dir)?
            .with_allow_download(config.allow_model_download);
        for seed in &config.seed_dirs {
            model_store = model_store.with_seed_dir(seed);
        }
        let models = Arc::new(
            LoadedModelCache::new(model_store, config.max_loaded_models, config.threads)
                .with_tinypar(config.enable_tinypar),
        );
        let store = match &config.db_path {
            Some(path) => Arc::new(MurmurStore::open(path)?),
            None => Arc::new(MurmurStore::open_in_memory()?),
        };
        Ok(Self {
            config: Mutex::new(config),
            models,
            store,
        })
    }

    pub fn config(&self) -> MurmurConfig {
        self.config.lock().unwrap().clone()
    }

    pub fn update_config(&self, f: impl FnOnce(&mut MurmurConfig)) {
        let mut cfg = self.config.lock().unwrap();
        f(&mut cfg);
    }

    pub fn models(&self) -> &Arc<LoadedModelCache> {
        &self.models
    }

    pub fn manifest(&self) -> &ModelManifest {
        self.models.store().manifest()
    }

    pub fn store(&self) -> &Arc<MurmurStore> {
        &self.store
    }

    /// Preload core assets + a language pack into disk/RAM cache for instant push-to-talk startup.
    pub fn warmup_language(
        &self,
        lang: &str,
        on_progress: Option<&dyn Fn(TransferProgress)>,
    ) -> Result<LanguageRoute> {
        let route = self
            .manifest()
            .resolve_language(lang)
            .ok_or_else(|| ModelError::UnknownLanguage(lang.to_string()))?;
        let _ = self.models.get_or_load_asr(&route.pack_id, on_progress)?;
        if matches!(self.config().language_mode, LanguageMode::Auto { .. }) {
            let _ = self.models.get_or_load_lid()?;
        }
        Ok(route)
    }

    /// Start a non-blocking live dictation session backed by a dedicated worker thread.
    pub fn start_session(
        &self,
        context: DictationContext,
        input_sample_rate: u32,
        input_channels: usize,
        on_event: Option<EventCallback>,
    ) -> Result<LiveDictationHandle> {
        let cfg = self.config();
        let lang_mode = context
            .language_override
            .clone()
            .unwrap_or_else(|| cfg.language_mode.clone());
        let initial_route = self.resolve_initial_route(&lang_mode, &cfg, &context)?;
        let candidates = self.resolve_lid_candidates(&lang_mode);
        let tone = self.resolve_tone(&context);
        let cleanup_cfg = self.store.build_cleanup_config(cfg.cleanup.clone())?;

        // Pre-resolve initial models before spawning so startup errors surface immediately.
        let initial_models = self.models.get_or_load_asr(&initial_route.pack_id, None)?;
        let lid_model = if matches!(lang_mode, LanguageMode::Auto { .. }) && candidates.len() > 1 {
            Some(self.models.get_or_load_lid()?)
        } else {
            None
        };

        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let models_cache = Arc::clone(&self.models);
        let store = Arc::clone(&self.store);

        let worker_cfg = WorkerInit {
            cfg,
            context,
            tone,
            cleanup_cfg,
            initial_route: initial_route.clone(),
            initial_models,
            lid_model,
            candidates,
            input_sample_rate,
            input_channels: input_channels.max(1),
            on_event,
            models_cache,
            store,
        };

        let join = thread::Builder::new()
            .name("murmur-session".into())
            .spawn(move || run_session_worker(worker_cfg, cmd_rx))
            .map_err(EngineError::Audio)?;

        Ok(LiveDictationHandle {
            tx: cmd_tx,
            join: Some(join),
        })
    }

    /// Transcribe a complete 16 kHz mono float buffer using `tinyasr::Transcription` full-context mode.
    pub fn transcribe_pcm_16khz(&self, pcm: &[f32], context: DictationContext) -> Result<DictationOutput> {
        let t0 = Instant::now();
        let cfg = self.config();
        let lang_mode = context
            .language_override
            .clone()
            .unwrap_or_else(|| cfg.language_mode.clone());
        let tone = self.resolve_tone(&context);
        let cleanup_cfg = self.store.build_cleanup_config(cfg.cleanup.clone())?;
        let pp = PostProcessor::new(cleanup_cfg);

        let mut lid_confidence: Option<f32> = None;
        let route = match &lang_mode {
            LanguageMode::Fixed { language } => self
                .manifest()
                .resolve_language(language)
                .ok_or_else(|| ModelError::UnknownLanguage(language.clone()))?,
            LanguageMode::Auto { .. } => {
                let candidates = self.resolve_lid_candidates(&lang_mode);
                let fallback = self.resolve_initial_route(&lang_mode, &cfg, &context)?;
                if candidates.len() <= 1 || pcm.is_empty() {
                    fallback
                } else {
                    let lid = self.models.get_or_load_lid()?;
                    let cand_refs: Vec<&str> = candidates.iter().map(|s| s.as_str()).collect();
                    match lid.detect(pcm, &cand_refs) {
                        Some((detected, p)) if p >= LID_STOP_MIN_PROB => {
                            lid_confidence = Some(p);
                            if let Some(r) = self.manifest().resolve_language(&detected) {
                                let _ = self.store.set_setting(SETTING_LAST_LANG, &r.code);
                                r
                            } else {
                                fallback
                            }
                        }
                        Some((_, p)) => {
                            lid_confidence = Some(p);
                            fallback
                        }
                        None => fallback,
                    }
                }
            }
        };

        let models = self.models.get_or_load_asr(&route.pack_id, None)?;
        let mut tr = tinyasr::Transcription::new(&models, &route.code, cfg.beam).map_err(EngineError::Asr)?;
        apply_context_to_file(&mut tr, &context, &pp, &route.code);

        let t_asr = Instant::now();
        for chunk in pcm.chunks(80_000) {
            tr.push(chunk);
        }
        tr.finish();

        let mut all_words: Vec<tinyasr::Word> = Vec::new();
        for piece in &mut tr {
            all_words.extend(piece);
        }
        let asr_ms = t_asr.elapsed().as_millis() as u64;

        let raw_text = format_words(&all_words);
        let t_post = Instant::now();
        let postprocess = if context.raw_mode {
            PostProcessResult {
                raw_text: raw_text.clone(),
                clean_text: raw_text.clone(),
                tone,
                fillers_removed: 0,
                stutters_collapsed: 0,
                commands_applied: Vec::new(),
                dictionary_hits: Vec::new(),
                snippets_expanded: Vec::new(),
            }
        } else {
            pp.process(&raw_text, &route.code, tone)
        };
        let postprocess_ms = t_post.elapsed().as_millis() as u64;

        let duration_ms = (pcm.len() as u64).saturating_mul(1000) / TARGET_SAMPLE_RATE as u64;
        let total_secs = t0.elapsed().as_secs_f64();
        let rtf = if duration_ms > 0 {
            total_secs / (duration_ms as f64 / 1000.0)
        } else {
            0.0
        };

        let history_id = if cfg.persist_history && !postprocess.clean_text.is_empty() {
            for trig in &postprocess.snippets_expanded {
                let _ = self.store.increment_snippet_usage(trig);
            }
            Some(self.store.insert_history(&NewHistoryRecord {
                duration_ms: duration_ms as i64,
                language: route.code.clone(),
                pack_id: route.pack_id.clone(),
                app_id: context.app_id.clone(),
                window_title: context.window_title.clone(),
                raw_text: raw_text.clone(),
                clean_text: postprocess.clean_text.clone(),
                audio_path: None,
            })?)
        } else {
            None
        };

        Ok(DictationOutput {
            raw_text,
            clean_text: postprocess.clean_text.clone(),
            language: route.code,
            pack_id: route.pack_id,
            tone,
            words: all_words.into_iter().map(TimedWord::from).collect(),
            duration_ms,
            asr_ms,
            postprocess_ms,
            rtf,
            language_switched: false,
            lid_confidence,
            history_id,
            postprocess,
        })
    }

    /// Load any PCM/float WAV file, resample to 16 kHz mono, and transcribe.
    pub fn transcribe_wav_file(&self, path: impl AsRef<Path>, context: DictationContext) -> Result<DictationOutput> {
        let wav = read_wav_file(path)?;
        let pcm = wav.to_16khz_mono();
        self.transcribe_pcm_16khz(&pcm, context)
    }

    fn resolve_tone(&self, context: &DictationContext) -> AppTone {
        if let Some(t) = context.tone_override {
            return t;
        }
        if let Some(ref app_id) = context.app_id {
            if let Ok(Some(profile)) = self.store.get_app_profile(app_id) {
                return profile.tone;
            }
        }
        AppTone::infer_from_app(context.app_id.as_deref(), context.window_title.as_deref())
    }

    fn resolve_initial_route(
        &self,
        mode: &LanguageMode,
        cfg: &MurmurConfig,
        context: &DictationContext,
    ) -> Result<LanguageRoute> {
        let manifest = self.manifest();
        match mode {
            LanguageMode::Fixed { language } => manifest
                .resolve_language(language)
                .ok_or_else(|| EngineError::Model(ModelError::UnknownLanguage(language.clone()))),
            LanguageMode::Auto { candidates } => {
                // 1. Per-app preferred language if configured.
                if let Some(ref app_id) = context.app_id {
                    if let Ok(Some(profile)) = self.store.get_app_profile(app_id) {
                        if let Some(ref pref) = profile.preferred_language {
                            if let Some(r) = manifest.resolve_language(pref) {
                                return Ok(r);
                            }
                        }
                    }
                }
                // 2. Last confidently detected language (only if within candidates when specified).
                if let Ok(Some(last)) = self.store.get_setting::<String>(SETTING_LAST_LANG) {
                    if let Some(r) = manifest.resolve_language(&last) {
                        let allowed = candidates.is_empty()
                            || candidates.iter().any(|c| {
                                manifest
                                    .resolve_language(c)
                                    .is_some_and(|cr| cr.code.eq_ignore_ascii_case(&r.code))
                            });
                        if allowed {
                            return Ok(r);
                        }
                    }
                }
                // 3. First candidate if provided, else fallback language ("en").
                if let Some(first) = candidates.first() {
                    if let Some(r) = manifest.resolve_language(first) {
                        return Ok(r);
                    }
                }
                manifest
                    .resolve_language(&cfg.fallback_language)
                    .ok_or_else(|| EngineError::Model(ModelError::UnknownLanguage(cfg.fallback_language.clone())))
            }
        }
    }

    fn resolve_lid_candidates(&self, mode: &LanguageMode) -> Vec<String> {
        match mode {
            LanguageMode::Fixed { language } => vec![language.clone()],
            LanguageMode::Auto { candidates } => {
                if !candidates.is_empty() {
                    return candidates.clone();
                }
                let offline = self.models.store().offline_available_languages();
                if !offline.is_empty() {
                    offline
                } else {
                    self.manifest().all_primary_languages()
                }
            }
        }
    }
}

enum WorkerCmd {
    PushF32(Vec<f32>),
    Finish(Sender<Result<DictationOutput>>),
    Cancel,
}

/// Handle to an active live dictation session.
pub struct LiveDictationHandle {
    tx: Sender<WorkerCmd>,
    join: Option<JoinHandle<()>>,
}

impl LiveDictationHandle {
    /// Push interleaved `f32` audio samples at the session's configured sample rate & channel count.
    pub fn push_f32(&self, samples: &[f32]) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        self.tx
            .send(WorkerCmd::PushF32(samples.to_vec()))
            .map_err(|_| EngineError::WorkerClosed)
    }

    /// Push interleaved signed 16-bit PCM samples.
    pub fn push_i16(&self, samples: &[i16]) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        self.push_f32(&i16_to_f32(samples))
    }

    /// Finalize recording, run full-context second pass + optional stop-time LID + Tier 1 cleanup.
    pub fn finish(mut self) -> Result<DictationOutput> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(WorkerCmd::Finish(reply_tx))
            .map_err(|_| EngineError::WorkerClosed)?;
        let res = reply_rx.recv().map_err(|_| EngineError::WorkerClosed)?;
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
        res
    }

    /// Abort the active dictation immediately without saving or inserting text.
    pub fn cancel(mut self) {
        let _ = self.tx.send(WorkerCmd::Cancel);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for LiveDictationHandle {
    fn drop(&mut self) {
        let _ = self.tx.send(WorkerCmd::Cancel);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

struct WorkerInit {
    cfg: MurmurConfig,
    context: DictationContext,
    tone: AppTone,
    cleanup_cfg: CleanupConfig,
    initial_route: LanguageRoute,
    initial_models: Arc<tinyasr::Models>,
    lid_model: Option<Arc<tinyasr::lid::Model>>,
    candidates: Vec<String>,
    input_sample_rate: u32,
    input_channels: usize,
    on_event: Option<EventCallback>,
    models_cache: Arc<LoadedModelCache>,
    store: Arc<MurmurStore>,
}

fn emit(cb: &Option<EventCallback>, ev: DictationEvent) {
    if let Some(f) = cb {
        f(ev);
    }
}

fn run_session_worker(init: WorkerInit, rx: Receiver<WorkerCmd>) {
    let pp = PostProcessor::new(init.cleanup_cfg);
    let mut resampler = AudioResampler::to_16khz(init.input_sample_rate);
    let mut meter = AudioMeter::new();
    let mut replay = ReplayBuffer::with_max_seconds(MAX_REPLAY_SECONDS);

    let mut cur_route = init.initial_route;
    let mut cur_models = init.initial_models;
    let mut committed_words: Vec<tinyasr::Word> = Vec::new();
    let mut open_words: Vec<tinyasr::Word> = Vec::new();
    let mut tail_words: Vec<tinyasr::Word> = Vec::new();

    let mut lid_step = 0usize;
    let mut lid_locked = false;
    let mut language_switched = false;
    let mut lid_confidence: Option<f32> = None;
    let mut asr_elapsed_ns: u128 = 0;

    emit(
        &init.on_event,
        DictationEvent::Listening {
            language: cur_route.code.clone(),
            pack_id: cur_route.pack_id.clone(),
        },
    );

    // Outer loop allows cleanly dropping the borrowing `Session` and re-borrowing `cur_models`
    // whenever `tinylid` switches languages — 100% safe Rust, zero `unsafe`.
    let mut pending_finish: Option<Sender<Result<DictationOutput>>> = None;

    'model_loop: loop {
        let opts = tinyasr::Options {
            beam: init.cfg.beam,
            low_cpu: init.cfg.low_cpu,
            ..Default::default()
        };
        let mut session = match tinyasr::Session::new(&cur_models, &cur_route.code, opts) {
            Ok(s) => s,
            Err(e) => {
                emit(&init.on_event, DictationEvent::Error { message: e.clone() });
                if let Some(reply) = pending_finish.take() {
                    let _ = reply.send(Err(EngineError::Asr(e)));
                }
                return;
            }
        };
        apply_context_to_session(&mut session, &init.context, &pp, &cur_route.code);

        // If we just switched languages mid-session (or at Stop), replay buffered PCM into the fresh session.
        if !replay.is_empty() && language_switched {
            committed_words.clear();
            open_words.clear();
            tail_words.clear();
            let t0 = Instant::now();
            for chunk in replay.as_slice().chunks(6_400) {
                let events = session.push(chunk);
                apply_asr_events(
                    events,
                    &mut committed_words,
                    &mut open_words,
                    &mut tail_words,
                    &init.on_event,
                );
            }
            asr_elapsed_ns += t0.elapsed().as_nanos();
        }

        // If Stop triggered a final language switch, finish immediately on the replayed session.
        if let Some(reply) = pending_finish.take() {
            let res = finalize_session(
                &mut session,
                &mut committed_words,
                &mut open_words,
                &mut tail_words,
                &mut asr_elapsed_ns,
                &replay,
                &cur_route,
                init.tone,
                &pp,
                &init.context,
                &init.cfg,
                &init.store,
                language_switched,
                lid_confidence,
                &init.on_event,
            );
            let _ = reply.send(res);
            return;
        }

        // Process incoming audio / control commands while borrowing `cur_models`.
        let mut switch_target: Option<(LanguageRoute, f32)> = None;

        while let Ok(cmd) = rx.recv() {
            match cmd {
                WorkerCmd::Cancel => return,
                WorkerCmd::PushF32(raw_chunk) => {
                    let pcm_16k = resampler.process_interleaved(&raw_chunk, init.input_channels);
                    if pcm_16k.is_empty() {
                        continue;
                    }
                    let level: AudioLevel = meter.update(&pcm_16k);
                    emit(
                        &init.on_event,
                        DictationEvent::AudioLevel {
                            rms: level.rms,
                            dbfs: level.dbfs,
                            normalized: level.normalized,
                        },
                    );

                    replay.push(&pcm_16k);
                    let t0 = Instant::now();
                    let events = session.push(&pcm_16k);
                    asr_elapsed_ns += t0.elapsed().as_nanos();
                    apply_asr_events(
                        events,
                        &mut committed_words,
                        &mut open_words,
                        &mut tail_words,
                        &init.on_event,
                    );

                    // Progressive auto-LID check at speech duration milestones.
                    if let Some(ref lid) = init.lid_model {
                        if !lid_locked && lid_step < LID_MILESTONES.len() {
                            let (need_sec, min_p) = LID_MILESTONES[lid_step];
                            if replay.len() >= (need_sec * TARGET_SAMPLE_RATE as f32) as usize {
                                if let Some(speech) = lid.speech(replay.as_slice()) {
                                    if speech.len() >= (need_sec * TARGET_SAMPLE_RATE as f32) as usize {
                                        lid_step += 1;
                                        let cand_refs: Vec<&str> =
                                            init.candidates.iter().map(|s| s.as_str()).collect();
                                        let window = &speech[..(need_sec * TARGET_SAMPLE_RATE as f32) as usize];
                                        if let Some((lang, p)) = lid.detect(window, &cand_refs) {
                                            lid_confidence = Some(p);
                                            if p >= min_p {
                                                if let Some(route) =
                                                    init.models_cache.store().manifest().resolve_language(&lang)
                                                {
                                                    if route.code.eq_ignore_ascii_case(&cur_route.code) {
                                                        lid_locked = true;
                                                        let _ = init.store.set_setting(SETTING_LAST_LANG, &route.code);
                                                    } else {
                                                        switch_target = Some((route, p));
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                WorkerCmd::Finish(reply) => {
                    // Stop-time LID fallback if no milestone reached high confidence yet.
                    if !lid_locked {
                        if let Some(ref lid) = init.lid_model {
                            if !replay.is_empty() {
                                let cand_refs: Vec<&str> = init.candidates.iter().map(|s| s.as_str()).collect();
                                if let Some((lang, p)) = lid.detect(replay.as_slice(), &cand_refs) {
                                    lid_confidence = Some(p);
                                    if p >= LID_STOP_MIN_PROB {
                                        if let Some(route) =
                                            init.models_cache.store().manifest().resolve_language(&lang)
                                        {
                                            let _ = init.store.set_setting(SETTING_LAST_LANG, &route.code);
                                            if !route.code.eq_ignore_ascii_case(&cur_route.code) {
                                                pending_finish = Some(reply);
                                                switch_target = Some((route, p));
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let res = finalize_session(
                        &mut session,
                        &mut committed_words,
                        &mut open_words,
                        &mut tail_words,
                        &mut asr_elapsed_ns,
                        &replay,
                        &cur_route,
                        init.tone,
                        &pp,
                        &init.context,
                        &init.cfg,
                        &init.store,
                        language_switched,
                        lid_confidence,
                        &init.on_event,
                    );
                    let _ = reply.send(res);
                    return;
                }
            }
        }

        // Drop `session` cleanly before mutating `cur_models`!
        drop(session);

        if let Some((next_route, p)) = switch_target {
            match init.models_cache.get_or_load_asr(&next_route.pack_id, None) {
                Ok(next_models) => {
                    let prev_code = cur_route.code.clone();
                    cur_route = next_route;
                    cur_models = next_models;
                    language_switched = true;
                    lid_locked = true;
                    let _ = init.store.set_setting(SETTING_LAST_LANG, &cur_route.code);
                    emit(
                        &init.on_event,
                        DictationEvent::LanguageSwitched {
                            from: prev_code,
                            to: cur_route.code.clone(),
                            pack_id: cur_route.pack_id.clone(),
                            confidence: p,
                        },
                    );
                    continue 'model_loop;
                }
                Err(e) => {
                    emit(
                        &init.on_event,
                        DictationEvent::Error {
                            message: format!("failed to load switched pack {}: {e}", next_route.pack_id),
                        },
                    );
                    if let Some(reply) = pending_finish.take() {
                        let _ = reply.send(Err(EngineError::Model(e)));
                    }
                    return;
                }
            }
        } else {
            break 'model_loop;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_session(
    session: &mut tinyasr::Session<'_>,
    committed_words: &mut Vec<tinyasr::Word>,
    open_words: &mut Vec<tinyasr::Word>,
    tail_words: &mut Vec<tinyasr::Word>,
    asr_elapsed_ns: &mut u128,
    replay: &ReplayBuffer,
    route: &LanguageRoute,
    tone: AppTone,
    pp: &PostProcessor,
    context: &DictationContext,
    cfg: &MurmurConfig,
    store: &MurmurStore,
    language_switched: bool,
    lid_confidence: Option<f32>,
    on_event: &Option<EventCallback>,
) -> Result<DictationOutput> {
    let t0 = Instant::now();
    let final_events = session.finish();
    *asr_elapsed_ns += t0.elapsed().as_nanos();
    apply_asr_events(final_events, committed_words, open_words, tail_words, on_event);

    let raw_text = format_words(committed_words);
    let t_post = Instant::now();
    let postprocess = if context.raw_mode {
        PostProcessResult {
            raw_text: raw_text.clone(),
            clean_text: raw_text.clone(),
            tone,
            fillers_removed: 0,
            stutters_collapsed: 0,
            commands_applied: Vec::new(),
            dictionary_hits: Vec::new(),
            snippets_expanded: Vec::new(),
        }
    } else {
        pp.process(&raw_text, &route.code, tone)
    };
    let postprocess_ms = t_post.elapsed().as_millis() as u64;
    let duration_ms = replay.duration_ms();
    let asr_ms = (*asr_elapsed_ns / 1_000_000) as u64;
    let rtf = if duration_ms > 0 {
        (asr_ms as f64) / (duration_ms as f64)
    } else {
        0.0
    };

    let history_id = if cfg.persist_history && !postprocess.clean_text.is_empty() {
        for trig in &postprocess.snippets_expanded {
            let _ = store.increment_snippet_usage(trig);
        }
        Some(store.insert_history(&NewHistoryRecord {
            duration_ms: duration_ms as i64,
            language: route.code.clone(),
            pack_id: route.pack_id.clone(),
            app_id: context.app_id.clone(),
            window_title: context.window_title.clone(),
            raw_text: raw_text.clone(),
            clean_text: postprocess.clean_text.clone(),
            audio_path: None,
        })?)
    } else {
        None
    };

    let output = DictationOutput {
        raw_text,
        clean_text: postprocess.clean_text.clone(),
        language: route.code.clone(),
        pack_id: route.pack_id.clone(),
        tone,
        words: committed_words.iter().map(TimedWord::from).collect(),
        duration_ms,
        asr_ms,
        postprocess_ms,
        rtf,
        language_switched,
        lid_confidence,
        history_id,
        postprocess,
    };
    emit(on_event, DictationEvent::Completed(output.clone()));
    Ok(output)
}

fn apply_asr_events(
    events: Vec<tinyasr::Event>,
    committed: &mut Vec<tinyasr::Word>,
    open: &mut Vec<tinyasr::Word>,
    tail: &mut Vec<tinyasr::Word>,
    on_event: &Option<EventCallback>,
) {
    let mut text_changed = false;
    for ev in events {
        match ev {
            tinyasr::Event::Commit(ws) => {
                committed.extend(ws);
                open.clear();
                tail.clear();
                text_changed = true;
            }
            tinyasr::Event::Replace(ws) => {
                *committed = ws;
                open.clear();
                tail.clear();
                text_changed = true;
            }
            tinyasr::Event::Partial { open: o, tail: t } => {
                *open = o;
                *tail = t;
                text_changed = true;
            }
            tinyasr::Event::Eou { at, p } => {
                emit(
                    on_event,
                    DictationEvent::Eou {
                        at_sec: at,
                        probability: p,
                    },
                );
            }
        }
    }
    if text_changed {
        emit(
            on_event,
            DictationEvent::Partial {
                committed: format_words(committed),
                open: format_words(open),
                tail: format_words(tail),
            },
        );
    }
}

fn build_context_inputs(context: &DictationContext, pp: &PostProcessor, lang: &str) -> (String, String, String) {
    let mut dict_phrases = pp.context_biasing_phrases(Some(lang));
    dict_phrases.extend(context.extra_bias_phrases.iter().cloned());
    let dict_blob = dict_phrases.join(" ");
    let title = context.window_title.clone().unwrap_or_default();
    let surrounding = match (&context.surrounding_text, &context.selected_text) {
        (Some(a), Some(b)) => format!("{a}\n{b}"),
        (Some(a), None) => a.clone(),
        (None, Some(b)) => b.clone(),
        (None, None) => String::new(),
    };
    (dict_blob, title, surrounding)
}

fn apply_context_to_session(
    session: &mut tinyasr::Session<'_>,
    context: &DictationContext,
    pp: &PostProcessor,
    lang: &str,
) {
    let (dict_blob, title, surrounding) = build_context_inputs(context, pp, lang);
    let mut sources: Vec<(&str, f32)> = Vec::new();
    if !dict_blob.trim().is_empty() {
        sources.push((&dict_blob, 2.5));
    }
    if !title.trim().is_empty() {
        sources.push((&title, 2.0));
    }
    if !surrounding.trim().is_empty() {
        sources.push((&surrounding, 1.0));
    }
    if !sources.is_empty() {
        session.set_context(&sources, tinyasr::DEFAULT_CONTEXT_SCORE);
    }
}

fn apply_context_to_file(
    tr: &mut tinyasr::Transcription<'_>,
    context: &DictationContext,
    pp: &PostProcessor,
    lang: &str,
) {
    let (dict_blob, title, surrounding) = build_context_inputs(context, pp, lang);
    let mut sources: Vec<(&str, f32)> = Vec::new();
    if !dict_blob.trim().is_empty() {
        sources.push((&dict_blob, 2.5));
    }
    if !title.trim().is_empty() {
        sources.push((&title, 2.0));
    }
    if !surrounding.trim().is_empty() {
        sources.push((&surrounding, 1.0));
    }
    if !sources.is_empty() {
        tr.set_context(&sources, tinyasr::DEFAULT_CONTEXT_SCORE);
    }
}

/// Format `tinyasr::Word` tokens into clean UTF-8 text honoring `join` (CJK/Khmer/tinypar newlines).
pub fn format_words(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    let mut at_line_start = true;
    for w in words {
        if w.text == "\n" || w.text == "\n\n" {
            out.push_str(&w.text);
            at_line_start = true;
            continue;
        }
        if !at_line_start && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
        at_line_start = false;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_words_handles_join_and_tinypar_newlines() {
        let ws = vec![
            tinyasr::Word { text: "Hello,".into(), start: 0.0, end: 0.3, join: false },
            tinyasr::Word { text: "world.".into(), start: 0.3, end: 0.6, join: false },
            tinyasr::Word { text: "\n\n".into(), start: 0.6, end: 0.6, join: true },
            tinyasr::Word { text: "你".into(), start: 1.0, end: 1.1, join: false },
            tinyasr::Word { text: "好".into(), start: 1.1, end: 1.2, join: true },
        ];
        assert_eq!(format_words(&ws), "Hello, world.\n\n你好");
    }

    #[test]
    fn end_to_end_live_and_file_pipeline_with_local_models() {
        // Uses the real models/ directory in this repository (100% offline!).
        let repo_models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
        if !repo_models.join("en-ru-uk.tzf.gz").is_file() {
            return;
        }
        let tmp_cache = std::env::temp_dir().join(format!("murmur_test_{}", std::process::id()));
        let mut cfg = MurmurConfig::new(&tmp_cache);
        cfg.seed_dirs.push(repo_models);
        cfg.allow_model_download = false;
        cfg.language_mode = LanguageMode::Fixed { language: "en".into() };
        cfg.beam = 1;

        let engine = MurmurEngine::new(cfg).unwrap();
        let route = engine.warmup_language("en", None).unwrap();
        assert_eq!(route.pack_id, "en-ru-uk");

        // Feed 0.8s of silence into a live session at 48 kHz stereo -> resampled & processed cleanly.
        let handle = engine
            .start_session(DictationContext::default(), 48_000, 2, None)
            .unwrap();
        let stereo_silence = vec![0.0f32; 48_000 * 2 * 4 / 5];
        for chunk in stereo_silence.chunks(1920) {
            handle.push_f32(chunk).unwrap();
        }
        let out = handle.finish().unwrap();
        assert_eq!(out.language, "en");
        assert_eq!(out.pack_id, "en-ru-uk");
        assert!(out.duration_ms >= 750);

        // Also test full-context file path on silence.
        let file_out = engine
            .transcribe_pcm_16khz(&vec![0.0f32; 16_000], DictationContext::default())
            .unwrap();
        assert_eq!(file_out.language, "en");

        let _ = std::fs::remove_dir_all(&tmp_cache);
    }
}
